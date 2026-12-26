"""One validated page document for adapted V5 and supplier-authored V6 content."""

from copy import deepcopy
import json
from pathlib import Path
import re

from jsonschema import Draft202012Validator, FormatChecker

from services.products.catalog_contract import ContractError, require
from services.products.product_specifications_v6 import GROUPS
from services.products.product_components_v6 import valid_content_status

VERSION = "scene-product-v6"
SCHEMA = json.loads(Path(__file__).with_name("product_page_v6.schema.json").read_text())
VALIDATOR = Draft202012Validator(SCHEMA, format_checker=FormatChecker())


def validate(document: dict) -> dict:
    """Reject incompatible documents rather than reinterpret them in the app."""
    errors = sorted(VALIDATOR.iter_errors(document), key=lambda error: str(error.path))
    if errors:
        error = errors[0]
        raise ContractError(f"V6 /{'/'.join(map(str, error.path))}: {error.message}")
    require(not document["brand_logo"] or not document["brand_logo"].get("applies_to_options"),
            "V6 shared brand logo cannot be scoped to one option selection")
    for key in ("sections", "common_sections"):
        sections = document[key]
        _unique(sections, key)
        order = SCHEMA["$defs"]["section"]["properties"]["kind"]["enum"]
        require([order.index(section["kind"]) for section in sections]
                == sorted(order.index(section["kind"]) for section in sections),
                "V6 sections must follow the approved reference order")
        require(sum(section["kind"] == "size_and_fit" for section in sections) <= 1,
                "V6 has multiple size-guide destinations")
        require(sum(section["kind"] == "reviews" for section in sections) <= 1,
                "V6 has multiple review destinations")
        for section in sections:
            require(valid_content_status(section),
                    "V6 content_status contradicts its component payload")
            if section["kind"] == "size_and_fit":
                ids = [group["id"] for group in section["groups"]]
                order = ["measurements", "fit_notes"]
                require(ids == [key for key in order if key in ids],
                        "V6 Size & Fit components must follow the approved reference order")
            region = {"brand": "explore", "description": "explore", "reviews": "reviews"}
            require(section["region"] == region.get(section["kind"], "details"),
                    "V6 section has a conflicting destination")
            _unique(section["groups"], section["id"])
            if section["kind"] == "specifications":
                ids = [group["id"] for group in section["groups"]]
                require(ids == list(GROUPS),
                        "V6 requires all five specification tabs in the approved reference order")
                for group in section["groups"]:
                    keys = [block["key"] for block in group["blocks"]]
                    require(len(keys) == len(set(keys)), "Duplicate V6 specification field keys")
            for group in section["groups"]:
                for block in group["blocks"]:
                    if "source_measurement" in block:
                        from services.products.product_specifications_v6 import measurement_row
                        expected = measurement_row(block["source_measurement"])
                        require(expected and all(block.get(key) == expected.get(key)
                                for key in ("label", "value", "unit", "subject", "method")),
                                "V6 measurement display contradicts its typed source value")
            guide = section.get("size_guide")
            require(not guide or section["kind"] == "size_and_fit", "Misplaced V6 size guide")
            require(not section.get("reviews") or section["kind"] == "reviews",
                    "Misplaced V6 reviews")
            if guide:
                _guide(guide)
            if reviews := section.get("reviews"):
                _reviews(reviews)
            if section["state"] not in {"hidden", "unavailable"}:
                require(bool(section["groups"] or section.get("reviews") or section.get("models")
                             or section.get("footer_blocks")
                             or guide and guide["tabs"] and not guide["hidden"]),
                        "V6 available section has no visible content")
    for prefix in ("", "common_"):
        values = {"brand_logo": document["brand_logo"], "hero_media": document[prefix + "hero_media"],
                  "model_caption": document[prefix + "model_caption"]}
        _statuses(document[prefix + "header_status"], values)
        purchase = document[prefix + "purchase"]
        _statuses(purchase["content_status"], purchase)
    return document


def _statuses(states, values):
    for key, state in states.items():
        has_value = values[key] not in (None, [], {})
        require((state == "provided") == has_value, "V6 component status contradicts " + key)


def _unique(entries, path):
    ids = [entry["id"] for entry in entries]
    require(len(ids) == len(set(ids)), f"Duplicate V6 IDs: {path}")


def _guide(guide):
    _unique(guide["tabs"], "size guide tabs")
    require(guide["default_tab_id"] is None
            or guide["default_tab_id"] in {tab["id"] for tab in guide["tabs"]},
            "Invalid V6 default size-guide tab")
    for tab in guide["tabs"]:
        require(bool(tab["charts"]), "V6 size-guide tab has no charts")
        _unique(tab["charts"], tab["id"])
        for chart in tab["charts"]:
            width = len(chart["columns"])
            require(not (chart["columns"] or chart["rows"]) or width >= 2 and chart["rows"],
                    "V6 chart contains a table its component cannot render")
            require(len(chart["column_kinds"]) == width
                    and len(chart["column_size_systems"]) == width
                    and len(chart["row_options"]) == len(chart["rows"]),
                    "V6 chart metadata width mismatch")
            require(bool(chart.get("image_url") or width >= 2 and chart["rows"]),
                    "V6 size chart has no renderable table or image")
            require(len(chart["column_units"]) == width, "V6 chart unit width mismatch")
            require(all(len(row) == width for row in chart["rows"]), "V6 chart row mismatch")
            for label, unit in zip(chart["columns"], chart["column_units"]):
                require(not unit or not re.search(r"\((mm|cm|m|in|ft|g|kg|oz|lb|ml|l)\)$",
                                                 label, re.IGNORECASE),
                        "V6 chart labels must not repeat their explicit unit")


def _reviews(reviews):
    data = reviews["data"]
    require(data is not None or reviews["rating"] is not None,
            "V6 reviews needs supplied reviews or an aggregate rating")
    assets = reviews["assets"]
    _unique(assets["images"], "review images")
    _unique(assets["media"], "review media")
    images = {image["id"] for image in assets["images"]}
    media = {item["id"] for item in assets["media"]}
    rating = reviews["rating"]
    require(not rating or rating["value"] <= rating["scale_max"],
            "V6 aggregate exceeds its rating scale")
    _unique((data or {}).get("preview", []), "written reviews")
    for review in (data or {}).get("preview", []):
        value = review["rating"]
        require(not value or value["value"] <= value["scale_max"],
                "V6 individual review exceeds its rating scale")
        require(set(review["image_ids"]) <= images, "V6 review references unknown image")
        require(set(review["media_ids"]) <= media, "V6 review references unknown media")
    for item in assets["media"]:
        require(not item.get("poster_image_id") or item["poster_image_id"] in images,
                "V6 review video references unknown poster")
    if data and data["histogram"]:
        histogram = data["histogram"]
        bins = histogram["bins"]
        require(rating and len({entry["rating"] for entry in bins}) == len(bins)
                and all(entry["rating"] <= rating["scale_max"] for entry in bins),
                "V6 histogram has duplicate bins or an invalid scale")
        population = (data["rating_count"] if histogram["population"] == "ratings"
                      else rating["review_count"])
        total = sum(entry["count"] for entry in bins)
        require(population is not None and total <= population
                and (histogram["completeness"] != "complete" or total == population),
                "V6 histogram contradicts its declared population")


def for_selection(document: dict, selected: dict, *, item_code: str | None = None) -> dict:
    """Direct V6 uses precisely the same contract as the V5 adapter's output."""
    validate(document)
    require(item_code is None or item_code == document["item_code"], "V6 item mismatch")
    result = deepcopy(document)
    if selected != document["selected_options"]:
        result["sections"] = deepcopy(document["common_sections"])
        if "common_purchase" in document:
            result["purchase"] = deepcopy(document["common_purchase"])
        else:
            result.pop("purchase", None)
        if "hero_media" in document:
            result["hero_media"] = deepcopy(document.get("common_hero_media", []))
        result["model_caption"] = document["common_model_caption"]
        result["header_status"] = deepcopy(document["common_header_status"])
        result["selected_options"] = deepcopy(selected)
    from services.products.product_page_coverage_v6 import missing_fields
    result["missing_fields"] = missing_fields(result)
    return result
