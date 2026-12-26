"""Validate the versioned supplier contract before publishing catalog data."""

from datetime import datetime
import json
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker

VISUAL = {"color", "material", "metal", "finish", "pattern"}
SIZE = {"size", "waist", "cup", "band"}
NON_FIT = {"home", "bags", "beauty"}
SCHEMA = json.loads(Path(__file__).with_name("catalog_contract.schema.json").read_text())


class ContractError(ValueError):
    """A source record is invalid or unsafe to publish."""


def require(condition, message):
    """Fail visibly rather than infer or silently discard supplier facts."""
    if not condition:
        raise ContractError(message)


def validate(record, schema=None):
    """Validate types and product/variant/image/measurement reference integrity."""
    from services.products import catalog_contract_v5

    version = record.get("schema_version") if isinstance(record, dict) else None
    schema = schema or (catalog_contract_v5.SCHEMA if version == "scene-product-v5" else SCHEMA)
    errors = list(Draft202012Validator(schema, format_checker=FormatChecker()).iter_errors(record))
    require(not errors, "; ".join(f"{list(e.path)}: {e.message}" for e in errors[:5]))
    options, values = _validate_options(record)
    variants, image_ids = _validate_variants(record, options, values)
    _validate_facts(record, values, variants, image_ids)
    _validate_guides(record, values, variants)
    _validate_promotions(record)
    _validate_evidence(record)
    _validate_metadata(record)
    if version == "scene-product-v5":
        catalog_contract_v5.validate(record, require, timestamp)
    return record


def timestamp(value):
    """Parse source UTC time for safe snapshot ordering."""
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def matches(selection, scope):
    """True only when all stated scope values match the actual selection."""
    return all(selection.get(key) == value for key, value in scope.items())


def validate_product_identity(record):
    """Share exact option, variant, image and observation checks across content formats."""
    options, values = _validate_options(record)
    _validate_variants(record, options, values)


def _validate_options(record):
    options = {o["name"]: o for o in record["options"]}
    require(len(options) == len(record["options"]), "Duplicate option name")
    values = {key: {v["value"] for v in o["values"]} for key, o in options.items()}
    for key, option in options.items():
        require(len(values[key]) == len(option["values"]), f"Duplicate value in {key}")
        for value in option["values"]:
            require(
                value["size_system"] != "OTHER" or value["size_system_raw"],
                f"OTHER size system requires original wording: {key}",
            )
            require(
                option["kind"] in SIZE | {"length", "width", "inseam"}
                or value["size_system"] is None,
                f"Non-size option has a size system: {key}",
            )
        require(
            option["customer_option"] or len(option["values"]) == 1,
            "Internal option must have one fixed value",
        )
    return options, values


def _validate_variants(record, options, values):
    image_ids = {image["id"] for image in record["images"]}
    require(len(image_ids) == len(record["images"]), "Duplicate image ID")
    variants = record["variants"]
    ids = {v["variant_id"] for v in variants}
    require(len(ids) == len(variants), "Duplicate variant ID")
    combinations = {tuple(sorted(v["options"].items())) for v in variants}
    require(len(combinations) == len(variants), "Duplicate purchase combination")
    require(
        record["default_variant_id"] is None or record["default_variant_id"] in ids,
        "Default variant does not exist",
    )
    for variant in variants:
        selection = variant["options"]
        require(selection.keys() == options.keys(), "Variant does not contain every option")
        require(
            all(value in values[key] for key, value in selection.items()),
            "Variant references an undeclared value",
        )
        require(set(variant["image_ids"]) <= image_ids, "Variant references unknown image")
        require(
            (variant["price_minor"] is None and variant["compare_at_price_minor"] is None)
            or variant["price_observed_at"] is not None,
            "Known price requires observation time",
        )
        require(
            variant["availability"] == "unknown" or variant["availability_observed_at"] is not None,
            "Known availability requires observation time",
        )
        for field in ("price_observed_at", "availability_observed_at"):
            require(
                variant[field] is None
                or timestamp(variant[field]) <= timestamp(record["observed_at"]),
                f"{field} is newer than the assembled snapshot observation",
            )
    if record.get("completeness", {}).get("variants") == "complete":
        require(
            record["variant_count_total"] in (None, len(variants)), "Incomplete variant enumeration"
        )
        require(
            bool(variants) or record["item_status"] != "active", "Active product needs variants"
        )
        require(
            all(
                any(v["options"].get(key) == value for v in variants)
                for key, allowed in values.items()
                for value in allowed
            ),
            "Declared option value is missing from complete variant enumeration",
        )
    return variants, image_ids


def _validate_facts(record, values, variants, image_ids):
    for collection in (
        "attributes",
        "composition",
        "measurements",
        "promotions",
        "size_guides",
        "care_instructions",
        "fit_notes",
    ):
        for entry in record[collection]:
            scope = entry["applies_to_options"]
            require(
                all(key in values and value in values[key] for key, value in scope.items()),
                f"Invalid scope in {collection}",
            )
            require(
                not scope or any(matches(v["options"], scope) for v in variants),
                f"Scope matches no real variant in {collection}",
            )
    for model in record["models"]:
        require(set(model["image_ids"]) <= image_ids, "Model references unknown image")
        require(
            any(matches(v["options"], model["worn_options"]) for v in variants),
            "Model references no real option selection",
        )
    for measure in record["measurements"]:
        exact = measure["value"] is not None and measure["min"] is None and measure["max"] is None
        ranged = (
            measure["value"] is None and measure["min"] is not None and measure["max"] is not None
        )
        require(exact or ranged, "Measurement needs an exact number OR min/max range")
        require(not ranged or measure["min"] <= measure["max"], "Reversed measurement range")


def _validate_guides(record, values, variants):
    guide_ids = [g["id"] for g in record["size_guides"]]
    require(len(set(guide_ids)) == len(guide_ids), "Duplicate size guide ID")
    for guide in record["size_guides"]:
        require(
            bool(guide["image_url"]) or bool(guide["rows"] and len(guide["columns"]) >= 2),
            "Size guide has neither usable table nor image",
        )
        columns = guide["columns"]
        for row in guide["rows"]:
            require(len(row["cells"]) == len(columns), "Size-chart column count mismatch")
            require(
                all(
                    key in values and value in values[key]
                    for key, value in row["option_values"].items()
                ),
                "Chart maps to unknown option",
            )
            require(
                not row["option_values"]
                or any(matches(v["options"], row["option_values"]) for v in variants),
                "Chart row maps to no real variant",
            )
        for column in columns:
            require(
                column["kind"] != "measurement" or column["unit"] is not None,
                "Chart measurement column has no unit",
            )


def _validate_promotions(record):
    for promotion in record["promotions"]:
        require(
            not (promotion["starts_at"] and promotion["ends_at"])
            or timestamp(promotion["starts_at"]) < timestamp(promotion["ends_at"]),
            "Promotion ends before it starts",
        )


def _validate_evidence(record):
    from services.products.catalog_contract_v5 import NEW_FIELDS

    section_paths = {
        "variants": ("variants", "options", "variant_count_total"),
        "images": ("images",),
        "siblings": ("sibling_item_codes",),
        "details": (
            "description_blocks",
            "attributes",
            "composition",
            "care_instructions",
            "rating",
        ),
        "sizing": (
            "category",
            "product_type",
            "audience",
            "age_group",
            "options",
            "models",
            "measurements",
            "fit_notes",
        ),
        "size_guides": ("size_guides",),
        "policies": ("shipping_text", "delivery_policy", "returns_policy"),
        "promotions": ("promotions",),
    }
    section_paths.update({name: (name,) for name in NEW_FIELDS})
    for section, state in record["completeness"].items():
        if state in {"partial", "unavailable"}:
            require(
                any(
                    issue["path"].split("/")[1] in section_paths[section]
                    for issue in record["field_issues"]
                ),
                f"Incomplete {section} requires a field issue",
            )
    for evidence in record["field_issues"] + record["provenance"]:
        value = record
        try:
            for segment in evidence["path"][1:].split("/"):
                segment = segment.replace("~1", "/").replace("~0", "~")
                value = value[int(segment)] if isinstance(value, list) else value[segment]
        except (KeyError, IndexError, ValueError, TypeError):
            raise ContractError(f"Evidence path does not exist: {evidence['path']}") from None


def _validate_metadata(record):
    if record["rating"]:
        require(record["rating"]["value"] <= record["rating"]["scale_max"], "Rating exceeds scale")
    require(
        record["item_code"] not in record["sibling_item_codes"], "Product cannot be its own sibling"
    )
    require(
        all(g["image_url"] is None or not g["rows"] for g in record["size_guides"]),
        "Return a table or an image chart, not duplicate representations",
    )
