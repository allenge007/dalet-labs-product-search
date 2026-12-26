"""Ingest the native supplier envelope without adapting or rewriting its V6 page."""

from copy import deepcopy

from jsonschema import Draft202012Validator, FormatChecker

from services.products import catalog_contract, catalog_contract_v5, product_page_v6
from services.products.catalog_contract import require, timestamp
from services.products.observation_time import within_receipt_time

VERSION = product_page_v6.VERSION
FIELDS = (
    "item_code", "title", "brand", "retailer_id", "retailer_name", "retailer_product_id",
    "product_url", "country", "currency", "price_basis", "category", "product_type",
    "age_group", "audience", "options", "variants", "default_variant_id",
    "variant_count_total", "images", "item_status", "observed_at",
)
SCHEMA = {
    "$schema": catalog_contract_v5.SCHEMA["$schema"], "type": "object",
    "additionalProperties": False,
    "required": ["schema_version", "product_page_v6", *FIELDS],
    "properties": {
        **{key: deepcopy(catalog_contract_v5.SCHEMA["properties"][key]) for key in FIELDS},
        "schema_version": {"const": VERSION}, "product_page_v6": {"type": "object"},
    },
    "$defs": deepcopy(catalog_contract_v5.SCHEMA["$defs"]),
}
SCHEMA["$defs"]["variant"]["properties"]["source_variant_id"] = {
    "type": ["string", "null"], "minLength": 1,
}
SCHEMA["$defs"]["variant"]["properties"].update({
    "purchasable": {"type": "boolean"},
    "catalog_format": {"const": VERSION},
})
VALIDATOR = Draft202012Validator(SCHEMA, format_checker=FormatChecker())


def validate(record):
    """Validate the native transport envelope and the unchanged renderer contract."""
    errors = list(VALIDATOR.iter_errors(record))
    require(not errors, "; ".join(f"{list(e.path)}: {e.message}" for e in errors[:5]))
    catalog_contract.validate_product_identity(record)
    page = product_page_v6.validate(record["product_page_v6"])
    require(page["item_code"] == record["item_code"], "V6 envelope/page item mismatch")
    choices = [variant["options"] for variant in record["variants"]]
    require(not page["selected_options"] or page["selected_options"] in choices,
            "V6 page selection is not an exact supplied variant")
    require(record["variant_count_total"] is None
            or record["variant_count_total"] == len(choices), "Incomplete V6 variant enumeration")
    require(choices or record["item_status"] != "active", "Active V6 product needs variants")
    for key in ("purchase", "common_purchase"):
        purchase = page[key]
        require(purchase["retailer_id"] == record["retailer_id"]
                and purchase["currency"] == record["currency"],
                "V6 purchase identity conflicts with envelope")
    return record


def normalize(row, record, previous, *, fetched_at):
    """Store original V6 content alongside retained older-client content and source evidence."""
    from services.products import catalog_content
    from services.products.variant_inventory import check_legacy_identity

    validate(record)
    require(record["item_code"] == row.get("item_code"), "Content belongs to another product")
    require(record["country"] == "US" and record["currency"] == "USD", "Wrong content market")
    require(within_receipt_time(timestamp(record["observed_at"]), timestamp(fetched_at)),
            "Future content observation")
    catalog_content.check_content_identity(row, record, previous)
    check_legacy_identity(row, record)
    source_hash = catalog_content.digest(record)
    if previous and previous["record_sha256"] == source_hash:
        return deepcopy(previous["projection"])
    require(not previous or timestamp(record["observed_at"]) > timestamp(previous["observed_at"]),
            "Stale or conflicting same-time content")
    old = (previous or {}).get("projection") or {}
    modules = _legacy_modules(record, old, source_hash)
    assets = {**deepcopy(old.get("asset_sets") or {}), source_hash: {
        "images": deepcopy(record["images"]), "media": [],
    }}
    return {
        "version": 1, "source_schema_version": VERSION,
        **{key: deepcopy(record[key]) for key in (
            "item_code", "retailer_id", "country", "currency", "observed_at", "brand",
            "title", "options", "retailer_name")},
        "record_sha256": source_hash,
        "catalog_identity": {key: deepcopy(row.get(key))
                             for key in ("shop_gid", "product_url", "variants")},
        "record_metadata": {key: deepcopy(value) for key, value in record.items()
                            if key not in {"product_page_v6", "variants", "images"}},
        "variant_options": {v["variant_id"]: deepcopy(v["options"]) for v in record["variants"]},
        "modules": modules, "asset_sets": assets,
        "native_page": deepcopy(record["product_page_v6"]),
        "native_source": {"record_sha256": source_hash, "observed_at": record["observed_at"],
                          "variant_options": {v["variant_id"]: deepcopy(v["options"])
                                              for v in record["variants"]}},
    }


def _legacy_modules(record, previous, source_hash):
    from services.products.catalog_content import GROUPS

    modules = deepcopy(previous.get("modules") or {})
    for name, fields in GROUPS.items():
        if name in modules:
            if modules[name]["state"] in {"available", "partial", "stale", "empty"}:
                modules[name]["state"] = "stale"
            continue
        modules[name] = {
            "state": "unknown", "value": {field: None for field in fields},
            "provenance": [], "observed_at": record["observed_at"],
            "asset_set_id": source_hash, "completeness": "unavailable", "field_issues": [],
        }
    return modules


def operation_product(record, projection, *, for_reviews=False):
    """Use native review assets and identities for existing review/delivery operations."""
    page = projection["native_page"]
    reviews = next(section.get("reviews") for section in page["common_sections"]
                   if section["id"] == "reviews") or {}
    assets = reviews.get("assets") or {}
    product = deepcopy(record)
    product.update(reviews=deepcopy(reviews.get("data")), rating=deepcopy(reviews.get("rating")),
                   commerce_details=deepcopy(page["common_purchase"]["commerce"]),
                   images=deepcopy(assets.get("images", [])),
                   media=deepcopy(assets.get("media", [])))
    if for_reviews:
        variants = projection["native_source"]["variant_options"]
        product["variants"] = [{"variant_id": key, "options": deepcopy(value)}
                               for key, value in variants.items()]
        values = {}
        for selection in variants.values():
            for key, value in selection.items():
                values.setdefault(key, set()).add(value)
        product["options"] = [{"name": key, "values": [{"value": value}
                               for value in sorted(options)]} for key, options in values.items()]
    return product
