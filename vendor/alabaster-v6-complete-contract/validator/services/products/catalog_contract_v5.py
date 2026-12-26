"""Additional semantic checks for the additive scene-product-v5 supplier contract."""

import json
from pathlib import Path


NEW_FIELDS = (
    "brand_details", "media", "content_sections", "reviews", "commerce_details", "highlights", "price_history",
    "delivery",
)
SCHEMA = json.loads(Path(__file__).with_name("catalog_contract_v5.schema.json").read_text())
REVIEW_PAGE_REQUEST_SCHEMA = {
    "$schema": SCHEMA["$schema"], "$ref": "#/$defs/v5_review_page_request",
    "$defs": SCHEMA["$defs"],
}
REVIEW_PAGE_SCHEMA = {
    "$schema": SCHEMA["$schema"], "$ref": "#/$defs/v5_review_page",
    "$defs": SCHEMA["$defs"],
}
_CANONICAL_FACTS = {
    "brand", "description_blocks", "attributes", "composition", "care_instructions",
    "fit_notes", "measurements", "models", "size_guides", "rating", "shipping_text",
    "delivery_policy", "returns_policy", "promotions", "title", "options", "age_group",
}
_SOURCE_TIMES = {"observed_at", "verified_at", "generated_at", "published_at", "updated_at"}


def validate(record, require, timestamp):
    """Check v5 references after full JSON Schema and existing v4 semantic validation."""
    context = _Context(record, require, timestamp)
    _validate_assets(context)
    _validate_brand(context)
    _validate_highlights(context)
    _validate_sections(context, record["content_sections"])
    _validate_reviews(context)
    _validate_commerce(context)
    _validate_price_history(context)
    _validate_delivery(context)
    for field in NEW_FIELDS:
        require(record.get(field) is not None
                or record["completeness"].get(field) != "complete",
                f"Null {field} is not a complete known result")
        _validate_times(context, record.get(field))
    for image in record["images"]:
        _validate_times(context, image)
    for evidence in record["provenance"]:
        if evidence["path"].split("/")[1] in NEW_FIELDS:
            _validate_times(context, evidence)
    return record


def validate_review_page_request(request, require, product=None):
    """Check a schema-valid page request against catalog capabilities when supplied."""
    if product is None:
        return request
    reviews = product.get("reviews")
    require(bool(reviews), "Product has no review source")
    require(request["item_code"] == product["item_code"], "Review request item mismatch")
    require(request["source_id"] == reviews["source_id"], "Review request source mismatch")
    capabilities = reviews["page_capabilities"]
    require(capabilities["status"] == "supported", "Review paging is not supported")
    require(request["limit"] <= capabilities["max_page_size"], "Review page limit exceeded")
    return request


def validate_review_page(page, require, timestamp, product=None):
    """Check a schema-valid review page; supplying product also checks local variant references."""
    validate_review_page_request(page["request"], require, product)
    context = _Context(page, require, timestamp, product)
    _validate_assets(context)
    _validate_review_entries(context, page["reviews"])
    _validate_review_results(context, page["reviews"])
    require(len(page["reviews"]) <= page["request"]["limit"], "Review page exceeds request limit")
    require(page["total_count"] is None or page["total_count"] >= len(page["reviews"]),
            "Review page exceeds source total")
    require(page["next_cursor"] is None or page["next_cursor"] != page["request"]["cursor"],
            "Review page repeats its input cursor")
    if page["completeness"] in {"partial", "unavailable"}:
        require(bool(page["field_issues"]), "Incomplete review page needs a field issue")
    for evidence in page["field_issues"] + page["provenance"]:
        _resolve(page, evidence["path"], require)
    _validate_times(context, page)
    return page


class _Context:
    def __init__(self, record, require, timestamp, product=None):
        self.record, self.require, self.timestamp = record, require, timestamp
        self.product = product if product is not None else record
        self.item_code = self.product.get("item_code") or record["request"]["item_code"]
        self.variants = {entry["variant_id"]: entry for entry in self.product.get("variants", [])}
        self.has_variants = "variants" in self.product
        self.values = {option["name"]: {value["value"] for value in option["values"]}
                       for option in self.product.get("options", [])}
        self.images = _unique(record["images"], "id", "image", require)
        self.media = _unique(record["media"], "id", "media", require)
        self.observed_at = timestamp(record["observed_at"])

    def scope(self, selection):
        if not self.has_variants:
            return
        self.require(all(key in self.values and value in self.values[key]
                         for key, value in selection.items()), "Invalid v5 option scope")
        self.require(not selection or any(_matches(variant["options"], selection)
                                          for variant in self.variants.values()),
                     "V5 scope matches no real variant")

    def image(self, identifier, roles=None):
        if identifier is None:
            return
        self.require(identifier in self.images, f"Unknown image reference: {identifier}")
        if roles is not None:
            self.require(self.images[identifier].get("role", "product") in roles,
                         f"Image has inappropriate role: {identifier}")

    def product_reference(self, reference):
        if reference["item_code"] != self.item_code:
            return
        if reference["retailer_id"] is not None and "retailer_id" in self.product:
            self.require(reference["retailer_id"] == self.product["retailer_id"],
                         "Local product reference changes retailer identity")
        if reference["variant_id"] is not None and self.has_variants:
            self.require(reference["variant_id"] in self.variants,
                         "Local product reference has unknown variant")


def _unique(entries, key, label, require):
    result = {entry[key]: entry for entry in entries}
    require(len(result) == len(entries), f"Duplicate {label} ID")
    return result


def _matches(selection, scope):
    return all(selection.get(key) == value for key, value in scope.items())


def _validate_assets(context):
    context.require(not (context.images.keys() & context.media.keys()),
                    "Image and non-image media IDs must not collide")
    for variant in context.record.get("variants", []):
        for identifier in variant["image_ids"]:
            context.image(identifier, {"product"})
    for model in context.record.get("models", []):
        for identifier in model["image_ids"]:
            context.image(identifier, {"product"})
    for medium in context.media.values():
        context.scope(medium["applies_to_options"])
        context.image(medium["poster_image_id"],
                      {"poster", "product", "content", "brand_story", "review"})
        if medium["type"] == "video":
            context.require(medium["mime_type"].startswith("video/"), "Video MIME type required")
            context.require(medium["model_scale_meters"] is None
                            and medium["model_up_axis"] is None, "Video has 3D-only metadata")
        else:
            context.require(medium["mime_type"].startswith("model/"), "Model MIME type required")
            context.require(medium["duration_seconds"] is None, "3D model has video duration")
            context.require(medium["model_scale_meters"] is None
                            or medium["model_scale_meters"] > 0, "Invalid model scale")


def _validate_brand(context):
    brand = context.record["brand_details"]
    if brand is None:
        return
    context.require(context.record["brand"] is not None, "Brand details need canonical brand")
    context.image(brand["logo_image_id"], {"brand_logo"})
    context.image(brand.get("background_image_id"), {"brand_story"})
    _validate_sections(context, brand["story_sections"])
    _unique(brand["collections"], "id", "brand collection", context.require)
    for collection in brand["collections"]:
        context.image(collection["image_id"], {"collection", "brand_story"})


def _validate_sections(context, sections):
    _unique(sections, "id", "content section", context.require)
    for section in sections:
        context.scope(section["applies_to_options"])
        keys = set()
        for block in section["blocks"]:
            if block["type"] == "specification_field":
                context.require(section["kind"] == "specifications",
                                "Specification fields belong in specification sections")
                identity = (block["key"], tuple(sorted(block["applies_to_options"].items())))
                context.require(identity not in keys, "Duplicate specification field scope")
                keys.add(identity)
            _validate_block(context, block)


def _validate_highlights(context):
    highlights = context.record["highlights"]
    if highlights is None:
        return
    for reference in highlights["bullets"]:
        path = reference["path"]
        value = _resolve(context.record, path, context.require)
        block = context.record["description_blocks"][int(path.split("/")[2])]
        context.require(block["type"] == "bullets" and isinstance(value, str),
                        "Highlights bullets must reference existing bullet items")


def _validate_block(context, block):
    if block["type"] == "specification_field":
        _validate_specification_field(context, block)
    elif block["type"] == "image":
        context.image(block["image_id"])
    elif block["type"] == "media":
        context.require(block["media_id"] in context.media, "Unknown content media reference")
    elif block["type"] == "field_reference":
        root = block["path"].split("/")[1].replace("~1", "/").replace("~0", "~")
        context.require(root in _CANONICAL_FACTS, "Content references a non-canonical field")
        _resolve(context.record, block["path"], context.require)


def _validate_specification_field(context, block):
    context.scope(block["applies_to_options"])
    known = block["status"] == "known"
    context.require(bool(block["references"]) == known,
                    "Known specification needs references; unknown fields cannot have values")
    context.require((block["reason"] is None) == known,
                    "Unavailable specification needs a reason; known field cannot have one")
    paths = [reference["path"] for reference in block["references"]]
    context.require(len(paths) == len(set(paths)), "Duplicate specification reference")
    for reference in block["references"]:
        _validate_block(context, reference)
        value = _resolve(context.record, reference["path"], context.require)
        context.require(value not in (None, [], {}, ""),
                        "Known specification references an empty fact")


def _validate_reviews(context):
    reviews = context.record["reviews"]
    if reviews is None:
        return
    context.require(set(reviews["variant_ids"]) <= context.variants.keys(),
                    "Review scope references unknown variants")
    context.require(reviews["scope"] != "variant" or bool(reviews["variant_ids"]),
                    "Variant review scope needs variant IDs")
    _validate_histogram(context, reviews)
    _unique(reviews["themes"], "id", "review theme", context.require)
    _validate_review_entries(context, reviews["preview"])
    _validate_review_results(context, reviews["preview"])
    _validate_review_capabilities(context, reviews)
    rated_count = sum(review["rating"] is not None for review in reviews["preview"])
    context.require(reviews["rating_count"] is None or rated_count <= reviews["rating_count"],
                    "Rated review preview exceeds rating count")
    count = (context.record["rating"] or {}).get("review_count")
    if count is not None:
        context.require(len(reviews["preview"]) <= count, "Review preview exceeds review count")
        if reviews["preview_is_complete"] is True:
            context.require(len(reviews["preview"]) == count, "Complete review preview is partial")
    summary = reviews["summary"]
    if summary is not None and summary["method"] == "model_generated":
        context.require(bool(summary["generator"] and summary["disclosure"]),
                        "Model-generated review summary needs generator and disclosure")


def _validate_histogram(context, reviews):
    histogram, rating = reviews["histogram"], context.record["rating"]
    if histogram is None:
        return
    context.require(rating is not None, "Histogram needs canonical aggregate rating scale")
    bins = _unique(histogram["bins"], "rating", "histogram rating", context.require)
    context.require(all(value <= rating["scale_max"] for value in bins),
                    "Histogram exceeds aggregate rating scale")
    denominator = (reviews["rating_count"] if histogram["population"] == "ratings"
                   else rating["review_count"])
    context.require(denominator is not None, "Histogram population count is unknown")
    total = sum(entry["count"] for entry in histogram["bins"])
    context.require(total <= denominator, "Histogram exceeds its population")
    if histogram["completeness"] == "complete":
        context.require(total == denominator, "Complete histogram does not cover its population")


def _validate_review_entries(context, reviews):
    _unique(reviews, "id", "review", context.require)
    for review in reviews:
        if review["rating"] is not None:
            context.require(review["rating"]["value"] <= review["rating"]["scale_max"],
                            "Individual review exceeds its rating scale")
        context.scope(review["selected_options"])
        if review["variant_id"] is not None and context.has_variants:
            context.require(review["variant_id"] in context.variants, "Unknown review variant")
            context.require(_matches(context.variants[review["variant_id"]]["options"],
                                     review["selected_options"]), "Review variant/options disagree")
        for identifier in review["image_ids"]:
            context.image(identifier, {"review"})
        for identifier in review["media_ids"]:
            context.require(identifier in context.media, "Unknown review media reference")
            medium = context.media[identifier]
            context.require(medium["role"] == "review" and medium["type"] == "video",
                            "Review media must be a review video")


def _validate_review_capabilities(context, reviews):
    capabilities = reviews["page_capabilities"]
    if capabilities["status"] == "supported":
        context.require(bool(capabilities["operation_reference"]
                             and capabilities["max_page_size"]),
                        "Supported review paging is missing operation/page limit")
    else:
        context.require(capabilities["operation_reference"] is None
                        and capabilities["max_page_size"] is None,
                        "Unavailable review paging advertises an operation/page limit")
    _unique(reviews["actions"], "kind", "review action", context.require)
    for action in reviews["actions"]:
        if action["status"] == "supported":
            context.require(bool(action["operation_reference"] or action["destination_url"]),
                            "Supported review action has no operation or destination")


def _validate_review_results(context, reviews):
    source = context.product.get("reviews")
    scope = source["variant_ids"] if isinstance(source, dict) else []
    for review in reviews:
        _validate_review_variants(context, review, scope, "scope")


def _validate_review_variants(context, review, allowed, label):
    if not allowed:
        return
    if review["variant_id"] is not None:
        context.require(review["variant_id"] in allowed,
                        f"Review contradicts declared variant {label}")
    if review["selected_options"] and context.has_variants:
        context.require(any(_matches(context.variants[identifier]["options"],
                                     review["selected_options"]) for identifier in allowed),
                        f"Review options contradict declared variant {label}")


def _validate_commerce(context):
    commerce = context.record["commerce_details"]
    if commerce is None:
        return
    offers = _unique(commerce["offer_references"], "id", "offer", context.require)
    for offer in offers.values():
        _validate_offer(context, offer)
    _unique(commerce["return_rules"], "id", "return rule", context.require)
    for rule in commerce["return_rules"]:
        context.scope(rule["applies_to_options"])
        context.require(set(rule["offer_ids"]) <= offers.keys(), "Return rule has unknown offer")


def _validate_offer(context, offer):
    root_variant = offer["root_variant_id"]
    context.require(root_variant is None or root_variant in context.variants,
                    "Offer references unknown root variant")
    context.product_reference(offer["product"])
    if offer["product"]["item_code"] == context.item_code and root_variant is not None:
        context.require(offer["product"]["variant_id"] in (None, root_variant),
                        "Same-item offer changes its root variant identity")
    if offer["equivalence"] == "exact_variant":
        context.require(root_variant is not None and offer["product"]["variant_id"] is not None
                        and offer["verification"] == "source_confirmed"
                        and offer["verified_at"] is not None,
                        "Exact-variant offer requires verified variant identity")
    if offer["verification"] == "source_confirmed":
        context.require(offer["verified_at"] is not None, "Verified offer needs timestamp")


def _validate_times(context, value, ceiling=None):
    ceiling = context.observed_at if ceiling is None else ceiling
    if isinstance(value, list):
        for entry in value:
            _validate_times(context, entry, ceiling)
    elif isinstance(value, dict):
        for key in _SOURCE_TIMES:
            if value.get(key) is not None:
                context.require(context.timestamp(value[key]) <= ceiling,
                                f"V5 {key} is newer than enclosing observation")
        _validate_time_pairs(context, value)
        if value.get("observed_at") is not None:
            ceiling = min(ceiling, context.timestamp(value["observed_at"]))
        for entry in value.values():
            _validate_times(context, entry, ceiling)


def _validate_time_pairs(context, value):
    observed, expires = value.get("observed_at"), value.get("expires_at")
    if expires is not None:
        context.require(observed is not None, "Expiring v5 data needs an observation time")
        context.require(context.timestamp(observed) < context.timestamp(expires),
                        "V5 expiry does not follow observation")
    published, updated = value.get("published_at"), value.get("updated_at")
    if published is not None and updated is not None:
        context.require(context.timestamp(published) <= context.timestamp(updated),
                        "Review update precedes publication")
    if observed is not None and value.get("verified_at") is not None:
        context.require(context.timestamp(value["verified_at"]) <= context.timestamp(observed),
                        "Offer verification is newer than its observation")


def _resolve(record, path, require):
    value = record
    for segment in path[1:].split("/"):
        segment = segment.replace("~1", "/").replace("~0", "~")
        if isinstance(value, list):
            require(segment.isdigit() and str(int(segment)) == segment,
                    f"Invalid array pointer: {path}")
            index = int(segment)
            require(index < len(value), f"Pointer does not exist: {path}")
            value = value[index]
        else:
            require(isinstance(value, dict) and segment in value,
                    f"Pointer does not exist: {path}")
            value = value[segment]
    return value


def _validate_price_history(context):
    record = context.record
    context.require(("price_history" in record) == ("price_history" in record["completeness"]),
                    "Price history and its completeness must be supplied together")
    history = record.get("price_history")
    if history is None:
        return
    _unique(history["series"], "variant_id", "price history variant", context.require)
    for series in history["series"]:
        variant = context.variants.get(series["variant_id"])
        context.require(variant is not None, "Price history has unknown variant")
        context.require(series["retailer_id"] == record["retailer_id"],
                        "Price history changes retailer")
        context.require(series["currency"] == record["currency"],
                        "Price history changes currency")
        context.require(series["applies_to_options"] == variant["options"],
                        "Price history needs the complete exact variant scope")
        stamps = [context.timestamp(point["observed_at"]) for point in series["observations"]]
        context.require(all(left < right for left, right in zip(stamps, stamps[1:])),
                        "Price history observations must be unique and ordered")
        context.require(all(stamp <= context.observed_at for stamp in stamps),
                        "Price history contains a future observation")


def _validate_delivery(context):
    record = context.record
    context.require(("delivery" in record) == ("delivery" in record["completeness"]),
                    "Delivery and its completeness must be supplied together")
    delivery = record.get("delivery")
    if delivery is None:
        return
    seen = []
    for option in delivery["options"]:
        context.require(option not in seen, "Duplicate delivery option")
        seen.append(option)
        context.scope(option.get("applies_to_options") or {})
        estimate = option["time"]
        if estimate is not None:
            minimum, maximum = estimate["min_days"], estimate["max_days"]
            context.require(minimum is not None or maximum is not None,
                            "Unknown shipping time must be null")
            context.require(minimum is None or maximum is None or minimum <= maximum,
                            "Reversed shipping time range")
        threshold = option.get("free_shipping")
        if threshold is not None and option["price"] is not None:
            context.require(threshold["currency"] == option["price"]["currency"],
                            "Free shipping threshold changes the option currency")
