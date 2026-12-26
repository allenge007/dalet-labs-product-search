"""Stage 3 — Deterministic Alabaster `scene-product-v6` Assembler.

Guarantees:
1. Calls `verify_ir_grounding(ir)` before assembly — rejects any field missing a valid EvidencePointer.
2. Enforces exact V6 per-field nullability whitelist (`options[].kind`, `options[].customer_option`,
   `options[].label`, omitting `variants[].purchasable` & `variants[].catalog_format` when absent).
3. Builds all 7 ordered sections, all 5 specification tabs, and all 36 fixed specification rows
   matching `product_page_manifest_v6.json` verbatim.
4. Enforces strict `common` vs `selected` isolation: only facts verified identical across ALL
   variants enter `common_sections`; variant-specific facts remain strictly in `sections`.
5. Plain paragraphs for fit notes (zero Markdown tables, zero escaped HTML), deterministic
   typed measurement rows matching `product_specifications_v6.measurement_row`, and ZERO invented
   policies, brand stories, model measurements, reviews, or size guides.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from dalet_search.contract.ir import (
    EvidencePointer,
    MeasurementIR,
    ProductIR,
    VariantIR,
    verify_ir_grounding,
)
from dalet_search.contract.validation import load_official_manifest

SCHEMA_VERSION = "scene-product-v6"
_UNKNOWN_SPEC_REASON = "No explicit source value was mapped to this destination."


def _stable_item_code(retailer_id: str, retailer_product_id: str | None, product_url: str) -> str:
    key = f"{retailer_id}|{retailer_product_id or product_url}"
    return "itm_" + hashlib.sha256(key.encode("utf-8")).hexdigest()


def _number_text(value: float) -> str:
    return str(int(value)) if value == int(value) else str(value)


def _format_measurement_value(m: MeasurementIR) -> str | None:
    if m.value is not None:
        return _number_text(m.value)
    parts = [_number_text(v) for v in (m.min_value, m.max_value) if v is not None]
    return "–".join(parts) if parts else None


def _source_measurement_dict(m: MeasurementIR) -> dict[str, Any]:
    return {
        "label": m.label,
        "subject": m.subject,
        "value": m.value,
        "min": m.min_value,
        "max": m.max_value,
        "unit": m.unit,
        "method": m.method,
        "applies_to_options": dict(m.applies_to_options),
    }


def _scope_matches(selection: dict[str, str], scope: dict[str, str]) -> bool:
    return all(selection.get(k) == v for k, v in scope.items())


def _norm_key(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_") or "detail"


def _provenance_entry(path: str, ev: EvidencePointer, observed_at: str) -> dict[str, Any]:
    return {
        "path": path,
        "source_url": ev.source_url,
        "source_reference": f"{ev.locator} (sha256:{ev.snapshot_sha256[:12]})",
        "method": ev.method,
        "observed_at": observed_at,
    }


def _field_issue_entry(path: str, detail: str, source_url: str) -> dict[str, Any]:
    return {
        "path": path,
        "reason": "not_exposed_by_retailer",
        "source_url": source_url,
        "detail": detail,
    }


def assemble_v6_response(ir: ProductIR) -> dict[str, Any]:
    """Deterministically assemble a complete `scene-product-v6` response from a grounded ProductIR."""
    # Mandatory grounding gate: raises UngroundedFieldError if any field lacks a valid pointer.
    verify_ir_grounding(ir)

    manifest = load_official_manifest()
    item_code = _stable_item_code(
        ir.retailer_id.value,
        ir.retailer_product_id.value if ir.retailer_product_id else None,
        ir.product_url.value,
    )

    # Select default variant for `selected_options`
    selected_variant = _choose_selected_variant(ir)
    selected_options = dict(selected_variant.options)

    # Build envelope options
    options_out: list[dict[str, Any]] = []
    for opt in ir.options:
        options_out.append(
            {
                "name": opt.name,
                "label": opt.label,
                "kind": opt.kind,
                "values": [
                    {
                        "value": v.value,
                        "label": v.label,
                        "size_system": v.size_system,
                        "size_system_raw": v.size_system_raw,
                    }
                    for v in opt.values
                ],
                "customer_option": bool(opt.customer_option),
            }
        )

    # Build envelope images
    images_by_id: dict[str, dict[str, Any]] = {}
    images_out: list[dict[str, Any]] = []
    for img in ir.images:
        img_obj: dict[str, Any] = {
            "id": img.id,
            "url": img.url,
            "role": img.role,
            "alt": img.alt,
            "caption": None,
            "width": img.width,
            "height": img.height,
            "locale": None,
            "observed_at": ir.observed_at,
            "expires_at": None,
        }
        images_by_id[img.id] = img_obj
        images_out.append(img_obj)

    # Build envelope variants (preserve ALL sold-out variants; omit absent purchasable/catalog_format)
    variants_out: list[dict[str, Any]] = []
    for v in ir.variants:
        var_obj: dict[str, Any] = {
            "variant_id": v.variant_id,
            "product_url": v.product_url,
            "options": dict(v.options),
            "price_minor": v.price_minor,
            "compare_at_price_minor": v.compare_at_price_minor,
            "price_observed_at": ir.observed_at,
            "availability": v.availability,
            "availability_observed_at": ir.observed_at,
            "image_ids": list(v.image_ids),
            "image_mapping_status": v.image_mapping_status,
            "source_variant_id": v.source_variant_id,
        }
        # Disputed V6 fields: omit when absent, NEVER emit null!
        if v.purchasable is not None:
            var_obj["purchasable"] = bool(v.purchasable)
        if v.catalog_format is not None:
            var_obj["catalog_format"] = v.catalog_format
        variants_out.append(var_obj)

    selected_sections = _build_sections(
        ir,
        manifest=manifest,
        images_by_id=images_by_id,
        is_common=False,
        selected_variant=selected_variant,
        selected_options=selected_options,
    )
    common_sections = _build_sections(
        ir,
        manifest=manifest,
        images_by_id=images_by_id,
        is_common=True,
        selected_variant=selected_variant,
        selected_options=selected_options,
    )

    purchase = _build_purchase(ir)
    common_purchase = _build_purchase(ir)

    header_status = {
        "brand_logo": "missing",
        "hero_media": "missing",
        "model_caption": "missing",
    }
    source_metadata = _build_source_metadata(ir)

    product_page_v6: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "item_code": item_code,
        "selected_options": selected_options,
        "sections": selected_sections,
        "common_sections": common_sections,
        "diagnostics": [],
        "source_metadata": source_metadata,
        "purchase": purchase,
        "common_purchase": common_purchase,
        "brand_logo": None,
        "hero_media": [],
        "common_hero_media": [],
        "model_caption": None,
        "common_model_caption": None,
        "header_status": dict(header_status),
        "common_header_status": dict(header_status),
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "item_code": item_code,
        "title": ir.title.value,
        "brand": ir.brand.value if ir.brand else None,
        "retailer_id": ir.retailer_id.value,
        "retailer_name": ir.retailer_name.value,
        "retailer_product_id": ir.retailer_product_id.value if ir.retailer_product_id else None,
        "product_url": ir.product_url.value,
        "country": ir.country.value,
        "currency": ir.currency.value,
        "price_basis": ir.price_basis.value,
        "category": ir.category.value if ir.category else None,
        "product_type": ir.product_type.value if ir.product_type else None,
        "age_group": ir.age_group.value if ir.age_group else None,
        "audience": ir.audience.value if ir.audience else None,
        "options": options_out,
        "variants": variants_out,
        "default_variant_id": ir.default_variant_id.value if ir.default_variant_id else None,
        "variant_count_total": ir.variant_count_total.value if ir.variant_count_total else None,
        "images": images_out,
        "item_status": "active",
        "observed_at": ir.observed_at,
        "product_page_v6": product_page_v6,
    }


def _choose_selected_variant(ir: ProductIR) -> VariantIR:
    if ir.default_variant_id is not None:
        for v in ir.variants:
            if v.variant_id == ir.default_variant_id.value:
                return v
    return next((v for v in ir.variants if v.availability == "in_stock"), ir.variants[0])


def _build_purchase(ir: ProductIR) -> dict[str, Any]:
    """Never invent shipping policies, delivery windows, or return rules."""
    return {
        "shipping_text": None,
        "delivery": None,
        "returns_summary": None,
        "delivery_policy": None,
        "returns_policy": None,
        "commerce": None,
        "price_history": None,
        "promotions": None,
        "retailer_id": ir.retailer_id.value,
        "retailer_name": ir.retailer_name.value,
        "currency": ir.currency.value,
        "content_status": {
            "shipping_text": "missing",
            "delivery": "missing",
            "commerce": "missing",
            "price_history": "missing",
            "promotions": "missing",
            "returns_summary": "missing",
            "delivery_policy": "missing",
            "returns_policy": "missing",
        },
    }


def _build_sections(
    ir: ProductIR,
    *,
    manifest: dict[str, Any],
    images_by_id: dict[str, dict[str, Any]],
    is_common: bool,
    selected_variant: VariantIR,
    selected_options: dict[str, str],
) -> list[dict[str, Any]]:
    return [
        _build_highlights_section(ir),
        _build_size_and_fit_section(ir, is_common=is_common, selected_options=selected_options),
        _build_specifications_section(
            ir,
            manifest=manifest,
            is_common=is_common,
            selected_variant=selected_variant,
            selected_options=selected_options,
        ),
        _build_media_section(
            ir, images_by_id=images_by_id, is_common=is_common, selected_variant=selected_variant
        ),
        _build_brand_section(),
        _build_description_section(ir),
        _build_reviews_section(ir),
    ]


def _build_highlights_section(ir: ProductIR) -> dict[str, Any]:
    items = [b.value for b in ir.highlights if b.value.strip()]
    if items:
        return {
            "id": "highlights",
            "kind": "highlights",
            "region": "details",
            "title": "Top highlights",
            "presentation": "stack",
            "expanded": True,
            "state": "available",
            "groups": [
                {
                    "id": "highlights",
                    "title": None,
                    "blocks": [{"type": "bullets", "items": items}],
                }
            ],
            "content_status": {"bullets": "provided"},
        }
    return {
        "id": "highlights",
        "kind": "highlights",
        "region": "details",
        "title": "Top highlights",
        "presentation": "stack",
        "expanded": True,
        "state": "unavailable",
        "groups": [],
        "content_status": {"bullets": "missing"},
    }


def _build_size_and_fit_section(
    ir: ProductIR,
    *,
    is_common: bool,
    selected_options: dict[str, str],
) -> dict[str, Any]:
    # Filter measurements strictly by scope (common = only applies_to_options == {})
    meas_blocks: list[dict[str, Any]] = []
    for m in ir.measurements:
        if is_common and m.applies_to_options:
            continue
        if not is_common and m.applies_to_options and not _scope_matches(
            selected_options, m.applies_to_options
        ):
            continue
        val_text = _format_measurement_value(m)
        if not val_text:
            continue
        meas_blocks.append(
            {
                "type": "row",
                "label": m.label,
                "value": val_text,
                "unit": m.unit,
                "subject": m.subject,
                "method": m.method,
                "source_measurement": _source_measurement_dict(m),
            }
        )

    # Fit notes: plain paragraphs only (no Markdown tables!)
    fit_blocks: list[dict[str, Any]] = [
        {"type": "paragraph", "text": note.value}
        for note in ir.fit_notes
        if note.value.strip() and "|" not in note.value
    ]

    groups: list[dict[str, Any]] = []
    # Reference order mandated by product_page_v6.py: measurements before fit_notes!
    if meas_blocks:
        groups.append({"id": "measurements", "title": None, "blocks": meas_blocks})
    if fit_blocks:
        groups.append({"id": "fit_notes", "title": None, "blocks": fit_blocks})

    status = {
        "measurements": "provided" if meas_blocks else "missing",
        "fit_notes": "provided" if fit_blocks else "missing",
        "models": "missing",
        "size_guide": "missing",
    }
    state = "partial" if groups else "unavailable"
    return {
        "id": "size_and_fit",
        "kind": "size_and_fit",
        "region": "details",
        "title": "Size & Fit",
        "presentation": "stack",
        "expanded": False,
        "state": state,
        "groups": groups,
        "models": [],
        "content_status": status,
    }


def _build_specifications_section(
    ir: ProductIR,
    *,
    manifest: dict[str, Any],
    is_common: bool,
    selected_variant: VariantIR,
    selected_options: dict[str, str],
) -> dict[str, Any]:
    spec_groups_manifest = manifest["specification_groups"]

    # Initialize all 5 tabs and 36 fixed positions in exact manifest order
    fixed: dict[str, dict[str, dict[str, Any]]] = {}
    extras: dict[str, list[dict[str, Any]]] = {}
    for g in spec_groups_manifest:
        gid = g["id"]
        extras[gid] = []
        fixed[gid] = {
            f["key"]: {
                "type": "row",
                "key": f["key"],
                "label": f["label"],
                "status": "unknown",
                "value": None,
                "reason": _UNKNOWN_SPEC_REASON,
                "unit": None,
                "subject": None,
                "source_refs": [],
            }
            for f in g["fields"]
        }

    def _set_fixed(
        tab: str,
        key: str,
        val: str,
        *,
        path: str,
        rule: str,
        raw_value: Any,
        reason_override: str | None = None,
    ) -> None:
        row = fixed[tab][key]
        row["status"] = "known"
        row["value"] = val
        row["reason"] = reason_override
        row["source_refs"].append(
            {
                "source": ir.snapshot_sha256,
                "path": path,
                "rule": rule,
                "value": raw_value,
            }
        )

    def _set_unknown_reason(tab: str, key: str, reason: str) -> None:
        row = fixed[tab][key]
        if row["status"] != "known":
            row["reason"] = reason

    # 1. Option-derived specs (Color, Pattern) — strict common vs selected isolation!
    for opt in ir.options:
        if opt.kind not in {"color", "pattern"}:
            continue
        all_vals = {v.options.get(opt.name) for v in ir.variants if v.options.get(opt.name)}
        if not is_common:
            sel_val = selected_options.get(opt.name)
            if sel_val:
                _set_fixed(
                    "style",
                    opt.kind,
                    sel_val,
                    path="/options",
                    rule="selected_option",
                    raw_value=sel_val,
                )
        else:
            if len(all_vals) == 1:
                only_val = next(iter(all_vals))
                _set_fixed(
                    "style",
                    opt.kind,
                    only_val,
                    path="/options",
                    rule="typed_root",
                    raw_value=only_val,
                )
            elif len(all_vals) > 1:
                _set_unknown_reason(
                    "style",
                    opt.kind,
                    f"{opt.kind.title()} varies across product variants.",
                )

    # 2. Brand Name (common across all variants)
    if ir.brand is not None:
        _set_fixed(
            "item_details",
            "brand_name",
            ir.brand.value,
            path="/brand",
            rule="typed_root",
            raw_value=[ir.brand.value],
        )

    # 3. UPC (variant-specific unless verified identical across ALL variants!)
    all_upcs = [v.upc for v in ir.variants]
    if not is_common:
        if selected_variant.upc:
            _set_fixed(
                "item_details",
                "upc",
                selected_variant.upc,
                path="/variants/upc",
                rule="typed_root",
                raw_value=selected_variant.upc,
            )
    else:
        unique_upcs = {u for u in all_upcs if u}
        if len(unique_upcs) == 1 and all(u == next(iter(unique_upcs)) for u in all_upcs):
            only_upc = next(iter(unique_upcs))
            _set_fixed(
                "item_details",
                "upc",
                only_upc,
                path="/variants/upc",
                rule="typed_root",
                raw_value=only_upc,
            )
        elif unique_upcs:
            _set_unknown_reason("item_details", "upc", "UPC varies across product variants.")

    # 4. Customer Reviews aggregate summary
    if ir.rating is not None:
        r_text = f"{ir.rating.value:g} out of {ir.rating.scale_max:g} stars"
        if ir.rating.review_count is not None:
            r_text += f" ({ir.rating.review_count} reviews)"
        _set_fixed(
            "item_details",
            "customer_reviews",
            r_text,
            path="/rating",
            rule="typed_root",
            raw_value=[r_text],
        )

    # 5. Material Composition & Care Instructions (product-wide)
    if ir.composition:
        comp_vals = [c.value for c in ir.composition]
        _set_fixed(
            "materials_care",
            "material_type",
            "\n".join(comp_vals),
            path="/composition",
            rule="typed_root",
            raw_value=comp_vals,
        )
    if ir.care_instructions:
        care_vals = [c.value for c in ir.care_instructions]
        _set_fixed(
            "materials_care",
            "product_care_instructions",
            "\n".join(care_vals),
            path="/care_instructions",
            rule="typed_root",
            raw_value=care_vals,
        )

    # 6. Variant-specific facts (`selected_variant.variant_facts`) — strict common vs selected isolation!
    def _add_extra(
        tab: str,
        label: str,
        value: str,
        *,
        path: str,
        rule: str,
        raw_value: Any,
        unit: str | None = None,
        subject: str | None = None,
        method: str | None = None,
        source_measurement: dict[str, Any] | None = None,
    ) -> None:
        base_key = "extra_" + _norm_key(label)
        existing_keys = {b["key"] for b in extras[tab]} | set(fixed[tab].keys())
        key = base_key
        counter = 1
        while key in existing_keys:
            key = f"{base_key}_{counter}"
            counter += 1
        row: dict[str, Any] = {
            "type": "row",
            "key": key,
            "label": label,
            "status": "known",
            "value": value,
            "reason": None,
            "unit": unit,
            "subject": subject,
            "source_refs": [
                {
                    "source": ir.snapshot_sha256,
                    "path": path,
                    "rule": rule,
                    "value": raw_value,
                }
            ],
        }
        if method is not None:
            row["method"] = method
        if source_measurement is not None:
            row["source_measurement"] = source_measurement
        extras[tab].append(row)

    if not is_common:
        for fact_label, grounded in selected_variant.variant_facts.items():
            if fact_label.upper() == "UPC":
                continue  # Already mapped to fixed item_details.upc
            _add_extra(
                "item_details",
                fact_label,
                grounded.value,
                path=f"/variants/{selected_variant.variant_id}/{fact_label}",
                rule="typed_root",
                raw_value=grounded.value,
            )
    else:
        # Only promote a variant_fact into `common` if EVERY variant has the EXACT same value!
        first_facts = ir.variants[0].variant_facts
        for fact_label, grounded in first_facts.items():
            if fact_label.upper() == "UPC":
                continue
            if all(
                fact_label in v.variant_facts and v.variant_facts[fact_label].value == grounded.value
                for v in ir.variants
            ):
                _add_extra(
                    "item_details",
                    fact_label,
                    grounded.value,
                    path=f"/variants/common/{fact_label}",
                    rule="typed_root",
                    raw_value=grounded.value,
                )

    # 7. Explicit Attributes (respecting applies_to_options isolation!)
    for idx, attr in enumerate(ir.attributes):
        if is_common and attr.applies_to_options:
            continue
        if not is_common and attr.applies_to_options and not _scope_matches(
            selected_options, attr.applies_to_options
        ):
            continue
        tab = (
            "materials_care"
            if attr.kind == "material"
            else "style"
            if attr.kind in {"color", "pattern", "finish"}
            else "item_details"
        )
        _add_extra(
            tab,
            attr.name,
            attr.value,
            path=f"/attributes/{idx}",
            rule="canonical_attribute",
            raw_value=attr.value,
        )

    # 8. Explicit Measurements as extra_* rows in `measurements` tab (respecting scope!)
    for idx, m in enumerate(ir.measurements):
        if is_common and m.applies_to_options:
            continue
        if not is_common and m.applies_to_options and not _scope_matches(
            selected_options, m.applies_to_options
        ):
            continue
        val_text = _format_measurement_value(m)
        if not val_text:
            continue
        _add_extra(
            "measurements",
            m.label,
            val_text,
            path=f"/measurements/{idx}",
            rule="typed_root",
            raw_value=_source_measurement_dict(m),
            unit=m.unit,
            subject=m.subject,
            method=m.method,
            source_measurement=_source_measurement_dict(m),
        )

    groups_out = [
        {
            "id": g["id"],
            "title": g["title"],
            "blocks": [*fixed[g["id"]].values(), *extras[g["id"]]],
        }
        for g in spec_groups_manifest
    ]

    all_rows = [row for grp in groups_out for row in grp["blocks"]]
    any_known = any(row["status"] == "known" for row in all_rows)
    all_known = all(row["status"] == "known" for row in all_rows)
    state = "available" if all_known else ("partial" if any_known else "unavailable")

    return {
        "id": "specifications",
        "kind": "specifications",
        "region": "details",
        "title": "Product specifications",
        "presentation": "tabs",
        "expanded": False,
        "state": state,
        "groups": groups_out,
        "content_status": {},
    }


def _build_media_section(
    ir: ProductIR,
    *,
    images_by_id: dict[str, dict[str, Any]],
    is_common: bool,
    selected_variant: VariantIR,
) -> dict[str, Any]:
    if not is_common:
        chosen_ids = [iid for iid in selected_variant.image_ids if iid in images_by_id]
    else:
        # Strict common isolation:
        # 1) Prefer independently shared product-level images (never variant-exclusive colors).
        # 2) Otherwise intersect variant image_ids ONLY when EVERY variant has explicit
        #    (`complete`) image mapping — never promote inferred/partial fallback images!
        if ir.shared_image_ids:
            chosen_ids = [iid for iid in ir.shared_image_ids if iid in images_by_id]
        elif all(v.image_mapping_status == "complete" for v in ir.variants):
            first_ids = ir.variants[0].image_ids
            variant_id_sets = [set(v.image_ids) for v in ir.variants]
            chosen_ids = [
                iid
                for iid in first_ids
                if iid in images_by_id and all(iid in id_set for id_set in variant_id_sets)
            ]
        else:
            chosen_ids = []

    if chosen_ids:
        blocks = [{"type": "image", "image": images_by_id[iid]} for iid in chosen_ids]
        return {
            "id": "media",
            "kind": "media",
            "region": "details",
            "title": "Images and videos",
            "presentation": "gallery",
            "expanded": False,
            "state": "partial",
            "groups": [{"id": "media", "title": None, "blocks": blocks}],
            "content_status": {"images": "provided", "videos": "missing"},
        }
    return {
        "id": "media",
        "kind": "media",
        "region": "details",
        "title": "Images and videos",
        "presentation": "gallery",
        "expanded": False,
        "state": "unavailable",
        "groups": [],
        "content_status": {"images": "missing", "videos": "missing"},
    }


def _build_brand_section() -> dict[str, Any]:
    """Never invent brand stories or brand assets."""
    return {
        "id": "brand",
        "kind": "brand",
        "region": "explore",
        "title": "About the Brand",
        "presentation": "cards",
        "expanded": False,
        "state": "unavailable",
        "groups": [],
        "content_status": {
            "stories": "missing",
            "images": "missing",
            "videos": "missing",
            "collections": "missing",
            "background_image": "missing",
        },
    }


def _build_description_section(ir: ProductIR) -> dict[str, Any]:
    blocks = [
        {"type": "paragraph", "text": p.value}
        for p in ir.description_paragraphs
        if p.value.strip()
    ]
    if blocks:
        return {
            "id": "description",
            "kind": "description",
            "region": "explore",
            "title": "Product Description",
            "presentation": "stack",
            "expanded": True,
            "state": "partial",
            "groups": [{"id": "description", "title": None, "blocks": blocks}],
            "content_status": {"narrative": "provided", "images": "missing", "videos": "missing"},
        }
    return {
        "id": "description",
        "kind": "description",
        "region": "explore",
        "title": "Product Description",
        "presentation": "stack",
        "expanded": True,
        "state": "unavailable",
        "groups": [],
        "content_status": {"narrative": "missing", "images": "missing", "videos": "missing"},
    }


def _build_reviews_section(ir: ProductIR) -> dict[str, Any]:
    """Populate ONLY when explicit source rating exists; never invent ratings or summaries."""
    if ir.rating is None:
        return {
            "id": "reviews",
            "kind": "reviews",
            "region": "reviews",
            "title": "Customer reviews",
            "presentation": "stack",
            "expanded": True,
            "state": "unavailable",
            "groups": [],
            "content_status": {
                "rating": "missing",
                "rating_count": "missing",
                "summary": "missing",
                "images": "missing",
                "videos": "missing",
                "written_reviews": "missing",
            },
        }

    rating_obj = {
        "value": ir.rating.value,
        "scale_max": ir.rating.scale_max,
        "review_count": ir.rating.review_count,
        "source_url": ir.rating.source_url,
    }
    has_rating_count = ir.rating.rating_count is not None or ir.rating.review_count is not None
    data_obj = None
    if ir.rating.rating_count is not None:
        data_obj = {
            "aggregate_rating_path": "/rating",
            "source_id": f"{ir.retailer_id.value}-jsonld",
            "source_product_id": ir.retailer_product_id.value if ir.retailer_product_id else None,
            "source_url": ir.rating.source_url,
            "scope": "product",
            "variant_ids": [],
            "countries": ["US"],
            "locale": None,
            "rating_count": ir.rating.rating_count,
            "histogram": None,
            "summary": None,
            "themes": [],
            "preview": [],
            "preview_is_complete": None,
            "page_capabilities": {
                "status": "unsupported",
                "operation_reference": None,
                "max_page_size": None,
            },
            "actions": [],
            "observed_at": ir.observed_at,
            "expires_at": None,
        }

    return {
        "id": "reviews",
        "kind": "reviews",
        "region": "reviews",
        "title": "Customer reviews",
        "presentation": "stack",
        "expanded": True,
        "state": "partial",
        "groups": [],
        "reviews": {
            "kind": "customer",
            "data": data_obj,
            "rating": rating_obj,
            "assets": {"images": [], "media": []},
        },
        "content_status": {
            "rating": "provided",
            "rating_count": "provided" if has_rating_count else "missing",
            "summary": "missing",
            "images": "missing",
            "videos": "missing",
            "written_reviews": "missing",
        },
    }


def _build_source_metadata(ir: ProductIR) -> dict[str, Any]:
    sha = ir.snapshot_sha256
    obs = ir.observed_at
    url = ir.product_url.value

    modules: dict[str, Any] = {
        "title": {
            "state": "available",
            "asset_set_id": sha,
            "observed_at": obs,
            "provenance": [_provenance_entry("/title", ir.title.evidence, obs)],
        },
        "variants": {
            "state": "available",
            "completeness": "complete",
            "asset_set_id": sha,
            "observed_at": obs,
            "provenance": [
                _provenance_entry("/variants", ir.variants[0].evidence, obs),
                _provenance_entry(
                    "/variant_count_total", ir.completeness_proof.evidence, obs
                ),
            ],
        },
        "images": {
            "state": "available" if ir.images else "unknown",
            "asset_set_id": sha,
            "observed_at": obs,
            "provenance": (
                [_provenance_entry("/images", ir.images[0].evidence, obs)]
                if ir.images
                else []
            ),
        },
        "description_blocks": {
            "state": "available" if ir.description_paragraphs else "unknown",
            "asset_set_id": sha,
            "observed_at": obs,
            "provenance": (
                [_provenance_entry("/description_blocks", ir.description_paragraphs[0].evidence, obs)]
                if ir.description_paragraphs
                else []
            ),
        },
        "highlights": {
            "state": "available" if ir.highlights else "unknown",
            "asset_set_id": sha,
            "observed_at": obs,
            "provenance": (
                [_provenance_entry("/highlights", ir.highlights[0].evidence, obs)]
                if ir.highlights
                else []
            ),
            **(
                {}
                if ir.highlights
                else {
                    "field_issues": [
                        _field_issue_entry(
                            "/highlights", "No explicit bullet list exposed on product page.", url
                        )
                    ]
                }
            ),
        },
        "size_guides": {
            "state": "unknown",
            "field_issues": [
                _field_issue_entry(
                    "/size_guides", "No structured product-specific size guide extracted.", url
                )
            ],
        },
        "brand_details": {
            "state": "unknown",
            "field_issues": [
                _field_issue_entry(
                    "/brand_details", "Brand story/logo not explicitly exposed on product page.", url
                )
            ],
        },
        "policies": {
            "state": "unknown",
            "field_issues": [
                _field_issue_entry(
                    "/returns_policy",
                    "Shipping and return policies not extracted from product snapshot.",
                    url,
                )
            ],
        },
    }
    if ir.brand is not None:
        modules["brand"] = {
            "state": "available",
            "asset_set_id": sha,
            "observed_at": obs,
            "provenance": [_provenance_entry("/brand", ir.brand.evidence, obs)],
        }
    if ir.rating is not None:
        modules["rating"] = {
            "state": "available",
            "asset_set_id": sha,
            "observed_at": obs,
            "provenance": [_provenance_entry("/rating", ir.rating.evidence, obs)],
        }
    return {"record": None, "modules": modules}
