"""Generic JSON-LD ProductGroup / Product + HTML DOM snapshot parser."""

from __future__ import annotations

import json
import re
from typing import Any

from bs4 import BeautifulSoup

from dalet_search.acquisition.http import SnapshotBundle
from dalet_search.acquisition.parsers.html import (
    _clean_text,
    _detect_currency_from_html,
    _detect_us_eligibility,
    _extract_description_content,
    _extract_rating_from_jsonld,
    _jsonld_obj_matches_current_product,
    _map_schema_availability,
    _normalize_https_url,
    _parse_price_minor,
    _retailer_identity,
)
from dalet_search.contract.completeness import (
    extract_jsonld_objects,
    reconcile_jsonld_completeness,
)
from dalet_search.contract.ir import (
    EvidencePointer,
    GroundedValue,
    ImageIR,
    OptionIR,
    OptionValueIR,
    ProductIR,
    VariantIR,
    infer_explicit_size_system,
    map_explicit_option_kind,
)
from dalet_search.models import CandidateSkipError

def _parse_jsonld_snapshot(snapshot: SnapshotBundle) -> ProductIR:
    sha = snapshot.snapshot_sha256
    html_url = snapshot.final_url
    objects = extract_jsonld_objects(snapshot.html_text)

    def _types(obj: dict[str, Any]) -> set[str]:
        raw = obj.get("@type")
        if isinstance(raw, list):
            return {str(t).lower() for t in raw}
        if isinstance(raw, str):
            return {raw.lower()}
        return set()

    product_group = next((o for o in objects if "productgroup" in _types(o)), None)
    product_obj = next((o for o in objects if "product" in _types(o)), None)
    root_obj = product_group or product_obj
    if root_obj is None:
        raise CandidateSkipError(
            "unsupported_storefront",
            f"No Shopify storefront API or JSON-LD ProductGroup/Product found at {html_url}.",
            http_status=snapshot.http_status,
        )

    is_product_group = product_group is not None
    raw_title = _clean_text(str(root_obj.get("name") or ""))
    if not raw_title:
        raise CandidateSkipError("missing_title", "JSON-LD product is missing name.")
    title = GroundedValue(
        value=raw_title,
        evidence=EvidencePointer(sha, html_url, "jsonld:/name", raw_title[:120]),
    )

    raw_brand_obj = root_obj.get("brand")
    if isinstance(raw_brand_obj, dict):
        raw_brand = _clean_text(str(raw_brand_obj.get("name") or ""))
    elif isinstance(raw_brand_obj, str):
        raw_brand = _clean_text(raw_brand_obj)
    else:
        raw_brand = ""
    brand = (
        GroundedValue(
            value=raw_brand,
            evidence=EvidencePointer(sha, html_url, "jsonld:/brand", raw_brand[:120]),
        )
        if raw_brand
        else None
    )

    retailer_id_str, retailer_name_str = _retailer_identity(html_url, snapshot.html_text, raw_brand)
    retailer_id = GroundedValue(
        value=retailer_id_str,
        evidence=EvidencePointer(sha, html_url, "http:final_url.host", retailer_id_str),
    )
    retailer_name = GroundedValue(
        value=retailer_name_str,
        evidence=EvidencePointer(sha, html_url, "html:og:site_name|brand", retailer_name_str),
    )

    raw_pid = root_obj.get("productGroupID") or root_obj.get("sku") or root_obj.get("mpn")
    pid_loc = (
        "jsonld:/productGroupID"
        if root_obj.get("productGroupID")
        else ("jsonld:/sku" if root_obj.get("sku") else "jsonld:/mpn")
    )
    retailer_product_id = (
        GroundedValue(
            value=str(raw_pid).strip(),
            evidence=EvidencePointer(sha, html_url, pid_loc, str(raw_pid)),
        )
        if raw_pid is not None and str(raw_pid).strip()
        else None
    )

    # Extract raw variant entries AND group-level AggregateOffer.offerCount
    raw_variant_entries: list[dict[str, Any]] = []
    aggregate_offer_count: int | None = None
    is_same_object_aggregate_offer = False
    variant_loc_prefix = "jsonld:/hasVariant"

    if is_product_group:
        has_variant = root_obj.get("hasVariant")
        if not isinstance(has_variant, list) or not has_variant:
            raise CandidateSkipError(
                "unverified_variant_completeness",
                "JSON-LD ProductGroup has empty hasVariant list.",
            )
        raw_variant_entries = [v for v in has_variant if isinstance(v, dict)]
        # Also inspect group-level offers.offerCount (e.g. AggregateOffer on ProductGroup)!
        grp_offers = root_obj.get("offers")
        if isinstance(grp_offers, dict) and "aggregateoffer" in _types(grp_offers):
            oc = grp_offers.get("offerCount")
            if isinstance(oc, int):
                aggregate_offer_count = oc
            elif isinstance(oc, str) and oc.isdigit():
                aggregate_offer_count = int(oc)
    else:
        offers = root_obj.get("offers")
        if isinstance(offers, list):
            variant_loc_prefix = "jsonld:/offers"
            raw_variant_entries = [
                {**root_obj, "offers": o, "_offer_index": i}
                for i, o in enumerate(offers)
                if isinstance(o, dict)
            ]
        elif isinstance(offers, dict):
            if "aggregateoffer" in _types(offers):
                is_same_object_aggregate_offer = True
                variant_loc_prefix = "jsonld:/offers/offers"
                oc = offers.get("offerCount")
                if isinstance(oc, int):
                    aggregate_offer_count = oc
                elif isinstance(oc, str) and oc.isdigit():
                    aggregate_offer_count = int(oc)
                sub = offers.get("offers")
                if isinstance(sub, list):
                    raw_variant_entries = [
                        {**root_obj, "offers": o, "_offer_index": i}
                        for i, o in enumerate(sub)
                        if isinstance(o, dict)
                    ]
            else:
                variant_loc_prefix = "jsonld:/offers"
                raw_variant_entries = [{**root_obj, "offers": offers, "_offer_index": 0}]

    if not raw_variant_entries:
        raise CandidateSkipError(
            "unverified_variant_completeness",
            "JSON-LD product contains no concrete Offer/Variant entries.",
        )

    # Collect all offer & product dicts for independent US eligibleRegion/ineligibleRegion verification
    all_offers: list[dict[str, Any]] = [root_obj]
    for entry in raw_variant_entries:
        all_offers.append(entry)
        off = entry.get("offers")
        if isinstance(off, list):
            all_offers.extend(o for o in off if isinstance(o, dict))
        elif isinstance(off, dict):
            all_offers.append(off)
    if isinstance(root_obj.get("offers"), dict):
        all_offers.append(root_obj["offers"])
    elif isinstance(root_obj.get("offers"), list):
        all_offers.extend(o for o in root_obj["offers"] if isinstance(o, dict))

    # Independent US Country / Market Eligibility Gate (BEFORE currency / assembly!)
    country_ev = _detect_us_eligibility(
        snapshot.html_text,
        html_url,
        sha,
        offers_list=all_offers,
        http_status=snapshot.http_status,
    )

    # Determine declared option axes
    axis_fields = ["color", "size", "material", "pattern"]
    varies_by_raw = root_obj.get("variesBy")
    varies_by: list[str] = []
    if isinstance(varies_by_raw, str):
        varies_by = [varies_by_raw]
    elif isinstance(varies_by_raw, list):
        varies_by = [str(x) for x in varies_by_raw]

    option_axis_keys: list[tuple[str, str]] = []
    for vb in varies_by:
        key_token = vb.rsplit("/", 1)[-1].strip()
        if key_token:
            option_axis_keys.append((key_token, key_token.title()))

    if not option_axis_keys:
        for af in axis_fields:
            if any(
                isinstance(e.get(af), str) and str(e.get(af)).strip()
                for e in raw_variant_entries
            ):
                option_axis_keys.append((af, af.title()))

    option_kinds: dict[str, str] = {}
    for _, disp_name in option_axis_keys:
        option_kinds[disp_name] = map_explicit_option_kind(disp_name)

    # Images collection: strictly separate root shared images from variant-specific images!
    images_ir: list[ImageIR] = []
    url_to_img_id: dict[str, str] = {}

    def _register_image(raw_img: Any, locator: str) -> str | None:
        src = None
        if isinstance(raw_img, str):
            src = raw_img
        elif isinstance(raw_img, dict):
            src = raw_img.get("url") or raw_img.get("contentUrl")
        norm = _normalize_https_url(str(src or ""), html_url)
        if not norm:
            return None
        if norm in url_to_img_id:
            return url_to_img_id[norm]
        img_id = f"img:ld:{len(images_ir)}"
        url_to_img_id[norm] = img_id
        images_ir.append(
            ImageIR(
                id=img_id,
                url=norm,
                alt=None,
                width=None,
                height=None,
                role="product",
                evidence=EvidencePointer(sha, html_url, locator, norm[:140]),
            )
        )
        return img_id

    root_shared_image_ids: list[str] = []
    root_images = root_obj.get("image")
    if isinstance(root_images, list):
        for i, ri in enumerate(root_images):
            iid = _register_image(ri, f"jsonld:/image/{i}")
            if iid and iid not in root_shared_image_ids:
                root_shared_image_ids.append(iid)
    elif root_images is not None:
        iid = _register_image(root_images, "jsonld:/image")
        if iid:
            root_shared_image_ids.append(iid)

    # Parse variants & enforce Hard US/USD Gate + Hard Explicit Stock Gate
    variants_ir: list[VariantIR] = []
    raw_variants_for_reconcile: list[dict[str, Any]] = []
    option_values_ordered: dict[str, list[str]] = {disp: [] for _, disp in option_axis_keys}
    currency_ev: EvidencePointer | None = None
    first_price_loc = "jsonld:/offers/price"

    for idx, entry in enumerate(raw_variant_entries):
        raw_entry_offers = entry.get("offers")
        offer_is_list = isinstance(raw_entry_offers, list)
        offer = raw_entry_offers[0] if offer_is_list and raw_entry_offers else raw_entry_offers
        if not isinstance(offer, dict):
            raise CandidateSkipError(
                "missing_explicit_stock",
                f"JSON-LD variant {idx} is missing Offer object.",
            )

        if is_product_group:
            entry_loc = f"jsonld:/hasVariant/{idx}"
            offer_loc = f"{entry_loc}/offers/0" if offer_is_list else f"{entry_loc}/offers"
        elif isinstance(root_obj.get("offers"), list):
            offer_loc = f"jsonld:/offers/{idx}"
            entry_loc = offer_loc
        elif is_same_object_aggregate_offer:
            offer_loc = f"jsonld:/offers/offers/{idx}"
            entry_loc = offer_loc
        else:
            offer_loc = "jsonld:/offers"
            entry_loc = offer_loc

        if idx == 0:
            first_price_loc = f"{offer_loc}/price"

        # Hard US/USD Gate
        raw_curr = str(offer.get("priceCurrency") or "").strip().upper()
        if raw_curr != "USD":
            raise CandidateSkipError(
                "non_usd_currency",
                f"JSON-LD variant {idx} has priceCurrency={raw_curr!r}; hard US/USD gate requires 'USD'.",
                http_status=snapshot.http_status,
            )
        if currency_ev is None:
            currency_ev = EvidencePointer(
                sha,
                html_url,
                f"{offer_loc}/priceCurrency",
                f"priceCurrency={raw_curr}",
            )

        # Hard Explicit Stock Gate (OnlineOnly rejected!)
        avail = _map_schema_availability(offer.get("availability"))
        if avail is None:
            raise CandidateSkipError(
                "missing_explicit_stock",
                f"JSON-LD variant {idx} lacks explicit schema.org stock availability "
                f"(got {offer.get('availability')!r}).",
                http_status=snapshot.http_status,
            )

        price_minor = _parse_price_minor(offer.get("price"))
        if price_minor is None:
            raise CandidateSkipError(
                "missing_price",
                f"JSON-LD variant {idx} is missing valid finite numeric price: {offer.get('price')!r}",
            )

        sku = _clean_text(str(entry.get("sku") or offer.get("sku") or "")) or None
        gtin = _clean_text(
            str(entry.get("gtin12") or entry.get("gtin13") or entry.get("gtin") or "")
        ) or None
        source_vid = (
            _clean_text(str(entry.get("productID") or sku or offer.get("url") or "")) or None
        )
        vid = source_vid or f"jsonld-var-{idx}"

        v_options: dict[str, str] = {}
        for json_key, disp_name in option_axis_keys:
            raw_val = entry.get(json_key)
            if isinstance(raw_val, dict):
                raw_val = raw_val.get("name") or raw_val.get("value")
            val_str = _clean_text(str(raw_val or ""))
            if not val_str:
                raise CandidateSkipError(
                    "unverified_variant_completeness",
                    f"JSON-LD variant {idx} missing value for option '{disp_name}'.",
                )
            v_options[disp_name] = val_str
            if val_str not in option_values_ordered[disp_name]:
                option_values_ordered[disp_name].append(val_str)

        # Only register images explicitly declared on THIS variant entry (never copy another color!)
        v_img_ids: list[str] = []
        if is_product_group:
            entry_imgs = entry.get("image")
            if isinstance(entry_imgs, list):
                for j, ei in enumerate(entry_imgs):
                    iid = _register_image(ei, f"{entry_loc}/image/{j}")
                    if iid and iid not in v_img_ids:
                        v_img_ids.append(iid)
            elif entry_imgs is not None:
                iid = _register_image(entry_imgs, f"{entry_loc}/image")
                if iid:
                    v_img_ids.append(iid)

        if v_img_ids:
            image_mapping_status = "complete"
        elif root_shared_image_ids:
            # Fall back ONLY to independently shared root-level images, NEVER another variant's image!
            v_img_ids = list(root_shared_image_ids)
            image_mapping_status = "partial"
        else:
            v_img_ids = []
            image_mapping_status = "unknown"

        variant_facts: dict[str, GroundedValue[str]] = {}
        if sku:
            if is_product_group and entry.get("sku"):
                sku_loc = f"{entry_loc}/sku"
            elif offer.get("sku"):
                sku_loc = f"{offer_loc}/sku"
            else:
                sku_loc = "jsonld:/sku"
            variant_facts["SKU"] = GroundedValue(
                value=sku,
                evidence=EvidencePointer(sha, html_url, sku_loc, sku),
            )
        if gtin:
            gtin_key = (
                "gtin12" if entry.get("gtin12") else ("gtin13" if entry.get("gtin13") else "gtin")
            )
            if is_product_group and entry.get(gtin_key):
                gtin_loc = f"{entry_loc}/{gtin_key}"
            elif offer.get(gtin_key):
                gtin_loc = f"{offer_loc}/{gtin_key}"
            else:
                gtin_loc = f"jsonld:/{gtin_key}"
            variant_facts["UPC"] = GroundedValue(
                value=gtin,
                evidence=EvidencePointer(sha, html_url, gtin_loc, gtin),
            )

        raw_variants_for_reconcile.append(
            {"variant_id": vid, "sku": sku, "options": v_options}
        )
        variants_ir.append(
            VariantIR(
                variant_id=vid,
                source_variant_id=source_vid,
                options=v_options,
                price_minor=price_minor,
                compare_at_price_minor=None,
                availability=avail,
                product_url=None,
                image_ids=v_img_ids,
                image_mapping_status=image_mapping_status,
                purchasable=None,
                catalog_format=None,
                sku=sku,
                upc=gtin,
                variant_facts=variant_facts,
                evidence=EvidencePointer(
                    sha,
                    html_url,
                    entry_loc,
                    f"id={vid}, price_minor={price_minor}, availability={avail}",
                ),
            )
        )

    # Independent Variant Completeness Reconciliation against HTML DOM
    proof = reconcile_jsonld_completeness(
        variants=raw_variants_for_reconcile,
        is_product_group=is_product_group,
        aggregate_offer_count=aggregate_offer_count,
        is_same_object_aggregate_offer=is_same_object_aggregate_offer,
        html=snapshot.html_text,
        snapshot_sha256=sha,
        source_url=html_url,
    )

    options_ir: list[OptionIR] = []
    for o_idx, (_, disp_name) in enumerate(option_axis_keys):
        kind = option_kinds[disp_name]
        val_irs: list[OptionValueIR] = []
        for v_idx, val_str in enumerate(option_values_ordered[disp_name]):
            size_sys, size_sys_raw = infer_explicit_size_system(kind, val_str)
            val_irs.append(
                OptionValueIR(
                    value=val_str,
                    label=None,
                    size_system=size_sys,
                    size_system_raw=size_sys_raw,
                    evidence=EvidencePointer(
                        sha,
                        html_url,
                        f"jsonld:/options/{o_idx}/values/{v_idx}",
                        f"{disp_name}={val_str}",
                    ),
                )
            )
        options_ir.append(
            OptionIR(
                name=disp_name,
                label=None,
                kind=kind,
                customer_option=True,
                values=val_irs,
                evidence=EvidencePointer(
                    sha,
                    html_url,
                    f"jsonld:/options/{o_idx}",
                    f"name={disp_name}, kind={kind}, values={len(val_irs)}",
                ),
            )
        )

    assert currency_ev is not None
    default_variant = next((v for v in variants_ir if v.availability == "in_stock"), variants_ir[0])

    desc_raw = str(root_obj.get("description") or "")
    (
        paragraphs,
        highlights,
        fit_notes,
        measurements,
        composition,
        care_instructions,
    ) = _extract_description_content(
        desc_raw,
        source_url=html_url,
        sha=sha,
        locator_prefix="jsonld:/description",
        known_options=option_values_ordered,
    )
    rating = _extract_rating_from_jsonld(snapshot.html_text, html_url, sha)

    variant_count_total = (
        GroundedValue(value=proof.independent_variant_count, evidence=proof.evidence)
        if proof.independent_variant_count is not None
        else None
    )

    return ProductIR(
        snapshot_sha256=sha,
        observed_at=snapshot.observed_at,
        adapter_name="jsonld_product_group" if is_product_group else "jsonld_product",
        title=title,
        brand=brand,
        retailer_id=retailer_id,
        retailer_name=retailer_name,
        retailer_product_id=retailer_product_id,
        product_url=GroundedValue(
            value=html_url, evidence=EvidencePointer(sha, html_url, "http:final_url", html_url)
        ),
        country=GroundedValue(value="US", evidence=country_ev),
        currency=GroundedValue(value="USD", evidence=currency_ev),
        price_basis=GroundedValue(
            value="unknown",
            evidence=EvidencePointer(
                sha, html_url, first_price_loc, "Offer price without explicit tax basis"
            ),
        ),
        category=None,
        product_type=None,
        age_group=None,
        audience=None,
        options=options_ir,
        variants=variants_ir,
        default_variant_id=GroundedValue(
            value=default_variant.variant_id, evidence=default_variant.evidence
        ),
        variant_count_total=variant_count_total,
        images=images_ir,
        shared_image_ids=root_shared_image_ids,
        completeness_proof=proof,
        description_paragraphs=paragraphs,
        highlights=highlights,
        fit_notes=fit_notes,
        measurements=measurements,
        composition=composition,
        care_instructions=care_instructions,
        attributes=[],
        rating=rating,
        snapshot_sources={"jsonld": root_obj},
    )
