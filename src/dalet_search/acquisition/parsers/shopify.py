"""Shopify public storefront snapshot parser (HTML + .js + optional .json reconciliation)."""

from __future__ import annotations

import json
import re
from typing import Any

from dalet_search.acquisition.http import SnapshotBundle
from dalet_search.acquisition.parsers.html import (
    _clean_text,
    _detect_currency_from_html,
    _detect_us_eligibility,
    _extract_description_content,
    _extract_rating_from_jsonld,
    _normalize_https_url,
    _parse_optional_nonneg_int,
    _retailer_identity,
)
from dalet_search.contract.completeness import (
    _shopify_variant_option_tuple,
    extract_jsonld_objects,
    reconcile_shopify_completeness,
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

def _parse_shopify_snapshot(snapshot: SnapshotBundle) -> ProductIR:
    js = snapshot.shopify_js
    assert js is not None
    sha = snapshot.snapshot_sha256
    html_url = snapshot.final_url
    js_url = snapshot.shopify_js_url or html_url
    json_url = snapshot.shopify_json_url

    # 1. Hard US/USD Currency Gate (ZERO currency conversion)
    currency_code, currency_ev = _detect_currency_from_html(snapshot.html_text, html_url, sha)
    if currency_code != "USD" or currency_ev is None:
        raise CandidateSkipError(
            "non_usd_currency",
            f"Shopify page currency is {currency_code!r}; hard US/USD gate requires explicit 'USD'.",
            http_status=snapshot.http_status,
        )

    # 2. Independent US Country / Market Eligibility Gate (NEVER inferred from USD currency!)
    shopify_hints = {
        "handle": js.get("handle"),
        "product_id": js.get("id"),
        "variant_ids": [
            str(v["id"])
            for v in (js.get("variants") or [])
            if isinstance(v, dict) and v.get("id") is not None
        ],
        "title": js.get("title"),
        "skus": [v.get("sku") for v in (js.get("variants") or []) if isinstance(v, dict) and v.get("sku")],
    }
    country_ev = _detect_us_eligibility(
        snapshot.html_text,
        html_url,
        sha,
        product_hints=shopify_hints,
        http_status=snapshot.http_status,
    )

    # 3. Independent Variant Completeness Proof (Anti-Self-Verification Gate)
    proof = reconcile_shopify_completeness(
        primary_js=js,
        secondary_json=snapshot.shopify_json,
        html=snapshot.html_text,
        snapshot_sha256=sha,
        html_url=html_url,
        js_url=js_url,
        json_url=json_url,
    )

    # 4. Title, Brand, Retailer, Product ID
    raw_title = _clean_text(str(js.get("title") or ""))
    if not raw_title:
        raise CandidateSkipError("missing_title", "Shopify .js missing product title.")
    title = GroundedValue(
        value=raw_title,
        evidence=EvidencePointer(sha, js_url, "shopify_js:/title", raw_title[:120]),
    )

    raw_vendor = _clean_text(str(js.get("vendor") or ""))
    brand = (
        GroundedValue(
            value=raw_vendor,
            evidence=EvidencePointer(sha, js_url, "shopify_js:/vendor", raw_vendor[:120]),
        )
        if raw_vendor
        else None
    )

    retailer_id_str, retailer_name_str = _retailer_identity(html_url, snapshot.html_text, raw_vendor)
    retailer_id = GroundedValue(
        value=retailer_id_str,
        evidence=EvidencePointer(sha, html_url, "http:final_url.host", retailer_id_str),
    )
    retailer_name = GroundedValue(
        value=retailer_name_str,
        evidence=EvidencePointer(sha, html_url, "html:og:site_name|vendor", retailer_name_str),
    )

    raw_pid = js.get("id")
    retailer_product_id = (
        GroundedValue(
            value=str(raw_pid),
            evidence=EvidencePointer(sha, js_url, "shopify_js:/id", str(raw_pid)),
        )
        if raw_pid is not None and str(raw_pid).strip()
        else None
    )

    product_url = GroundedValue(
        value=html_url,
        evidence=EvidencePointer(sha, html_url, "http:final_url", html_url),
    )
    country = GroundedValue(value="US", evidence=country_ev)
    currency = GroundedValue(value="USD", evidence=currency_ev)
    price_basis = GroundedValue(
        value="unknown",
        evidence=EvidencePointer(
            sha,
            js_url,
            "shopify_js:/variants/0/price",
            "Shopify storefront price without explicit tax basis",
        ),
    )

    raw_type = _clean_text(str(js.get("type") or ""))
    product_type = (
        GroundedValue(
            value=raw_type,
            evidence=EvidencePointer(sha, js_url, "shopify_js:/type", raw_type[:120]),
        )
        if raw_type
        else None
    )

    # 5. Options (strict whitelist, zero silent 'other' default)
    raw_options = js.get("options") or []
    is_optionless = (
        len(raw_options) == 1
        and isinstance(raw_options[0], dict)
        and raw_options[0].get("name") == "Title"
        and raw_options[0].get("values") == ["Default Title"]
    )
    options_ir: list[OptionIR] = []
    option_names: list[str] = []
    known_options_map: dict[str, list[str]] = {}
    if not is_optionless:
        for idx, opt in enumerate(raw_options):
            if not isinstance(opt, dict):
                continue
            opt_name = str(opt.get("name") or "").strip()
            if not opt_name:
                raise CandidateSkipError(
                    "unmappable_option_kind", f"Shopify option at index {idx} has empty name."
                )
            kind = map_explicit_option_kind(opt_name)
            raw_vals = opt.get("values") or []
            if not raw_vals:
                raise CandidateSkipError(
                    "unverified_variant_completeness",
                    f"Shopify option '{opt_name}' has no values.",
                )
            val_irs: list[OptionValueIR] = []
            allowed_strs: list[str] = []
            for v_idx, raw_v in enumerate(raw_vals):
                val_str = str(raw_v).strip()
                if not val_str:
                    continue
                allowed_strs.append(val_str)
                size_sys, size_sys_raw = infer_explicit_size_system(kind, val_str)
                val_irs.append(
                    OptionValueIR(
                        value=val_str,
                        label=None,
                        size_system=size_sys,
                        size_system_raw=size_sys_raw,
                        evidence=EvidencePointer(
                            sha,
                            js_url,
                            f"shopify_js:/options/{idx}/values/{v_idx}",
                            f"{opt_name}={val_str}",
                        ),
                    )
                )
            options_ir.append(
                OptionIR(
                    name=opt_name,
                    label=None,
                    kind=kind,
                    customer_option=True,
                    values=val_irs,
                    evidence=EvidencePointer(
                        sha,
                        js_url,
                        f"shopify_js:/options/{idx}",
                        f"name={opt_name}, kind={kind}, values={len(val_irs)}",
                    ),
                )
            )
            option_names.append(opt_name)
            known_options_map[opt_name] = allowed_strs

    # 6. Images (keep shared product-level images strictly separate from variant-owned images!)
    images_ir: list[ImageIR] = []
    url_to_img_id: dict[str, str] = {}
    json_image_id_to_img_id: dict[str, str] = {}

    json_images = (
        (snapshot.shopify_json.get("product") or {}).get("images")
        if isinstance(snapshot.shopify_json, dict)
        else None
    )
    if isinstance(json_images, list) and json_images:
        for idx, img in enumerate(json_images):
            if not isinstance(img, dict):
                continue
            norm_url = _normalize_https_url(str(img.get("src") or ""), html_url)
            if not norm_url or norm_url in url_to_img_id:
                continue
            img_id = f"img:{img.get('id', idx)}"
            url_to_img_id[norm_url] = img_id
            url_to_img_id[norm_url.split("?", 1)[0]] = img_id
            if img.get("id") is not None:
                json_image_id_to_img_id[str(img["id"])] = img_id
            alt_val = _clean_text(str(img.get("alt") or "")) or None
            w = img.get("width") if isinstance(img.get("width"), int) and img["width"] > 0 else None
            h = img.get("height") if isinstance(img.get("height"), int) and img["height"] > 0 else None
            images_ir.append(
                ImageIR(
                    id=img_id,
                    url=norm_url,
                    alt=alt_val,
                    width=w,
                    height=h,
                    role="product",
                    evidence=EvidencePointer(
                        sha,
                        json_url or html_url,
                        f"shopify_json:/product/images/{idx}",
                        norm_url[:140],
                    ),
                )
            )

    for idx, raw_img in enumerate(js.get("images") or []):
        raw_src = raw_img.get("src") if isinstance(raw_img, dict) else raw_img
        norm_url = _normalize_https_url(str(raw_src or ""), html_url)
        if not norm_url:
            continue
        base_no_qs = norm_url.split("?", 1)[0]
        if norm_url in url_to_img_id or base_no_qs in url_to_img_id:
            continue
        img_id = f"img:js:{idx}"
        url_to_img_id[norm_url] = img_id
        url_to_img_id[base_no_qs] = img_id
        images_ir.append(
            ImageIR(
                id=img_id,
                url=norm_url,
                alt=None,
                width=None,
                height=None,
                role="product",
                evidence=EvidencePointer(sha, js_url, f"shopify_js:/images/{idx}", norm_url[:140]),
            )
        )

    json_variants_by_id: dict[str, dict[str, Any]] = {}
    if isinstance(snapshot.shopify_json, dict):
        for jv in (snapshot.shopify_json.get("product") or {}).get("variants") or []:
            if isinstance(jv, dict) and jv.get("id") is not None:
                json_variants_by_id[str(jv["id"])] = jv

    # Pre-scan ALL explicit per-variant image ownership across images[].variant_ids,
    # variants[].featured_image (JS), AND variants[].image_id (JSON) before classifying shared media!
    raw_variants = js.get("variants") or []
    all_raw_vids = {
        str(v["id"]) for v in raw_variants if isinstance(v, dict) and v.get("id") is not None
    }
    explicit_variant_imgs: dict[str, list[str]] = {}
    image_to_variant_ids: dict[str, set[str]] = {}

    def _record_variant_image(rvid: str, iid: str) -> None:
        explicit_variant_imgs.setdefault(rvid, [])
        if iid not in explicit_variant_imgs[rvid]:
            explicit_variant_imgs[rvid].append(iid)
        image_to_variant_ids.setdefault(iid, set()).add(rvid)

    # Source A: Shopify .json images[].variant_ids
    if isinstance(json_images, list):
        for img in json_images:
            if not isinstance(img, dict) or img.get("id") is None:
                continue
            mapped_iid = json_image_id_to_img_id.get(str(img["id"]))
            raw_img_vids = [str(x) for x in (img.get("variant_ids") or []) if x is not None]
            if mapped_iid and raw_img_vids:
                for rvid in raw_img_vids:
                    _record_variant_image(rvid, mapped_iid)

    # Source B (JS featured_image) + Source C (JSON variants[].image_id) — always merge BOTH!
    for idx, v in enumerate(raw_variants):
        if not isinstance(v, dict):
            continue
        raw_vid = str(v["id"])
        feat = v.get("featured_image")
        if isinstance(feat, dict):
            feat_id = str(feat.get("id") or "")
            feat_src = _normalize_https_url(str(feat.get("src") or ""), html_url)
            if feat_id and feat_id in json_image_id_to_img_id:
                _record_variant_image(raw_vid, json_image_id_to_img_id[feat_id])
            elif feat_src:
                matched = url_to_img_id.get(feat_src) or url_to_img_id.get(feat_src.split("?", 1)[0])
                if matched:
                    _record_variant_image(raw_vid, matched)
                else:
                    new_id = f"img:var:{raw_vid}"
                    url_to_img_id[feat_src] = new_id
                    url_to_img_id[feat_src.split("?", 1)[0]] = new_id
                    images_ir.append(
                        ImageIR(
                            id=new_id,
                            url=feat_src,
                            alt=_clean_text(str(feat.get("alt") or "")) or None,
                            width=None,
                            height=None,
                            role="product",
                            evidence=EvidencePointer(
                                sha,
                                js_url,
                                f"shopify_js:/variants/{idx}/featured_image",
                                feat_src[:140],
                            ),
                        )
                    )
                    _record_variant_image(raw_vid, new_id)

        jv = json_variants_by_id.get(raw_vid) or {}
        if jv.get("image_id") is not None:
            mapped = json_image_id_to_img_id.get(str(jv["image_id"]))
            if mapped:
                _record_variant_image(raw_vid, mapped)

    # Any image explicitly attached to a proper subset of variants (not all variants) is variant-owned!
    subset_owned_img_ids: set[str] = {
        iid
        for iid, owner_vids in image_to_variant_ids.items()
        if owner_vids and (owner_vids != all_raw_vids or len(all_raw_vids) == 0)
    }

    # Also detect variant-scoped alt text (e.g., "Forest only" or mentioning a single colorway value)
    multi_value_options = {
        opt.name: [v.value for v in opt.values]
        for opt in options_ir
        if len(opt.values) > 1 and opt.kind in {"color", "pattern", "finish", "material"}
    }

    def _is_variant_scoped_alt(alt_text: str | None) -> bool:
        if not alt_text:
            return False
        low = alt_text.lower()
        for vals in multi_value_options.values():
            matched = [
                v for v in vals if len(v) >= 2 and re.search(rf"\b{re.escape(v.lower())}\b", low)
            ]
            if len(matched) == 1:
                return True
        return False

    # Independently shared product-level images = images NOT owned by a variant subset
    # and NOT bearing variant-scoped alt text.
    shared_image_ids = [
        img.id
        for img in images_ir
        if img.id not in subset_owned_img_ids and not _is_variant_scoped_alt(img.alt)
    ]

    # 7. Variants (Hard Explicit Stock Gate; preserve ALL sold-out variants!)
    variants_ir: list[VariantIR] = []
    for idx, v in enumerate(raw_variants):
        if not isinstance(v, dict):
            continue
        raw_vid = str(v["id"])
        variant_gid = f"gid://shopify/ProductVariant/{raw_vid}"

        avail_raw = v.get("available")
        if not isinstance(avail_raw, bool):
            raise CandidateSkipError(
                "missing_explicit_stock",
                f"Shopify variant {raw_vid} lacks explicit boolean 'available' stock signal.",
                http_status=snapshot.http_status,
            )
        availability = "in_stock" if avail_raw else "out_of_stock"

        # Price in minor units (reject bool since isinstance(True, int) is True in Python!)
        price_raw = v.get("price")
        if isinstance(price_raw, bool) or not isinstance(price_raw, int) or price_raw < 0:
            raise CandidateSkipError(
                "missing_price",
                f"Shopify variant {raw_vid} has invalid price: {price_raw!r}",
            )
        compare_raw = v.get("compare_at_price")
        compare_minor = (
            compare_raw
            if not isinstance(compare_raw, bool)
            and isinstance(compare_raw, int)
            and compare_raw > 0
            else None
        )

        # Consume the EXACT reconciled tuple checked by completeness.py!
        v_options: dict[str, str] = {}
        if not is_optionless:
            tup = _shopify_variant_option_tuple(v, len(option_names), strict_internal_check=True)
            for o_idx, o_name in enumerate(option_names):
                v_options[o_name] = tup[o_idx] or ""

        v_image_ids = list(explicit_variant_imgs.get(raw_vid) or [])
        if v_image_ids:
            image_mapping_status = "complete"
        elif shared_image_ids:
            # Only fall back to independently shared product-level images, NEVER other colors!
            v_image_ids = list(shared_image_ids)
            image_mapping_status = "partial"
        else:
            v_image_ids = []
            image_mapping_status = "unknown"

        jv = json_variants_by_id.get(raw_vid) or {}
        sku = _clean_text(str(v.get("sku") or jv.get("sku") or "")) or None
        barcode = _clean_text(str(v.get("barcode") or jv.get("barcode") or "")) or None
        weight_g = (
            float(v["weight"])
            if not isinstance(v.get("weight"), bool)
            and isinstance(v.get("weight"), (int, float))
            and v["weight"] > 0
            else None
        )

        variant_facts: dict[str, GroundedValue[str]] = {}
        if sku:
            sku_src = js_url if v.get("sku") else (json_url or html_url)
            sku_loc = (
                f"shopify_js:/variants/{idx}/sku"
                if v.get("sku")
                else "shopify_json:/product/variants"
            )
            variant_facts["SKU"] = GroundedValue(
                value=sku,
                evidence=EvidencePointer(sha, sku_src, sku_loc, sku),
            )
        if barcode:
            bc_src = js_url if v.get("barcode") else (json_url or html_url)
            bc_loc = (
                f"shopify_js:/variants/{idx}/barcode"
                if v.get("barcode")
                else "shopify_json:/product/variants"
            )
            variant_facts["UPC"] = GroundedValue(
                value=barcode,
                evidence=EvidencePointer(sha, bc_src, bc_loc, barcode),
            )
        if weight_g is not None:
            variant_facts["Variant Weight"] = GroundedValue(
                value=f"{weight_g:g} g",
                evidence=EvidencePointer(
                    sha, js_url, f"shopify_js:/variants/{idx}/weight", f"{weight_g:g} g"
                ),
            )

        variants_ir.append(
            VariantIR(
                variant_id=variant_gid,
                source_variant_id=raw_vid,
                options=v_options,
                price_minor=price_raw,
                compare_at_price_minor=compare_minor,
                availability=availability,
                product_url=None,
                image_ids=v_image_ids,
                image_mapping_status=image_mapping_status,
                purchasable=None,
                catalog_format=None,
                sku=sku,
                upc=barcode,
                weight_grams=weight_g,
                variant_facts=variant_facts,
                evidence=EvidencePointer(
                    sha,
                    js_url,
                    f"shopify_js:/variants/{idx}",
                    f"id={raw_vid}, price={price_raw}, available={avail_raw}",
                ),
            )
        )

    default_variant = next((v for v in variants_ir if v.availability == "in_stock"), variants_ir[0])
    default_variant_id = GroundedValue(
        value=default_variant.variant_id,
        evidence=default_variant.evidence,
    )
    variant_count_total = (
        GroundedValue(value=proof.independent_variant_count, evidence=proof.evidence)
        if proof.independent_variant_count is not None
        else None
    )

    # Accurate provenance when falling back from empty .js description to .json body_html!
    js_desc = str(js.get("description") or "").strip()
    if js_desc:
        desc_html = js_desc
        desc_source_url = js_url
        desc_locator_prefix = "shopify_js:/description"
    elif isinstance(snapshot.shopify_json, dict) and str(
        (snapshot.shopify_json.get("product") or {}).get("body_html") or ""
    ).strip():
        desc_html = str((snapshot.shopify_json.get("product") or {}).get("body_html") or "")
        desc_source_url = json_url or html_url
        desc_locator_prefix = "shopify_json:/product/body_html"
    else:
        desc_html = ""
        desc_source_url = js_url
        desc_locator_prefix = "shopify_js:/description"

    (
        paragraphs,
        highlights,
        fit_notes,
        measurements,
        composition,
        care_instructions,
    ) = _extract_description_content(
        desc_html,
        source_url=desc_source_url,
        sha=sha,
        locator_prefix=desc_locator_prefix,
        known_options=known_options_map,
    )

    rating = _extract_rating_from_jsonld(snapshot.html_text, html_url, sha)

    snapshot_sources: dict[str, Any] = {"shopify_js": js}
    if snapshot.shopify_json is not None:
        snapshot_sources["shopify_json"] = snapshot.shopify_json

    return ProductIR(
        snapshot_sha256=sha,
        observed_at=snapshot.observed_at,
        adapter_name="shopify_storefront",
        title=title,
        brand=brand,
        retailer_id=retailer_id,
        retailer_name=retailer_name,
        retailer_product_id=retailer_product_id,
        product_url=product_url,
        country=country,
        currency=currency,
        price_basis=price_basis,
        category=None,
        product_type=product_type,
        age_group=None,
        audience=None,
        options=options_ir,
        variants=variants_ir,
        default_variant_id=default_variant_id,
        variant_count_total=variant_count_total,
        images=images_ir,
        shared_image_ids=shared_image_ids,
        completeness_proof=proof,
        description_paragraphs=paragraphs,
        highlights=highlights,
        fit_notes=fit_notes,
        measurements=measurements,
        composition=composition,
        care_instructions=care_instructions,
        attributes=[],
        rating=rating,
        snapshot_sources=snapshot_sources,
    )
