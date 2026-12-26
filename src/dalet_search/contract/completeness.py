"""Stage 2 — Independent Variant Completeness Reconciler (Anti-Self-Verification Gate).

Never proves variant completeness solely from the same extracted dictionary or
from a count on the same object being checked. Requires an independent cross-check
confirming the full variant set (including sold-out variants), checks DOM variant
IDs and option pickers (including disabled/sold-out options) for conflicts, and
reconciles the exact option tuples consumed by V6 assembly.
"""

from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import parse_qs, urlparse

from bs4 import BeautifulSoup

from dalet_search.contract.ir import CompletenessProof, EvidencePointer
from dalet_search.models import CandidateSkipError

_OPTION_CONTROL_NAME_RE = re.compile(
    r"(option|variant|size|color|colour|width|length|waist|inseam|style|material|finish|pattern)",
    re.IGNORECASE,
)
_IGNORED_SELECT_NAME_RE = re.compile(
    r"(qty|quantity|country|currency|locale|lang|language|sort|filter|rating|gift|newsletter|"
    r"size[-_]?guide|size[-_]?chart|size[-_]?details|show[-_]?size|fit[-_]?guide|size[-_]?info)",
    re.IGNORECASE,
)
_NON_PRODUCT_CHROME_RE = re.compile(
    r"(recommend|related|upsell|cross-sell|crosssell|recently-viewed|cart-drawer|minicart|"
    r"mini-cart|predictive-search|search-drawer|megamenu|mega-menu)",
    re.IGNORECASE,
)
_PLACEHOLDER_OPTION_VALUES = frozenset(
    {
        "",
        "select",
        "choose",
        "select size",
        "choose size",
        "select color",
        "choose color",
        "select option",
        "choose an option",
        "please select",
        "--",
    }
)


def extract_jsonld_objects(html: str) -> list[dict[str, Any]]:
    """Parse all `<script type="application/ld+json">` blocks and flatten `@graph`."""
    soup = BeautifulSoup(html or "", "html.parser")
    objects: list[dict[str, Any]] = []

    def _walk(node: Any) -> None:
        if isinstance(node, list):
            for item in node:
                _walk(item)
        elif isinstance(node, dict):
            if "@graph" in node and isinstance(node["@graph"], list):
                for item in node["@graph"]:
                    _walk(item)
            objects.append(node)

    for script in soup.find_all("script", attrs={"type": re.compile(r"ld\+json", re.I)}):
        raw = (script.string or script.get_text() or "").strip()
        if not raw:
            continue
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            continue
        _walk(parsed)
    return objects


def _extract_shopify_analytics_variant_ids(html: str) -> list[str] | None:
    """Independently extract variant IDs from ShopifyAnalytics.meta / var meta in HTML."""
    patterns = [
        re.compile(r"var\s+meta\s*=\s*(\{.*?\});", re.DOTALL),
        re.compile(r"ShopifyAnalytics\.meta\s*=\s*(\{.*?\});", re.DOTALL),
    ]
    for pat in patterns:
        for match in pat.finditer(html or ""):
            blob = match.group(1)
            try:
                parsed = json.loads(blob)
            except json.JSONDecodeError:
                continue
            product = parsed.get("product") if isinstance(parsed, dict) else None
            if isinstance(product, dict) and isinstance(product.get("variants"), list):
                ids = [
                    str(v["id"])
                    for v in product["variants"]
                    if isinstance(v, dict) and v.get("id") is not None
                ]
                if ids:
                    return ids
    return None


def _extract_html_select_variant_ids(html: str) -> list[str] | None:
    """Independently extract variant IDs from `<select name="id">` option values."""
    soup = _strip_non_product_chrome(BeautifulSoup(html or "", "html.parser"))
    for select in soup.find_all("select", attrs={"name": "id"}):
        ids: list[str] = []
        for opt in select.find_all("option"):
            val = (opt.get("value") or "").strip()
            if val and val.isdigit():
                ids.append(val)
        if ids:
            return ids
    return None


def _strip_non_product_chrome(soup: BeautifulSoup) -> BeautifulSoup:
    """Remove footer/header/site-nav/recommendation/cart-drawer widgets before reading product controls.

    Preserves `<nav>` elements inside `<form>` or containing product option/variant controls
    so variant pickers wrapped in semantic `<nav>` elements are never discarded.
    """
    for tag in list(soup.find_all(["footer", "header"])):
        tag.decompose()
    for nav in list(soup.find_all("nav")):
        if nav.find_parent("form") is not None:
            continue
        has_product_controls = (
            nav.find("select") is not None
            or nav.find("input", attrs={"type": re.compile(r"^radio$", re.I)}) is not None
            or nav.find(attrs={"data-variant-id": True}) is not None
            or nav.find(attrs={"data-option-name": True}) is not None
            or any(
                _OPTION_CONTROL_NAME_RE.search(str(b.get("name") or ""))
                for b in nav.find_all("button")
            )
        )
        if not has_product_controls:
            nav.decompose()
    for tag in list(soup.find_all(True)):
        if tag.attrs is None:
            continue
        classes = (
            " ".join(tag.get("class") or [])
            if isinstance(tag.get("class"), list)
            else str(tag.get("class") or "")
        )
        tid = str(tag.get("id") or "")
        if _NON_PRODUCT_CHROME_RE.search(classes) or _NON_PRODUCT_CHROME_RE.search(tid):
            tag.decompose()
    return soup


def _extract_jsonld_variant_signals(
    html: str,
) -> tuple[list[str], int | None, int | None]:
    """Extract independent variant IDs, explicit offer/variant count, and AggregateOffer.offerCount."""
    objects = extract_jsonld_objects(html)
    variant_ids: list[str] = []
    explicit_entry_count: int | None = None
    aggregate_offer_count: int | None = None

    def _types(obj: dict[str, Any]) -> set[str]:
        raw = obj.get("@type")
        if isinstance(raw, list):
            return {str(t).lower() for t in raw}
        if isinstance(raw, str):
            return {raw.lower()}
        return set()

    for obj in objects:
        types = _types(obj)
        if "productgroup" in types:
            has_variant = obj.get("hasVariant")
            if isinstance(has_variant, list) and has_variant:
                explicit_entry_count = max(explicit_entry_count or 0, len(has_variant))
                for v in has_variant:
                    if not isinstance(v, dict):
                        continue
                    vid = _extract_variant_id_from_jsonld_entry(v)
                    if vid and vid not in variant_ids:
                        variant_ids.append(vid)
            grp_offers = obj.get("offers")
            if isinstance(grp_offers, dict) and "aggregateoffer" in _types(grp_offers):
                oc = grp_offers.get("offerCount")
                if isinstance(oc, int) and oc > 0:
                    aggregate_offer_count = oc
                elif isinstance(oc, str) and oc.isdigit():
                    aggregate_offer_count = int(oc)
        if "product" in types:
            offers = obj.get("offers")
            if isinstance(offers, list) and offers:
                explicit_entry_count = max(explicit_entry_count or 0, len(offers))
                for offer in offers:
                    if not isinstance(offer, dict):
                        continue
                    vid = _extract_variant_id_from_jsonld_entry(offer)
                    if vid and vid not in variant_ids:
                        variant_ids.append(vid)
            elif isinstance(offers, dict):
                offer_types = _types(offers)
                if "aggregateoffer" in offer_types:
                    oc = offers.get("offerCount")
                    if isinstance(oc, int) and oc > 0:
                        aggregate_offer_count = oc
                    elif isinstance(oc, str) and oc.isdigit():
                        aggregate_offer_count = int(oc)
                    sub_offers = offers.get("offers")
                    if isinstance(sub_offers, list) and sub_offers:
                        explicit_entry_count = max(explicit_entry_count or 0, len(sub_offers))
                        for offer in sub_offers:
                            if isinstance(offer, dict):
                                vid = _extract_variant_id_from_jsonld_entry(offer)
                                if vid and vid not in variant_ids:
                                    variant_ids.append(vid)
                else:
                    vid = _extract_variant_id_from_jsonld_entry(offers)
                    if vid and vid not in variant_ids:
                        variant_ids.append(vid)

    return variant_ids, explicit_entry_count, aggregate_offer_count


def _extract_variant_id_from_jsonld_entry(entry: dict[str, Any]) -> str | None:
    url = entry.get("url")
    if isinstance(url, str):
        qs = parse_qs(urlparse(url).query)
        if "variant" in qs and qs["variant"]:
            return qs["variant"][0].strip()
    offers = entry.get("offers")
    if isinstance(offers, dict) and isinstance(offers.get("url"), str):
        qs = parse_qs(urlparse(offers["url"]).query)
        if "variant" in qs and qs["variant"]:
            return qs["variant"][0].strip()
    if entry.get("productID") is not None:
        val = str(entry["productID"]).strip()
        if val.isdigit():
            return val
    return None


def _shopify_variant_option_tuple(
    v: dict[str, Any],
    option_count: int,
    *,
    strict_internal_check: bool = True,
) -> tuple[str | None, ...]:
    """Extract canonical option tuple for a Shopify variant and verify internal consistency.

    Ensures `v['options']` and `v['option1..3']` agree whenever both are present so
    completeness reconciliation verifies the exact same tuple that assembly outputs.
    """
    by_numbered = tuple(
        (str(v.get(f"option{i + 1}")).strip() if v.get(f"option{i + 1}") is not None else None)
        for i in range(option_count)
    )
    opt_list = v.get("options")
    if isinstance(opt_list, list):
        by_list = tuple(
            (str(opt_list[i]).strip() if i < len(opt_list) and opt_list[i] is not None else None)
            for i in range(option_count)
        )
        if strict_internal_check and any(x is not None for x in by_numbered):
            if by_list != by_numbered:
                raise CandidateSkipError(
                    "unverified_variant_completeness",
                    f"Shopify .js variant {v.get('id')} has conflicting option representations: "
                    f"options={by_list} vs option1..N={by_numbered}.",
                )
        return by_list
    return by_numbered


def reconcile_shopify_completeness(
    *,
    primary_js: dict[str, Any],
    secondary_json: dict[str, Any] | None,
    html: str,
    snapshot_sha256: str,
    html_url: str,
    js_url: str,
    json_url: str | None,
) -> CompletenessProof:
    """Independently cross-check Shopify `/products/<handle>.js` full variants.

    Anti-self-verification rules:
    - Never accepts `.js` alone without an independent secondary source.
    - Verifies internal agreement between `v['options']` and `option1..3`, then
      reconciles those exact tuples against `/products/<handle>.json`.
    - Cross-checks HTML `ShopifyAnalytics.meta`, `<select name="id">`, DOM
      `data-variant-id` markers, DOM option pickers (including disabled/sold-out
      options), and JSON-LD variant/offer counts.
    """
    primary_variants = primary_js.get("variants")
    if not isinstance(primary_variants, list) or not primary_variants:
        raise CandidateSkipError(
            "unverified_variant_completeness",
            "Shopify .js endpoint returned no variants.",
        )

    primary_ids: list[str] = []
    for v in primary_variants:
        if not isinstance(v, dict) or v.get("id") is None:
            raise CandidateSkipError(
                "unverified_variant_completeness",
                "Shopify .js contains a malformed variant missing 'id'.",
            )
        primary_ids.append(str(v["id"]))

    if len(set(primary_ids)) != len(primary_ids):
        raise CandidateSkipError(
            "unverified_variant_completeness",
            "Shopify .js variants contain duplicate variant IDs.",
        )
    primary_id_set = set(primary_ids)

    raw_options = primary_js.get("options") or []
    is_default_title_only = (
        len(raw_options) == 1
        and isinstance(raw_options[0], dict)
        and raw_options[0].get("name") == "Title"
        and raw_options[0].get("values") == ["Default Title"]
    )
    option_count = 0 if is_default_title_only else len(raw_options)

    # Extract reconciled tuples from primary_js (verifying internal options vs option1..N consistency!)
    primary_tuples_by_id: dict[str, tuple[str | None, ...]] = {}
    observed_by_option_name: dict[str, set[str]] = {}
    for v in primary_variants:
        vid = str(v["id"])
        tup = _shopify_variant_option_tuple(v, option_count, strict_internal_check=True)
        primary_tuples_by_id[vid] = tup
        if not is_default_title_only:
            for idx, opt in enumerate(raw_options):
                if isinstance(opt, dict) and idx < len(tup) and tup[idx] is not None:
                    opt_name = str(opt.get("name") or "").strip().lower()
                    if opt_name:
                        observed_by_option_name.setdefault(opt_name, set()).add(tup[idx])

    if not is_default_title_only:
        for idx, opt in enumerate(raw_options):
            if not isinstance(opt, dict):
                continue
            declared_vals = {str(x).strip() for x in (opt.get("values") or []) if str(x).strip()}
            opt_name_norm = str(opt.get("name") or "").strip().lower()
            observed_vals = observed_by_option_name.get(opt_name_norm, set())
            missing_vals = declared_vals - observed_vals
            if missing_vals:
                raise CandidateSkipError(
                    "unverified_variant_completeness",
                    f"Declared option '{opt.get('name')}' values missing from .js variants: "
                    f"{sorted(missing_vals)}",
                )

    verified_sources: list[tuple[str, int, EvidencePointer]] = []

    # Independent Source 1: /products/<handle>.json
    if isinstance(secondary_json, dict) and isinstance(secondary_json.get("product"), dict):
        sec_variants = secondary_json["product"].get("variants")
        if isinstance(sec_variants, list) and sec_variants:
            sec_ids: list[str] = []
            for sv in sec_variants:
                if not isinstance(sv, dict) or sv.get("id") is None:
                    raise CandidateSkipError(
                        "unverified_variant_completeness",
                        "Secondary Shopify .json contains a malformed variant missing 'id'.",
                    )
                sec_ids.append(str(sv["id"]))

            sec_id_set = set(sec_ids)
            if sec_id_set != primary_id_set or len(sec_ids) != len(primary_ids):
                missing_in_primary = sorted(sec_id_set - primary_id_set)
                extra_in_primary = sorted(primary_id_set - sec_id_set)
                raise CandidateSkipError(
                    "unverified_variant_completeness",
                    f"Shopify .js ({len(primary_ids)} variants) disagrees with independent "
                    f".json ({len(sec_ids)} variants); missing_in_primary={missing_in_primary}, "
                    f"extra_in_primary={extra_in_primary}",
                )
            for sv in sec_variants:
                sid = str(sv["id"])
                sec_tuple = _shopify_variant_option_tuple(
                    sv, option_count, strict_internal_check=False
                )
                if primary_tuples_by_id.get(sid) != sec_tuple:
                    raise CandidateSkipError(
                        "unverified_variant_completeness",
                        f"Shopify .js and .json disagree on option tuple for variant {sid}: "
                        f"{primary_tuples_by_id.get(sid)} vs {sec_tuple}",
                    )
            verified_sources.append(
                (
                    "shopify_json_endpoint",
                    len(sec_ids),
                    EvidencePointer(
                        snapshot_sha256=snapshot_sha256,
                        source_url=json_url or html_url,
                        locator="shopify_json:/product/variants",
                        excerpt=f"matched {len(sec_ids)} variant IDs and option tuples between .js and .json",
                        method="structured_retailer_data",
                    ),
                )
            )

    # Independent Source 2: HTML ShopifyAnalytics.meta.product.variants
    analytics_ids = _extract_shopify_analytics_variant_ids(html)
    if analytics_ids is not None:
        analytics_set = set(analytics_ids)
        if analytics_set != primary_id_set:
            missing_in_primary = sorted(analytics_set - primary_id_set)
            extra_in_primary = sorted(primary_id_set - analytics_set)
            raise CandidateSkipError(
                "unverified_variant_completeness",
                f"Shopify .js ({len(primary_ids)} variants) disagrees with HTML "
                f"ShopifyAnalytics.meta ({len(analytics_ids)} variants); "
                f"missing_in_primary={missing_in_primary}, extra_in_primary={extra_in_primary}",
            )
        verified_sources.append(
            (
                "html_shopify_analytics",
                len(analytics_ids),
                EvidencePointer(
                    snapshot_sha256=snapshot_sha256,
                    source_url=html_url,
                    locator="html:ShopifyAnalytics.meta.product.variants",
                    excerpt=f"matched {len(analytics_ids)} variant IDs in ShopifyAnalytics.meta",
                    method="parsed_retailer_page",
                ),
            )
        )

    # Independent Source 3: HTML <select name="id"> variant IDs
    select_ids = _extract_html_select_variant_ids(html)
    if select_ids is not None:
        select_set = set(select_ids)
        if select_set != primary_id_set:
            raise CandidateSkipError(
                "unverified_variant_completeness",
                f"Shopify .js ({len(primary_ids)} variants) disagrees with HTML "
                f"<select name='id'> ({len(select_ids)} variants).",
            )
        verified_sources.append(
            (
                "html_variant_select",
                len(select_ids),
                EvidencePointer(
                    snapshot_sha256=snapshot_sha256,
                    source_url=html_url,
                    locator="html:select[name=id]",
                    excerpt=f"matched {len(select_ids)} variant IDs in <select name='id'>",
                    method="parsed_retailer_page",
                ),
            )
        )

    # Independent Source 4: HTML DOM data-variant-id markers & product option pickers (incl. disabled)
    dom_options, dom_variant_ids = extract_dom_option_controls(html)
    if dom_variant_ids:
        missing_dom_ids = sorted(dom_variant_ids - primary_id_set)
        if missing_dom_ids:
            raise CandidateSkipError(
                "unverified_variant_completeness",
                f"HTML DOM exposes data-variant-id values missing from Shopify .js: "
                f"{missing_dom_ids[:10]}",
            )
    if not is_default_title_only and dom_options:
        for dom_k, dom_vals in dom_options.items():
            matched_opt = _match_dom_option_key(dom_k, observed_by_option_name)
            if matched_opt is None:
                continue
            observed_ci = {v.lower() for v in observed_by_option_name[matched_opt]}
            missing_dom_vals = sorted(v for v in dom_vals if v.lower() not in observed_ci)
            if missing_dom_vals:
                raise CandidateSkipError(
                    "unverified_variant_completeness",
                    f"HTML DOM option control '{dom_k}' exposes values missing from Shopify .js "
                    f"variants: {missing_dom_vals}",
                )

    # Independent Source 5: HTML JSON-LD variant/offer signals
    jsonld_ids, jsonld_count, agg_offer_count = _extract_jsonld_variant_signals(html)
    if agg_offer_count is not None and agg_offer_count != len(primary_ids):
        raise CandidateSkipError(
            "unverified_variant_completeness",
            f"Shopify .js ({len(primary_ids)} variants) disagrees with JSON-LD "
            f"AggregateOffer.offerCount ({agg_offer_count}).",
        )
    if jsonld_ids:
        jsonld_set = set(jsonld_ids)
        missing_in_primary = sorted(jsonld_set - primary_id_set)
        if missing_in_primary:
            raise CandidateSkipError(
                "unverified_variant_completeness",
                f"JSON-LD exposes variant IDs missing from Shopify .js: {missing_in_primary}",
            )
        if jsonld_set == primary_id_set:
            verified_sources.append(
                (
                    "html_jsonld_variants",
                    len(jsonld_ids),
                    EvidencePointer(
                        snapshot_sha256=snapshot_sha256,
                        source_url=html_url,
                        locator="html:script[type=application/ld+json]",
                        excerpt=f"matched {len(jsonld_ids)} variant IDs in JSON-LD",
                        method="structured_retailer_data",
                    ),
                )
            )
    if jsonld_count is not None and jsonld_count > len(primary_ids):
        raise CandidateSkipError(
            "unverified_variant_completeness",
            f"JSON-LD lists {jsonld_count} variants/offers, exceeding Shopify .js "
            f"count ({len(primary_ids)}).",
        )
    if agg_offer_count is not None and agg_offer_count == len(primary_ids) and not verified_sources:
        verified_sources.append(
            (
                "html_jsonld_aggregate_offer_count",
                agg_offer_count,
                EvidencePointer(
                    snapshot_sha256=snapshot_sha256,
                    source_url=html_url,
                    locator="html:script[type=application/ld+json]/offers/offerCount",
                    excerpt=f"matched offerCount={agg_offer_count} with .js variants",
                    method="structured_retailer_data",
                ),
            )
        )

    if not verified_sources:
        raise CandidateSkipError(
            "unverified_variant_completeness",
            "No independent secondary source (.json, ShopifyAnalytics.meta, <select name='id'>, "
            "or JSON-LD full variant set) confirmed Shopify .js variant completeness.",
        )

    chosen_source, chosen_count, chosen_evidence = verified_sources[0]
    return CompletenessProof(
        verified=True,
        primary_source="shopify_js_endpoint",
        independent_source=chosen_source,
        primary_variant_count=len(primary_ids),
        independent_variant_count=chosen_count,
        matched_variant_ids=primary_ids,
        evidence=chosen_evidence,
    )


def extract_dom_option_controls(html: str) -> tuple[dict[str, set[str]], set[str]]:
    """Parse HTML DOM option pickers (incl. disabled options/buttons) and variant-id markers."""
    soup = _strip_non_product_chrome(BeautifulSoup(html or "", "html.parser"))
    option_values: dict[str, set[str]] = {}
    variant_ids: set[str] = set()

    # 1. <select> controls (including disabled <option> elements!)
    for select in soup.find_all("select"):
        raw_name = (
            select.get("data-option-name")
            or select.get("name")
            or select.get("id")
            or select.get("aria-label")
            or ""
        ).strip()
        if not raw_name or _IGNORED_SELECT_NAME_RE.search(raw_name):
            continue
        if raw_name.lower() == "id":
            for opt in select.find_all("option"):
                val = (opt.get("value") or "").strip()
                if val:
                    variant_ids.add(val)
            continue
        if _OPTION_CONTROL_NAME_RE.search(raw_name):
            vals: set[str] = set()
            for opt in select.find_all("option"):
                text = (opt.get("value") or opt.get_text() or "").strip()
                if text.lower() not in _PLACEHOLDER_OPTION_VALUES:
                    vals.add(text)
            if vals:
                option_values.setdefault(raw_name.lower(), set()).update(vals)

    # 2. <input type="radio"> option groups (including disabled radios!)
    for inp in soup.find_all("input", attrs={"type": re.compile(r"^radio$", re.I)}):
        raw_name = (inp.get("data-option-name") or inp.get("name") or "").strip()
        val = (inp.get("value") or "").strip()
        if not raw_name or not val or _IGNORED_SELECT_NAME_RE.search(raw_name):
            continue
        if _OPTION_CONTROL_NAME_RE.search(raw_name):
            option_values.setdefault(raw_name.lower(), set()).add(val)

    # 3. <button name="..."> option buttons (including disabled sold-out swatch/size buttons!)
    for btn in soup.find_all("button"):
        raw_name = (btn.get("data-option-name") or btn.get("name") or "").strip()
        if not raw_name or _IGNORED_SELECT_NAME_RE.search(raw_name):
            continue
        if _OPTION_CONTROL_NAME_RE.search(raw_name):
            val = (
                btn.get("data-option-value")
                or btn.get("value")
                or btn.get_text(" ", strip=True)
                or ""
            ).strip()
            if val and val.lower() not in _PLACEHOLDER_OPTION_VALUES:
                option_values.setdefault(raw_name.lower(), set()).add(val)

    # 4. Declarative data-option-name / data-option-value / data-variant-id elements
    for el in soup.find_all(attrs={"data-option-name": True, "data-option-value": True}):
        opt_name = str(el.get("data-option-name") or "").strip().lower()
        opt_val = str(el.get("data-option-value") or "").strip()
        if opt_name and opt_val:
            option_values.setdefault(opt_name, set()).add(opt_val)

    for el in soup.find_all(attrs={"data-variant-id": True}):
        vid = str(el.get("data-variant-id") or "").strip()
        if vid:
            variant_ids.add(vid)

    return option_values, variant_ids


def reconcile_jsonld_completeness(
    *,
    variants: list[dict[str, Any]],
    is_product_group: bool,
    aggregate_offer_count: int | None,
    is_same_object_aggregate_offer: bool,
    html: str,
    snapshot_sha256: str,
    source_url: str,
) -> CompletenessProof:
    """Independently cross-check Generic JSON-LD `ProductGroup` / `Product` against HTML DOM.

    Anti-self-verification rules:
    - Never certifies completeness solely from an AggregateOffer.offerCount on the same object.
    - Rejects any conflict with AggregateOffer.offerCount (group-level or product-level).
    - Never certifies multi-variant completeness from partial/single-axis DOM pickers or
      inferred axis combinations; requires independently observed DOM variant IDs matching
      all JSON-LD variants AND full coverage of all exposed DOM option controls/buttons.
    """
    if not variants:
        raise CandidateSkipError(
            "unverified_variant_completeness",
            "JSON-LD returned zero variants.",
        )

    dom_options, dom_variant_ids = extract_dom_option_controls(html)
    jsonld_ids = [str(v["variant_id"]) for v in variants]
    jsonld_skus = {str(v["sku"]) for v in variants if v.get("sku")}
    jsonld_id_set = set(jsonld_ids)

    # Always reject conflicting declared offerCount (group-level or product-level)
    if aggregate_offer_count is not None and aggregate_offer_count != len(variants):
        raise CandidateSkipError(
            "unverified_variant_completeness",
            f"JSON-LD lists {len(variants)} variants but AggregateOffer.offerCount is "
            f"{aggregate_offer_count}.",
        )

    # Always check DOM variant IDs if exposed
    if dom_variant_ids:
        if len(dom_variant_ids) != len(variants):
            raise CandidateSkipError(
                "unverified_variant_completeness",
                f"JSON-LD lists {len(variants)} variants, but HTML DOM exposes "
                f"{len(dom_variant_ids)} variant IDs.",
            )
        if dom_variant_ids != jsonld_id_set and dom_variant_ids != jsonld_skus:
            raise CandidateSkipError(
                "unverified_variant_completeness",
                "HTML DOM variant IDs do not match JSON-LD variant IDs/SKUs.",
            )

    # Always check EVERY DOM option control (selects, radios, disabled buttons) against JSON-LD
    jsonld_values_by_norm_name: dict[str, set[str]] = {}
    for v in variants:
        for k, val in (v.get("options") or {}).items():
            jsonld_values_by_norm_name.setdefault(k.strip().lower(), set()).add(val.strip())

    for dom_k, dom_vals in dom_options.items():
        matched_key = _match_dom_option_key(dom_k, jsonld_values_by_norm_name)
        if matched_key is None:
            raise CandidateSkipError(
                "unverified_variant_completeness",
                f"HTML DOM exposes option selector '{dom_k}' unmapped in JSON-LD variants.",
            )
        jsonld_vals_ci = {v.lower() for v in jsonld_values_by_norm_name[matched_key]}
        missing = sorted(v for v in dom_vals if v.lower() not in jsonld_vals_ci)
        if missing:
            raise CandidateSkipError(
                "unverified_variant_completeness",
                f"HTML DOM option '{dom_k}' contains values missing from JSON-LD variants: "
                f"{missing}",
            )

    # Singleton Product (not a ProductGroup and single offer)
    if not is_product_group and len(variants) == 1:
        multi_dom_options = {k: vals for k, vals in dom_options.items() if len(vals) > 1}
        if multi_dom_options or len(dom_variant_ids) > 1:
            raise CandidateSkipError(
                "unverified_variant_completeness",
                f"JSON-LD exposes only a singleton Product, but HTML DOM has variant selectors: "
                f"{sorted(multi_dom_options.keys()) or sorted(dom_variant_ids)}",
            )
        # Only report variant_count_total=1 when DOM independently exposes a matching variant ID;
        # otherwise variant_count_total=None (do NOT copy len(variants) as independent count).
        indep_count = len(dom_variant_ids) if dom_variant_ids else None
        return CompletenessProof(
            verified=True,
            primary_source="jsonld_singleton_product",
            independent_source=(
                "html_dom_variant_ids" if dom_variant_ids else "html_dom_no_unmapped_selectors"
            ),
            primary_variant_count=1,
            independent_variant_count=indep_count,
            matched_variant_ids=jsonld_ids,
            evidence=EvidencePointer(
                snapshot_sha256=snapshot_sha256,
                source_url=source_url,
                locator="html:dom_option_controls",
                excerpt=(
                    f"Verified singleton Product with {indep_count} DOM variant ID"
                    if indep_count is not None
                    else "Verified singleton Product with zero unmapped HTML variant pickers"
                ),
                method="parsed_retailer_page",
            ),
        )

    # Multi-variant ProductGroup or multi-offer Product:
    # Require independently observed DOM variant IDs matching all JSON-LD variants!
    # Never certify from partial single-axis pickers or same-object AggregateOffer.offerCount!
    if dom_variant_ids:
        return CompletenessProof(
            verified=True,
            primary_source="jsonld_product_group" if is_product_group else "jsonld_product_offers",
            independent_source="html_dom_variant_ids",
            primary_variant_count=len(variants),
            independent_variant_count=len(dom_variant_ids),
            matched_variant_ids=jsonld_ids,
            evidence=EvidencePointer(
                snapshot_sha256=snapshot_sha256,
                source_url=source_url,
                locator="html:dom_variant_ids",
                excerpt=f"Reconciled {len(dom_variant_ids)} JSON-LD variants against independent HTML DOM variant IDs",
                method="parsed_retailer_page",
            ),
        )

    if is_same_object_aggregate_offer:
        raise CandidateSkipError(
            "unverified_variant_completeness",
            "Refusing to certify JSON-LD AggregateOffer completeness from offerCount on the "
            "same object without independent HTML DOM variant ID reconciliation.",
        )

    raise CandidateSkipError(
        "unverified_variant_completeness",
        "Multi-variant JSON-LD lacks independently observed HTML DOM variant IDs matching all "
        "variants; refusing to certify completeness from partial option pickers alone.",
    )


def _match_dom_option_key(
    dom_key: str,
    jsonld_keys: dict[str, set[str]],
) -> str | None:
    from dalet_search.contract.ir import EXPLICIT_OPTION_KIND_MAP, normalize_option_label

    if dom_key in jsonld_keys:
        return dom_key
    norm_dom = normalize_option_label(dom_key)
    dom_kind = EXPLICIT_OPTION_KIND_MAP.get(norm_dom)
    for candidate in jsonld_keys:
        norm_cand = normalize_option_label(candidate)
        if norm_cand == norm_dom or norm_cand in norm_dom or norm_dom in norm_cand:
            return candidate
        if dom_kind is not None and EXPLICIT_OPTION_KIND_MAP.get(norm_cand) == dom_kind:
            return candidate
    return None
