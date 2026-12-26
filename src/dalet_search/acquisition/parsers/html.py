"""Shared HTML, DOM, US eligibility, currency, measurement, and rating parsers."""

from __future__ import annotations

import html as html_lib
import json
import math
import re
from typing import Any
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

from dalet_search.acquisition.http import SnapshotBundle
from dalet_search.contract.completeness import extract_jsonld_objects
from dalet_search.contract.ir import (
    EvidencePointer,
    GroundedValue,
    MeasurementIR,
    RatingIR,
    parse_measurement_mentions,
)
from dalet_search.models import CandidateSkipError

_SHOPIFY_CURRENCY_RE = re.compile(
    r'Shopify\.currency\s*=\s*\{[^}]*"active"\s*:\s*"([A-Z]{3})"', re.IGNORECASE
)
_SHOPIFY_ANALYTICS_CURRENCY_RE = re.compile(
    r'ShopifyAnalytics\.meta\.currency\s*=\s*["\']([A-Z]{3})["\']', re.IGNORECASE
)
_SHOPIFY_COUNTRY_RE = re.compile(
    r'Shopify\.country\s*=\s*["\']([A-Z]{2})["\']', re.IGNORECASE
)
_SELECTED_COUNTRY_OBJ_KEY_RE = re.compile(
    r'"(?:selectedCountry|currentCountry|activeCountry|marketCountry)"\s*:\s*\{',
    re.IGNORECASE,
)
_SELECTED_COUNTRY_SCALAR_RE = re.compile(
    r'"(?:selectedCountryCode|currentCountryCode|activeCountryCode)"\s*:\s*"([A-Z]{2})"',
    re.IGNORECASE,
)
_ISO_COUNTRY_2_RE = re.compile(r"^[A-Za-z]{2}$")
_NON_US_CCTLDS = (".ca", ".co.uk", ".uk", ".eu", ".de", ".fr", ".au", ".co.nz", ".jp")
_MARKDOWN_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")

# Detect explicit size/variant scope cues in a sentence/clause containing a measurement
_MEASUREMENT_SCOPE_PATTERNS = (
    re.compile(
        r"\b(?:for\s+|in\s+|on\s+|based\s+on\s+)?size(?:\s*[:\-–=]\s*|\s+)(?P<val>[a-z0-9./\-]+)(?:\s+only)?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?P<val>xxs|xs|small|medium|large|xl|xxl|2xl|3xl|one\s+size)\s*(?:only\s*)?(?::|measures|is\b|has\b)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bmodel\s+(?:is|wears|wearing)\b",
        re.IGNORECASE,
    ),
)
_SIZE_TOKEN_ALIASES = {
    "xxs": {"xxs", "xx-small", "2xs"},
    "xs": {"xs", "x-small", "extra small"},
    "s": {"s", "small", "sm"},
    "small": {"s", "small", "sm"},
    "m": {"m", "medium", "med"},
    "medium": {"m", "medium", "med"},
    "l": {"l", "large", "lg"},
    "large": {"l", "large", "lg"},
    "xl": {"xl", "x-large", "extra large"},
    "xxl": {"xxl", "2xl", "xx-large"},
    "2xl": {"xxl", "2xl", "xx-large"},
    "3xl": {"3xl", "xxxl"},
}

_UNIT_NORMALIZATION = {
    "mm": "mm",
    "cm": "cm",
    "m": "m",
    "in": "in",
    "inch": "in",
    "inches": "in",
    "ft": "ft",
    "g": "g",
    "gram": "g",
    "grams": "g",
    "kg": "kg",
    "oz": "oz",
    "lb": "lb",
    "lbs": "lb",
    "ml": "ml",
    "l": "l",
}
_CARE_KEYWORDS_RE = re.compile(
    r"\b(machine wash|hand wash|dry clean|spot clean|tumble dry|hang dry|line dry|"
    r"lay flat to dry|do not bleach|wipe clean|wash cold)\b",
    re.IGNORECASE,
)
_COMPOSITION_RE = re.compile(
    r"\b\d{1,3}%\s+[a-z][a-z\s\-]{1,28}(?:,\s*\d{1,3}%\s+[a-z][a-z\s\-]{1,28})*",
    re.IGNORECASE,
)
_FIT_NOTE_RE = re.compile(
    r"\b(true to size|runs small|runs large|relaxed fit|slim fit|regular fit|oversized fit|"
    r"tailored fit|athletic fit|classic fit|standard fit|size up|size down|fitted)\b",
    re.IGNORECASE,
)
# Explicit inventory availability states ONLY.
# NOTE: schema.org/OnlineOnly is a sales channel, NOT an explicit stock state -> intentionally excluded!
_AVAILABILITY_SCHEMA_MAP = {
    "instock": "in_stock",
    "limitedavailability": "in_stock",
    "outofstock": "out_of_stock",
    "soldout": "out_of_stock",
    "discontinued": "out_of_stock",
    "preorder": "preorder",
    "presale": "preorder",
    "backorder": "backorder",
}


def _normalize_https_url(raw_url: str, base_url: str) -> str | None:
    if not raw_url or not isinstance(raw_url, str):
        return None
    cleaned = raw_url.strip()
    if cleaned.startswith("//"):
        cleaned = "https:" + cleaned
    elif cleaned.startswith("/"):
        cleaned = urljoin(base_url, cleaned)
    elif cleaned.startswith("http://"):
        cleaned = "https://" + cleaned[len("http://") :]
    if not cleaned.startswith("https://"):
        return None
    return cleaned


def _retailer_identity(url: str, html_text: str, fallback_vendor: str | None) -> tuple[str, str]:
    parsed = urlparse(url)
    host = parsed.netloc.lower().split(":", 1)[0]
    retailer_id = host[4:] if host.startswith("www.") else host
    soup = BeautifulSoup(html_text or "", "html.parser")
    og_site = soup.find("meta", attrs={"property": "og:site_name"})
    if og_site and (og_site.get("content") or "").strip():
        return retailer_id, str(og_site["content"]).strip()
    if fallback_vendor and fallback_vendor.strip():
        return retailer_id, fallback_vendor.strip()
    return retailer_id, retailer_id.split(".")[0].replace("-", " ").title()


def _extract_region_codes(raw_region: Any) -> set[str]:
    """Normalize schema.org eligibleRegion (str, dict, or list) into uppercase region tokens."""
    codes: set[str] = set()

    def _walk(node: Any) -> None:
        if isinstance(node, str) and node.strip():
            tok = node.strip().upper()
            if tok in {"USA", "UNITED STATES", "UNITED STATES OF AMERICA"}:
                codes.add("US")
            else:
                codes.add(tok)
        elif isinstance(node, dict):
            for key in ("addressCountry", "name", "identifier"):
                if key in node:
                    _walk(node[key])
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(raw_region)
    return codes


def _jsonld_obj_matches_current_product(
    obj: dict[str, Any],
    final_url: str,
    hints: dict[str, Any] | None,
) -> bool:
    """Return True only when a JSON-LD Product/ProductGroup is bound to the current product."""
    raw_type = obj.get("@type")
    if isinstance(raw_type, list):
        types = {str(t).lower() for t in raw_type}
    elif isinstance(raw_type, str):
        types = {raw_type.lower()}
    else:
        types = set()
    if not (types & {"product", "productgroup"}):
        return False

    cur = urlparse(final_url)
    cur_host = cur.netloc.lower().split(":", 1)[0].removeprefix("www.")
    cur_path = (cur.path or "/").rstrip("/").lower()
    hint_handle = str((hints or {}).get("handle") or "").strip().lower()
    hint_ids: set[str] = set()
    if (hints or {}).get("product_id") is not None and str((hints or {})["product_id"]).strip():
        hint_ids.add(str((hints or {})["product_id"]).strip())
    for vid in (hints or {}).get("variant_ids") or []:
        if vid is not None and str(vid).strip():
            hint_ids.add(str(vid).strip())
    hint_skus = {str(s).strip().lower() for s in ((hints or {}).get("skus") or []) if s}
    hint_title = _clean_text(str((hints or {}).get("title") or "")).lower()

    # Collect candidate URLs, IDs, and SKUs on this JSON-LD product/offers/variants
    offer_nodes = (
        obj.get("offers")
        if isinstance(obj.get("offers"), list)
        else ([obj.get("offers")] if isinstance(obj.get("offers"), dict) else [])
    )
    variant_nodes = obj.get("hasVariant") if isinstance(obj.get("hasVariant"), list) else []
    inspect_nodes = [obj, *offer_nodes, *variant_nodes]

    urls: list[str] = []
    for node in inspect_nodes:
        if isinstance(node, dict) and isinstance(node.get("url"), str) and node["url"].strip():
            urls.append(node["url"].strip())

    url_matched = False
    if urls:
        for u in urls:
            # Strip query parameters (e.g. ?variant=401001) by comparing normalized host + path only
            pu = urlparse(urljoin(final_url, u))
            u_host = pu.netloc.lower().split(":", 1)[0].removeprefix("www.")
            u_path = (pu.path or "/").rstrip("/").lower()
            if u_host == cur_host and (
                u_path == cur_path or (hint_handle and u_path.endswith(f"/products/{hint_handle}"))
            ):
                url_matched = True
                break
        if not url_matched:
            # Explicit URL points to a different product (e.g. recommended/related item) -> ignore!
            return False

    obj_ids: set[str] = set()
    obj_skus: set[str] = set()
    for node in inspect_nodes:
        if not isinstance(node, dict):
            continue
        for k in ("productID", "productGroupID"):
            if node.get(k) is not None and str(node.get(k)).strip():
                obj_ids.add(str(node.get(k)).strip())
        if node.get("sku") is not None and str(node.get("sku")).strip():
            obj_skus.add(str(node.get("sku")).strip().lower())

    if hint_ids and obj_ids and not (obj_ids & hint_ids):
        return False
    if hint_skus and obj_skus and not (obj_skus & hint_skus):
        return False

    if url_matched or (hint_ids and (obj_ids & hint_ids)) or (hint_skus and (obj_skus & hint_skus)):
        return True

    # If no URL/ID/SKU on JSON-LD object, require exact title match with current product
    obj_name = _clean_text(str(obj.get("name") or "")).lower()
    if hint_title and obj_name:
        return obj_name == hint_title
    return not hints


def _extract_selected_country_code(html_text: str) -> tuple[str | None, str | None]:
    """Decode explicit single-valued selected-country JSON objects/scalars independent of key order.

    Inspects ONLY direct top-level string fields (`countryCode`, `isoCode`, `code`) of
    selected-country objects (never nested sub-objects like `currency.isoCode` and never
    `availableCountries` lists).
    """
    text = html_text or ""
    decoder = json.JSONDecoder()
    us_match: tuple[str, str] | None = None

    for m in _SELECTED_COUNTRY_OBJ_KEY_RE.finditer(text):
        brace_idx = m.end() - 1
        try:
            obj, end_idx = decoder.raw_decode(text, brace_idx)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        for key in ("countryCode", "isoCode", "code"):
            raw_val = obj.get(key)
            if isinstance(raw_val, str) and _ISO_COUNTRY_2_RE.fullmatch(raw_val.strip()):
                code = raw_val.strip().upper()
                excerpt = text[m.start() : min(end_idx, m.start() + 140)]
                if code != "US":
                    return code, excerpt
                if us_match is None:
                    us_match = (code, excerpt)
                break

    for m in _SELECTED_COUNTRY_SCALAR_RE.finditer(text):
        code = m.group(1).upper()
        if code != "US":
            return code, m.group(0)
        if us_match is None:
            us_match = (code, m.group(0))

    return us_match if us_match is not None else (None, None)


def _detect_us_eligibility(
    html_text: str,
    final_url: str,
    sha: str,
    *,
    offers_list: list[dict[str, Any]] | None = None,
    product_hints: dict[str, Any] | None = None,
    http_status: int = 200,
) -> EvidencePointer:
    """Verify US market/country eligibility independently of currency.

    NEVER infers `US` from `USD` currency!
    Binds JSON-LD region checks strictly to the current product (ignoring unrelated
    recommended-product JSON-LD) and enforces explicit non-US storefront markers
    (`Shopify.country`, `countryCode`, ccTLD, `og:locale`, `html[lang]`) before
    accepting `US`.
    """
    # 1. Collect JSON-LD region nodes bound strictly to THIS product
    region_nodes: list[dict[str, Any]] = list(offers_list or [])
    if not region_nodes:
        for obj in extract_jsonld_objects(html_text):
            if not _jsonld_obj_matches_current_product(obj, final_url, product_hints):
                continue
            region_nodes.append(obj)
            off = obj.get("offers")
            if isinstance(off, dict):
                region_nodes.append(off)
            elif isinstance(off, list):
                region_nodes.extend(o for o in off if isinstance(o, dict))
            for hv in obj.get("hasVariant") or []:
                if isinstance(hv, dict):
                    region_nodes.append(hv)
                    hv_off = hv.get("offers")
                    if isinstance(hv_off, dict):
                        region_nodes.append(hv_off)
                    elif isinstance(hv_off, list):
                        region_nodes.extend(o for o in hv_off if isinstance(o, dict))

    explicit_offer_us = False
    explicit_shipping_us = False
    for idx, offer in enumerate(region_nodes):
        if not isinstance(offer, dict):
            continue
        if "ineligibleRegion" in offer and offer["ineligibleRegion"] is not None:
            inelig = _extract_region_codes(offer["ineligibleRegion"])
            if "US" in inelig:
                raise CandidateSkipError(
                    "non_us_eligibility",
                    f"Offer/Product {idx} ineligibleRegion={sorted(inelig)} explicitly excludes US.",
                    http_status=http_status,
                )
        if "eligibleRegion" in offer and offer["eligibleRegion"] is not None:
            regions = _extract_region_codes(offer["eligibleRegion"])
            if not regions:
                continue
            if "US" not in regions:
                raise CandidateSkipError(
                    "non_us_eligibility",
                    f"Offer/Product {idx} eligibleRegion={sorted(regions)} excludes US.",
                    http_status=http_status,
                )
            explicit_offer_us = True
        ship_details = offer.get("shippingDetails")
        if ship_details is not None:
            ship_list = ship_details if isinstance(ship_details, list) else [ship_details]
            pos_ship: set[str] = set()
            neg_ship: set[str] = set()
            for sd in ship_list:
                if not isinstance(sd, dict) or sd.get("shippingDestination") is None:
                    continue
                dest_raw = sd["shippingDestination"]
                dests = dest_raw if isinstance(dest_raw, list) else [dest_raw]
                dns = sd.get("doesNotShip")
                is_excluded = dns is True or (isinstance(dns, str) and dns.strip().lower() == "true")
                for d in dests:
                    codes = _extract_region_codes(d)
                    if not codes:
                        continue
                    if is_excluded:
                        sub_scoped = isinstance(d, dict) and any(
                            d.get(k) for k in ("addressRegion", "postalCode", "postalCodePrefix", "postalCodeRange")
                        )
                        if not sub_scoped:
                            neg_ship.update(codes)
                    else:
                        pos_ship.update(codes)
            if "US" in neg_ship:
                raise CandidateSkipError(
                    "non_us_eligibility",
                    f"Offer/Product {idx} shippingDetails sets doesNotShip=true for US.",
                    http_status=http_status,
                )
            if pos_ship:
                if "US" not in pos_ship:
                    raise CandidateSkipError(
                        "non_us_eligibility",
                        f"Offer/Product {idx} shippingDestination={sorted(pos_ship)} excludes US.",
                        http_status=http_status,
                    )
                explicit_shipping_us = True

    # 2. Enforce explicit storefront country/locale markers BEFORE accepting US
    m_sc = _SHOPIFY_COUNTRY_RE.search(html_text or "")
    shopify_country_ev: EvidencePointer | None = None
    if m_sc:
        code = m_sc.group(1).upper()
        if code != "US":
            raise CandidateSkipError(
                "non_us_eligibility",
                f"Shopify.country is '{code}', not 'US'.",
                http_status=http_status,
            )
        shopify_country_ev = EvidencePointer(
            snapshot_sha256=sha,
            source_url=final_url,
            locator="html:Shopify.country",
            excerpt=m_sc.group(0),
            method="structured_retailer_data",
        )

    sel_code, sel_excerpt = _extract_selected_country_code(html_text or "")
    country_code_ev: EvidencePointer | None = None
    if sel_code:
        if sel_code != "US":
            raise CandidateSkipError(
                "non_us_eligibility",
                f"Storefront selectedCountry is '{sel_code}', not 'US'.",
                http_status=http_status,
            )
        country_code_ev = EvidencePointer(
            snapshot_sha256=sha,
            source_url=final_url,
            locator="html:selectedCountry",
            excerpt=sel_excerpt or f"selectedCountry={sel_code}",
            method="structured_retailer_data",
        )

    host = urlparse(final_url).netloc.lower().split(":", 1)[0]
    if any(host.endswith(tld) for tld in _NON_US_CCTLDS):
        raise CandidateSkipError(
            "non_us_eligibility",
            f"Storefront host '{host}' uses a non-US country-code TLD.",
            http_status=http_status,
        )

    soup = BeautifulSoup(html_text or "", "html.parser")
    og_locale_ev: EvidencePointer | None = None
    og_locale = soup.find("meta", attrs={"property": "og:locale"})
    if og_locale and (og_locale.get("content") or "").strip():
        loc_val = str(og_locale["content"]).strip()
        m_loc = re.match(r"^[a-z]{2}[_\-]([a-z]{2})$", loc_val, re.I)
        if m_loc:
            region = m_loc.group(1).upper()
            if region != "US":
                raise CandidateSkipError(
                    "non_us_eligibility",
                    f"og:locale='{loc_val}' indicates non-US region '{region}'.",
                    http_status=http_status,
                )
            og_locale_ev = EvidencePointer(
                snapshot_sha256=sha,
                source_url=final_url,
                locator="html:meta[og:locale]",
                excerpt=f"og:locale={loc_val} (US)",
                method="parsed_retailer_page",
            )

    html_lang_ev: EvidencePointer | None = None
    html_tag = soup.find("html")
    if html_tag and (html_tag.get("lang") or "").strip():
        lang_val = str(html_tag["lang"]).strip()
        m_lang = re.match(r"^[a-z]{2}[_\-]([a-z]{2})$", lang_val, re.I)
        if m_lang:
            region = m_lang.group(1).upper()
            if region != "US":
                raise CandidateSkipError(
                    "non_us_eligibility",
                    f"<html lang='{lang_val}'> indicates non-US region '{region}'.",
                    http_status=http_status,
                )
            html_lang_ev = EvidencePointer(
                snapshot_sha256=sha,
                source_url=final_url,
                locator="html:html[lang]",
                excerpt=f"html lang={lang_val} (US)",
                method="parsed_retailer_page",
            )

    # 3. Return strongest verified US eligibility signal
    if explicit_offer_us:
        return EvidencePointer(
            snapshot_sha256=sha,
            source_url=final_url,
            locator="jsonld:eligibleRegion",
            excerpt="eligibleRegion includes US",
            method="structured_retailer_data",
        )
    if explicit_shipping_us:
        return EvidencePointer(
            snapshot_sha256=sha,
            source_url=final_url,
            locator="jsonld:shippingDestination",
            excerpt="shippingDestination includes US",
            method="structured_retailer_data",
        )
    if shopify_country_ev is not None:
        return shopify_country_ev
    if country_code_ev is not None:
        return country_code_ev
    if og_locale_ev is not None:
        return og_locale_ev
    if html_lang_ev is not None:
        return html_lang_ev

    # 4. <link rel="alternate" hreflang="en-us" href="..."> matching this URL's host/path
    norm_final = urlparse(final_url)
    for link in soup.find_all("link", attrs={"hreflang": True, "href": True}):
        hl = str(link.get("hreflang") or "").strip().lower()
        href = str(link.get("href") or "").strip()
        if hl == "en-us":
            p_href = urlparse(urljoin(final_url, href))
            if p_href.netloc.lower() == norm_final.netloc.lower() and (
                p_href.path.rstrip("/") == norm_final.path.rstrip("/")
            ):
                return EvidencePointer(
                    snapshot_sha256=sha,
                    source_url=final_url,
                    locator="html:link[hreflang=en-us]",
                    excerpt=f"hreflang=en-us href={href[:100]}",
                    method="parsed_retailer_page",
                )

    raise CandidateSkipError(
        "unverified_us_eligibility",
        "No explicit US country, eligibleRegion, or en-US locale marker found; "
        "refusing to infer US eligibility from USD currency alone.",
        http_status=http_status,
    )


def _detect_currency_from_html(
    html_text: str, source_url: str, sha: str
) -> tuple[str | None, EvidencePointer | None]:
    """Detect explicit ISO currency code from HTML metadata / Shopify scripts / JSON-LD."""
    m = _SHOPIFY_CURRENCY_RE.search(html_text or "")
    if m:
        code = m.group(1).upper()
        return code, EvidencePointer(
            snapshot_sha256=sha,
            source_url=source_url,
            locator="html:Shopify.currency.active",
            excerpt=m.group(0)[:120],
            method="structured_retailer_data",
        )

    m = _SHOPIFY_ANALYTICS_CURRENCY_RE.search(html_text or "")
    if m:
        code = m.group(1).upper()
        return code, EvidencePointer(
            snapshot_sha256=sha,
            source_url=source_url,
            locator="html:ShopifyAnalytics.meta.currency",
            excerpt=m.group(0)[:120],
            method="structured_retailer_data",
        )

    soup = BeautifulSoup(html_text or "", "html.parser")
    for prop in ("og:price:currency", "product:price:currency"):
        tag = soup.find("meta", attrs={"property": prop}) or soup.find("meta", attrs={"name": prop})
        if tag and (tag.get("content") or "").strip():
            code = str(tag["content"]).strip().upper()
            return code, EvidencePointer(
                snapshot_sha256=sha,
                source_url=source_url,
                locator=f"html:meta[{prop}]",
                excerpt=f"{prop}={code}",
                method="parsed_retailer_page",
            )

    for obj in extract_jsonld_objects(html_text):
        offers = obj.get("offers")
        offer_list = (
            offers if isinstance(offers, list) else ([offers] if isinstance(offers, dict) else [])
        )
        for offer in offer_list:
            if isinstance(offer, dict) and isinstance(offer.get("priceCurrency"), str):
                code = offer["priceCurrency"].strip().upper()
                if code:
                    return code, EvidencePointer(
                        snapshot_sha256=sha,
                        source_url=source_url,
                        locator="jsonld:offers/priceCurrency",
                        excerpt=f"priceCurrency={code}",
                        method="structured_retailer_data",
                    )
        has_variant = obj.get("hasVariant")
        if isinstance(has_variant, list):
            for v in has_variant:
                v_offers = v.get("offers") if isinstance(v, dict) else None
                if isinstance(v_offers, dict) and isinstance(v_offers.get("priceCurrency"), str):
                    code = v_offers["priceCurrency"].strip().upper()
                    if code:
                        return code, EvidencePointer(
                            snapshot_sha256=sha,
                            source_url=source_url,
                            locator="jsonld:hasVariant/offers/priceCurrency",
                            excerpt=f"priceCurrency={code}",
                            method="structured_retailer_data",
                        )

    return None, None


def _clean_text(raw: str) -> str:
    text = html_lib.unescape(raw or "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _is_markdown_table_line(text: str) -> bool:
    stripped = text.strip()
    if _MARKDOWN_TABLE_ROW_RE.match(stripped):
        return True
    if stripped.count("|") >= 2:
        return True
    return False


def _resolve_measurement_scope(
    clause: str,
    known_options: dict[str, list[str]],
) -> tuple[bool, dict[str, str]]:
    """Inspect a text clause for explicit size/variant scope qualifiers.

    Returns `(keep_measurement, applies_to_options)`:
    - `(True, {})` when no size/variant scope qualifier is present (product-wide measurement).
    - `(True, {opt_name: exact_val})` when an explicit scope qualifier maps unambiguously
      to one exact declared option value.
    - `(False, {})` when a scope qualifier is present but cannot be mapped unambiguously
      (omits uncertain measurement rather than leaking it into `common` or wrong variant!).
    """
    matched_tokens: list[str] = []
    has_scope_cue = False
    for pat in _MEASUREMENT_SCOPE_PATTERNS:
        for m in pat.finditer(clause):
            has_scope_cue = True
            if "val" in pat.groupindex and m.group("val"):
                matched_tokens.append(m.group("val").strip())

    if not has_scope_cue:
        return True, {}

    if not matched_tokens or not known_options:
        return False, {}

    # Require all scope tokens in this clause to resolve to the SAME single exact option value
    resolved: dict[str, str] = {}
    for tok in matched_tokens:
        tok_low = re.sub(r"\s+", " ", tok.strip().lower())
        alias_set = _SIZE_TOKEN_ALIASES.get(tok_low, {tok_low})
        matches: list[tuple[str, str]] = []
        for opt_name, allowed_vals in known_options.items():
            for raw_val in allowed_vals:
                rv_low = re.sub(r"\s+", " ", raw_val.strip().lower())
                if rv_low == tok_low or rv_low in alias_set:
                    matches.append((opt_name, raw_val))
        if len(matches) != 1:
            return False, {}
        opt_name, exact_val = matches[0]
        if opt_name in resolved and resolved[opt_name] != exact_val:
            return False, {}
        resolved[opt_name] = exact_val

    return (True, resolved) if resolved else (False, {})


def _extract_description_content(
    body_html: str,
    *,
    source_url: str,
    sha: str,
    locator_prefix: str,
    known_options: dict[str, list[str]] | None = None,
) -> tuple[
    list[GroundedValue[str]],
    list[GroundedValue[str]],
    list[GroundedValue[str]],
    list[MeasurementIR],
    list[GroundedValue[str]],
    list[GroundedValue[str]],
]:
    """Deterministically extract plain paragraphs, bullets, fit notes, scope-aware
    measurements, composition, and care instructions without inventing facts.
    """
    paragraphs: list[GroundedValue[str]] = []
    highlights: list[GroundedValue[str]] = []
    fit_notes: list[GroundedValue[str]] = []
    measurements: list[MeasurementIR] = []
    composition: list[GroundedValue[str]] = []
    care_instructions: list[GroundedValue[str]] = []
    opt_map = known_options or {}

    if not body_html or not body_html.strip():
        return paragraphs, highlights, fit_notes, measurements, composition, care_instructions

    soup = BeautifulSoup(body_html, "html.parser")
    for table in soup.find_all("table"):
        table.decompose()

    seen_para: set[str] = set()
    seen_bullet: set[str] = set()
    seen_fit: set[str] = set()
    seen_comp: set[str] = set()
    seen_care: set[str] = set()
    seen_meas: set[tuple[str, str, float | None, float | None, float | None, tuple[tuple[str, str], ...]]] = set()

    def _scan_facts(text: str, locator: str) -> None:
        if _is_markdown_table_line(text):
            return
        if _FIT_NOTE_RE.search(text) and text not in seen_fit and len(text) <= 280:
            seen_fit.add(text)
            fit_notes.append(
                GroundedValue(
                    value=text,
                    evidence=EvidencePointer(
                        snapshot_sha256=sha,
                        source_url=source_url,
                        locator=locator,
                        excerpt=text[:140],
                        method="parsed_retailer_page",
                    ),
                )
            )
        for comp_match in _COMPOSITION_RE.finditer(text):
            comp_str = _clean_text(comp_match.group(0)).rstrip(".,;")
            if comp_str and comp_str.lower() not in seen_comp:
                seen_comp.add(comp_str.lower())
                composition.append(
                    GroundedValue(
                        value=comp_str,
                        evidence=EvidencePointer(
                            snapshot_sha256=sha,
                            source_url=source_url,
                            locator=locator,
                            excerpt=comp_str[:140],
                            method="parsed_retailer_page",
                        ),
                    )
                )
        if _CARE_KEYWORDS_RE.search(text) and text.lower() not in seen_care and len(text) <= 220:
            seen_care.add(text.lower())
            care_instructions.append(
                GroundedValue(
                    value=text,
                    evidence=EvidencePointer(
                        snapshot_sha256=sha,
                        source_url=source_url,
                        locator=locator,
                        excerpt=text[:140],
                        method="parsed_retailer_page",
                    ),
                )
            )
        # Split into sentences/clauses so scope qualifiers bind accurately to their measurement
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
            sentence = sentence.strip()
            if not sentence:
                continue
            for parsed in parse_measurement_mentions(sentence, require_separator=True):
                keep, scope = _resolve_measurement_scope(sentence, opt_map)
                if not keep:
                    continue
                key = (
                    parsed.normalized_label,
                    parsed.unit,
                    parsed.value,
                    parsed.min_value,
                    parsed.max_value,
                    tuple(sorted(scope.items())),
                )
                if key in seen_meas:
                    continue
                seen_meas.add(key)
                subject = (
                    "garment"
                    if parsed.normalized_label
                    in {
                        "chest",
                        "back length",
                        "body length",
                        "sleeve length",
                        "inseam",
                        "waist",
                        "rise",
                    }
                    else "object"
                )
                # Always preserve the exact matched measurement span in the evidence excerpt!
                excerpt_text = parsed.raw_span
                if len(sentence) <= 140 and parsed.raw_span in sentence:
                    excerpt_text = sentence
                measurements.append(
                    MeasurementIR(
                        label=parsed.label,
                        subject=subject,
                        value=parsed.value,
                        min_value=parsed.min_value,
                        max_value=parsed.max_value,
                        unit=parsed.unit,
                        method=None,
                        applies_to_options=scope,
                        evidence=EvidencePointer(
                            snapshot_sha256=sha,
                            source_url=source_url,
                            locator=locator,
                            excerpt=excerpt_text,
                            method="parsed_retailer_page",
                        ),
                    )
                )

    for idx, li in enumerate(soup.find_all("li")):
        text = _clean_text(li.get_text(" ", strip=True))
        if not text or _is_markdown_table_line(text) or text in seen_bullet:
            continue
        seen_bullet.add(text)
        loc = f"{locator_prefix}/li[{idx}]"
        highlights.append(
            GroundedValue(
                value=text,
                evidence=EvidencePointer(
                    snapshot_sha256=sha,
                    source_url=source_url,
                    locator=loc,
                    excerpt=text[:140],
                    method="parsed_retailer_page",
                ),
            )
        )
        _scan_facts(text, loc)

    for idx, p in enumerate(soup.find_all("p")):
        text = _clean_text(p.get_text(" ", strip=True))
        if not text or _is_markdown_table_line(text) or text in seen_para:
            continue
        seen_para.add(text)
        loc = f"{locator_prefix}/p[{idx}]"
        paragraphs.append(
            GroundedValue(
                value=text,
                evidence=EvidencePointer(
                    snapshot_sha256=sha,
                    source_url=source_url,
                    locator=loc,
                    excerpt=text[:140],
                    method="parsed_retailer_page",
                ),
            )
        )
        _scan_facts(text, loc)

    if not paragraphs and not highlights:
        plain = _clean_text(soup.get_text(" ", strip=True))
        if plain and not _is_markdown_table_line(plain):
            loc = f"{locator_prefix}/text"
            paragraphs.append(
                GroundedValue(
                    value=plain,
                    evidence=EvidencePointer(
                        snapshot_sha256=sha,
                        source_url=source_url,
                        locator=loc,
                        excerpt=plain[:140],
                        method="parsed_retailer_page",
                    ),
                )
            )
            _scan_facts(plain, loc)

    return paragraphs, highlights, fit_notes, measurements, composition, care_instructions


def _extract_rating_from_jsonld(
    html_text: str,
    source_url: str,
    sha: str,
) -> RatingIR | None:
    for obj in extract_jsonld_objects(html_text):
        agg = obj.get("aggregateRating")
        if not isinstance(agg, dict):
            continue
        try:
            rating_val = float(agg["ratingValue"])
        except (KeyError, TypeError, ValueError):
            continue
        try:
            scale_max = float(agg.get("bestRating", 5))
        except (TypeError, ValueError):
            scale_max = 5.0
        if not (math.isfinite(rating_val) and math.isfinite(scale_max)):
            continue
        if scale_max <= 0 or rating_val < 0 or rating_val > scale_max:
            continue
        review_count = _parse_optional_nonneg_int(agg.get("reviewCount"))
        rating_count = _parse_optional_nonneg_int(agg.get("ratingCount"))
        return RatingIR(
            value=rating_val,
            scale_max=scale_max,
            review_count=review_count,
            rating_count=rating_count,
            source_url=source_url,
            evidence=EvidencePointer(
                snapshot_sha256=sha,
                source_url=source_url,
                locator="jsonld:aggregateRating",
                excerpt=f"ratingValue={rating_val}/{scale_max}, reviewCount={review_count}",
                method="structured_retailer_data",
            ),
        )
    return None


def _parse_optional_nonneg_int(val: Any) -> int | None:
    if val is None:
        return None
    try:
        n = int(str(val).strip())
        return n if n >= 0 else None
    except ValueError:
        return None


def _parse_price_minor(raw_price: Any) -> int | None:
    if raw_price is None or isinstance(raw_price, bool):
        return None
    try:
        val = float(str(raw_price).replace(",", "").strip())
    except ValueError:
        return None
    if not math.isfinite(val) or val < 0:
        return None
    return int(round(val * 100))


def _map_schema_availability(raw: Any) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    token = raw.strip().rsplit("/", 1)[-1].lower()
    token = re.sub(r"[^a-z]", "", token)
    return _AVAILABILITY_SCHEMA_MAP.get(token)
