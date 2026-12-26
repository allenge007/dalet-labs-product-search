"""Stage 1 query planning, URL canonicalization, and non-PDP candidate filtering."""

from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

_TRACKING_PARAMS = {
    "fbclid",
    "gclid",
    "dclid",
    "msclkid",
    "srsltid",
    "twclid",
    "mc_cid",
    "mc_eid",
    "ref",
    "ref_",
    "referrer",
    "source",
    "campaign",
    "trk",
    "variant",
    "pos",
    "pr_prod_strat",
    "pr_rec_id",
    "pr_rec_pid",
    "pr_ref_pid",
    "pr_seq",
}

_NON_MERCHANT_DOMAINS = {
    "youtube.com",
    "youtu.be",
    "reddit.com",
    "old.reddit.com",
    "instagram.com",
    "facebook.com",
    "tiktok.com",
    "pinterest.com",
    "twitter.com",
    "x.com",
    "wikipedia.org",
    "en.wikipedia.org",
    "google.com",
    "bing.com",
    "duckduckgo.com",
    "nytimes.com",
    "wirecutter.com",
    "forbes.com",
    "gq.com",
    "vogue.com",
    "esquire.com",
    "runnersworld.com",
    "gearpatrol.com",
    "outdoorgearlab.com",
    "trustpilot.com",
    "yelp.com",
    "quora.com",
    "medium.com",
    "substack.com",
    "linkedin.com",
}


def _strip_host(netloc: str) -> str:
    host = netloc.lower().strip()
    if ":" in host:
        host = host.split(":", 1)[0]
    if host.startswith("www."):
        host = host[4:]
    return host


def canonicalize_url(raw_url: str) -> str:
    """Normalize a candidate product URL for deterministic deduplication."""
    cleaned = raw_url.strip().rstrip(".,;:)")
    parsed = urlparse(cleaned)
    scheme = "https" if parsed.scheme in {"http", "https", ""} else parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = re.sub(r"/{2,}", "/", parsed.path or "/")
    if len(path) > 1 and path.endswith("/"):
        path = path[:-1]

    kept_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if not k.lower().startswith("utm_") and k.lower() not in _TRACKING_PARAMS
    ]
    kept_params.sort()
    query = urlencode(kept_params, doseq=True)
    return urlunparse((scheme, netloc, path, "", query, ""))


def classify_candidate_url(raw_url: str) -> tuple[bool, str | None]:
    """Quick URL-level filter excluding obvious non-product-page destinations."""
    parsed = urlparse(raw_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return False, "invalid_url"
    host = _strip_host(parsed.netloc)
    if host in _NON_MERCHANT_DOMAINS or any(
        host.endswith("." + domain) for domain in _NON_MERCHANT_DOMAINS
    ):
        return False, "non_merchant_domain"
    path_lower = (parsed.path or "").lower()
    if path_lower.endswith((".pdf", ".jpg", ".jpeg", ".png", ".webp", ".gif", ".xml")):
        return False, "non_html_asset_url"
    if path_lower in {"", "/"}:
        return False, "homepage_not_pdp"
    if re.search(r"/(blog|blogs|articles|news|search|collections/[^/]+/?)$", path_lower):
        return False, "non_product_page_url"
    return True, None


def _extract_hard_constraint_phrase(query: str) -> str:
    return " ".join(query.strip().split())


def expand_us_shopping_queries(
    query: str,
    round_index: int = 0,
    *,
    exclude_domains: list[str] | set[str] | None = None,
) -> list[str]:
    """Expand a user query into 3-5 focused US shopping sub-queries.

    In rounds > 0, optionally incorporates already-attempted/failed domains as
    negative exclusion hints so subsequent live searches surface new US stores.
    """
    core = _extract_hard_constraint_phrase(query)
    if not core:
        raise ValueError("Search query must be non-empty")

    excl_list = sorted({_strip_host(d) for d in (exclude_domains or []) if d and d.strip()})[:15]
    excl_suffix = ""
    if round_index > 0 and excl_list:
        excl_suffix = (
            f" (exclude domains: {', '.join(excl_list)}; "
            "find different independent US brand stores with direct product pages)"
        )

    if round_index == 0:
        return [
            f"{core} buy online US store",
            f"{core} official product page USD",
            f"{core} /products/ shop US",
            f"{core} size color in stock US retailer",
        ]
    if round_index == 1:
        return [
            f'"{core}" direct US brand product page{excl_suffix}',
            f"{core} independent US DTC online store /products/{excl_suffix}",
            f"{core} US boutique shop USD in stock{excl_suffix}",
        ]
    return [
        f"{core} smaller US brand online store /products/{excl_suffix}",
        f"{core} direct merchant product listing United States USD{excl_suffix}",
        f"{core} buy direct US online store product variants{excl_suffix}",
    ]
