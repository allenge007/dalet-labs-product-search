"""In-memory job manager, BYOK credential isolation, rate limiter, and payload builders."""

from __future__ import annotations

from collections import deque
import hashlib
from importlib import resources as importlib_resources
import json
import os
from pathlib import Path
import re
import secrets
import tempfile
import threading
import time
from typing import Any, Callable
from urllib.parse import parse_qs, unquote, urlparse

from dalet_search.acquisition.http import (
    LiveHttpFetcher,
    SnapshotBundle,
    compute_snapshot_sha256,
)
from dalet_search.acquisition.parsers import parse_snapshot_to_ir
from dalet_search.contract.v6_assembler import assemble_v6_response
from dalet_search.contract.validation import run_official_validator_cli, validate_v6_record
from dalet_search.discovery.fusion import get_discovery_provider
from dalet_search.discovery.query import canonicalize_url
from dalet_search.models import (
    BudgetConfig,
    CandidateLedgerEntry,
    CandidateSkipError,
    ProviderNotConfiguredError,
    ReferenceImage,
    UngroundedFieldError,
    contains_image_data_blob,
    sanitize_display_text,
    sanitize_error_detail,
    scrub_reference_image_text,
    utc_now_iso,
    validate_api_key,
)
from dalet_search.pipeline import run_live_search
from dalet_search.providers.openai import OpenAIWebSearchProvider


class SearchBusyError(RuntimeError):
    """Raised when active live search admission capacity is full."""


class RateLimitError(RuntimeError):
    """Raised when a client IP exceeds the public BYOK sliding-window rate limit."""

    def __init__(self, message: str, *, retry_after_s: int = 60) -> None:
        super().__init__(message)
        self.retry_after_s = max(1, int(retry_after_s))


ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
DEFAULT_DEMO_MODEL = "gpt-6-luna"
ALLOWED_DEMO_MODELS = frozenset(
    {"gpt-6-luna", "gpt-5.4-mini", "gpt-5.4-nano", "gpt-5-mini", "gpt-4o-mini", "gpt-4.1-mini"}
)
ALLOWED_PROVIDERS = frozenset({"openai", "gemini", "anthropic"})
DEFAULT_PROVIDER_MODELS: dict[str, str] = {
    "openai": DEFAULT_DEMO_MODEL,
    "gemini": "gemini-2.5-flash",
    "anthropic": "claude-sonnet-4-6",
}
ALLOWED_PROVIDER_MODELS: dict[str, frozenset[str]] = {
    "openai": ALLOWED_DEMO_MODELS,
    "gemini": frozenset({"gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"}),
    "anthropic": frozenset({"claude-sonnet-4-6", "claude-sonnet-4-5", "claude-haiku-4-5"}),
}
_SAFE_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")
_FORBIDDEN_QUERY_KEY_PARAMS = frozenset(
    {"api_key", "apikey", "key", "token", "x-provider-api-key", "x_provider_api_key"}
)
PUBLIC_BYOK_MAX_BODY_BYTES = 16 * 1024
PUBLIC_BYOK_MAX_QUERY_CHARS = 400
PUBLIC_BYOK_MAX_RESULTS = 5
DEFAULT_FIXTURES_DIR = Path(__file__).resolve().parents[3] / "tests" / "fixtures"
DEFAULT_RECORDED_RUNS_PATH = Path(__file__).resolve().parents[3] / "docs" / "recorded-runs.json"
PACKAGED_DOCS_PACKAGE = "dalet_search.web._docs"


def read_packaged_doc_text(filename: str) -> str | None:
    """Read a bundled static asset from the installed wheel package (never os.getcwd())."""
    try:
        resource = importlib_resources.files(PACKAGED_DOCS_PACKAGE).joinpath(filename)
        if resource.is_file():
            return resource.read_text(encoding="utf-8")
    except (ModuleNotFoundError, FileNotFoundError, OSError, TypeError, AttributeError):
        return None
    return None


def resolve_verified_repo_docs_dir(module_file: str | Path = __file__) -> Path | None:
    """Return repository `docs/` ONLY when running from a verified `src/` source checkout."""
    module_path = Path(module_file).resolve()
    if len(module_path.parents) < 4:
        return None
    src_root = module_path.parents[2]
    repo_root = module_path.parents[3]
    if src_root.name != "src":
        return None
    if not (repo_root / "pyproject.toml").is_file():
        return None
    expected_self = repo_root / "src" / "dalet_search" / "web" / module_path.name
    if not expected_self.is_file() or expected_self.resolve() != module_path:
        return None
    docs_dir = repo_root / "docs"
    return docs_dir if docs_dir.is_dir() else None

SEARCH_ERROR_REASONS = frozenset({"discovery_subquery_error", "discovery_search_not_executed"})

SKIP_REASON_META: dict[str, tuple[str, str]] = {
    "unverified_variant_completeness": (
        "Incomplete variant data",
        "Independent page sources disagreed or could not confirm the complete variant set (including sold-out options).",
    ),
    "non_usd_currency": (
        "Non-USD pricing",
        "Storefront prices are not listed in USD; the pipeline skips rather than converting currencies.",
    ),
    "non_us_eligibility": (
        "Non-US market",
        "Storefront or offer metadata explicitly excludes the United States.",
    ),
    "unverified_us_eligibility": (
        "Unverified US market",
        "Page lacked an explicit US country, region, or locale signal (never inferred from USD alone).",
    ),
    "missing_explicit_stock": (
        "Missing stock status",
        "One or more variants lacked an explicit in-stock or sold-out signal.",
    ),
    "unmappable_option_kind": (
        "Unknown option type",
        "Merchant option label is ambiguous and outside the strict V6 option whitelist.",
    ),
    "unsupported_storefront": (
        "Unsupported storefront",
        "Page did not expose public Shopify storefront JSON or structured JSON-LD product data.",
    ),
    "http_429_rate_limited": (
        "Rate limited by store",
        "Merchant returned HTTP 429; skipped politely with zero anti-bot bypass.",
    ),
    "http_403_blocked": (
        "Blocked by store",
        "Merchant returned HTTP 403; skipped politely with zero anti-bot bypass.",
    ),
    "bot_challenge_detected": (
        "Bot challenge page",
        "Merchant presented a CAPTCHA or bot challenge; zero bypass attempted.",
    ),
    "robots_disallowed": (
        "Disallowed by robots.txt",
        "Target path is disallowed by the site's robots.txt policy.",
    ),
    "http_timeout": (
        "Request timed out",
        "Merchant exceeded the single per-site deadline.",
    ),
    "budget_exhausted": (
        "Candidate limit reached",
        "Skipped because the per-search candidate evaluation budget was reached.",
    ),
    "domain_short_circuited": (
        "Repeated failing store",
        "Short-circuited remaining URLs from a domain that already failed site-level checks (zero extra requests).",
    ),
    "rerank_pruned": (
        "Ranked below top results",
        "Passed official schema validation, but ranked below the requested top matches after visual and semantic reranking.",
    ),
    "cancelled_grace_expired": (
        "Cancelled after target reached",
        "In-flight store check was cancelled once enough verified products were ready and the short grace window expired.",
    ),
    "discovery_cancelled_early": (
        "Search stopped early",
        "Remaining sub-query was cancelled once enough verified products were ready.",
    ),
    "discovery_subquery_error": (
        "Upstream search API error",
        "The web search provider returned a temporary upstream HTTP error for this sub-query.",
    ),
    "discovery_search_not_executed": (
        "Ungrounded search response",
        "Rejected a text-only LLM response that did not execute live web search.",
    ),
    "v6_validation_failed": (
        "Schema validation failed",
        "Assembled record failed the official Alabaster V6 schema or semantic check.",
    ),
    "missing_price": (
        "Missing or invalid price",
        "One or more variants lacked a valid finite numeric price.",
    ),
    "ssrf_blocked": (
        "Blocked internal target (SSRF guard)",
        "Target URL resolved to a non-public IP address, disallowed scheme, or non-standard port and was blocked before connecting.",
    ),
}

FIXTURE_DISPLAY_LABELS: dict[str, str] = {
    "01_shopify_multi_variant": "Multi-variant store",
    "02_shopify_incomplete_mismatch": "Variant count mismatch",
    "03_shopify_non_usd": "Non-USD price",
    "04_jsonld_product_group": "JSON-LD product group",
    "05_jsonld_missing_stock": "Missing stock",
    "06_jsonld_unverified_dom_picker": "Unverified page picker",
    "07_shopify_unmappable_option": "Unknown option type",
    "08_non_us_eligibility": "Non-US market",
}

SOURCE_HUMAN_LABELS: dict[str, str] = {
    "shopify_json_endpoint": "Store data",
    "html_shopify_analytics": "Page data",
    "html_variant_select": "Page data",
    "html_jsonld_variants": "Structured data",
    "html_jsonld_aggregate_offer_count": "Structured data",
    "html_dom_variant_ids": "Page data",
    "html_dom_no_unmapped_selectors": "Page data",
}


def resolve_openai_key_in_memory(*, use_magpie_oai: bool = False) -> tuple[str | None, str]:
    """Resolve and validate OpenAI API key strictly in memory. Never prints or writes the key."""
    raw_env = os.environ.get("OPENAI_API_KEY") or ""
    if raw_env.strip():
        try:
            return validate_api_key(raw_env, provider_name="openai"), "env"
        except ValueError:
            return None, "invalid"
    if not use_magpie_oai:
        return None, "none"
    providers_path = Path.home() / ".config" / "magpie" / "providers.json"
    if not providers_path.is_file():
        return None, "none"
    try:
        data = json.loads(providers_path.read_text(encoding="utf-8"))
        for prov in data.get("providers") or []:
            if isinstance(prov, dict) and prov.get("id") == "openai":
                raw_key = str(prov.get("key") or "")
                if raw_key.strip():
                    try:
                        return validate_api_key(raw_key, provider_name="openai"), "magpie_memory"
                    except ValueError:
                        return None, "invalid"
    except (OSError, ValueError):
        return None, "none"
    return None, "none"


_CACHE_SECRET_PATTERNS = (
    re.compile(r"(?is)illegal header value\s+b?['\"].*?['\"]"),
    re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s,'\"\\]+"),
    re.compile(r"(?i)(bearer\s+)[^\s,'\"\\]{6,}"),
    re.compile(
        r"(?i)((?:x-provider-api-key|x-api-key|x-goog-api-key|api[_-]?key)\s*[:=]\s*)[^\s,'\"\\]+"
    ),
    re.compile(r"\bsk-[A-Za-z0-9_-]{10,}\b"),
    re.compile(r"\bAIza[A-Za-z0-9_-]{12,}\b"),
)


def _normalize_cors_origin(raw: str) -> str | None:
    """Normalize an explicit CORS origin (`scheme://host[:port]`); rejects wildcards and paths."""
    cleaned = (raw or "").strip().rstrip("/")
    if not cleaned or cleaned == "*":
        return None
    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    if (
        scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    host = parsed.hostname.lower()
    host_fmt = f"[{host}]" if ":" in host else host
    default_port = 443 if scheme == "https" else 80
    if port is None or port == default_port:
        return f"{scheme}://{host_fmt}"
    return f"{scheme}://{host_fmt}:{port}"


def validate_provider_and_model(
    provider: str | None,
    model: str | None = None,
    *,
    strict_model: bool = True,
) -> tuple[str, str]:
    """Validate provider against whitelist and model against per-provider allowlist + safe syntax."""
    clean_provider = (provider or "openai").strip().lower()
    if clean_provider not in ALLOWED_PROVIDERS:
        raise ValueError(
            f"Unsupported provider {provider!r}; allowed providers: {sorted(ALLOWED_PROVIDERS)}."
        )
    allowed_models = ALLOWED_PROVIDER_MODELS[clean_provider]
    default_model = DEFAULT_PROVIDER_MODELS[clean_provider]
    if model is None or not str(model).strip():
        return clean_provider, default_model
    clean_model = str(model).strip()
    if not _SAFE_MODEL_RE.fullmatch(clean_model) or ".." in clean_model:
        raise ValueError(f"Invalid model identifier {clean_model!r}.")
    if strict_model and clean_model not in allowed_models:
        raise ValueError(
            f"Unsupported model {clean_model!r} for provider '{clean_provider}'; "
            f"allowed: {sorted(allowed_models)}."
        )
    return clean_provider, clean_model if clean_model in allowed_models else default_model


def _collect_known_secrets(*, use_magpie_oai: bool = False) -> tuple[str, ...]:
    """Collect any configured env / magpie OpenAI keys in memory solely for redaction."""
    found: list[str] = []
    raw_env = os.environ.get("OPENAI_API_KEY") or ""
    if raw_env.strip():
        found.append(raw_env)
    key, _ = resolve_openai_key_in_memory(use_magpie_oai=use_magpie_oai)
    if key:
        found.append(key)
    return tuple(dict.fromkeys(found))


def _sanitize_error_text(text: Any, *, secrets_to_redact: tuple[str, ...] = ()) -> str:
    """Redact any credentials, raw auth headers, illegal header dumps, or control chars."""
    if not isinstance(text, str) or not text:
        return ""
    cleaned = text
    for raw_secret in secrets_to_redact:
        if not raw_secret:
            continue
        tokens = [raw_secret, raw_secret.strip()]
        tokens.extend(
            part.strip()
            for part in re.split(r"[\r\n\x00]+", raw_secret)
            if len(part.strip()) >= 6
        )
        for tok in sorted(set(t for t in tokens if t), key=len, reverse=True):
            cleaned = cleaned.replace(tok, "[REDACTED]")
    for idx, pat in enumerate(_CACHE_SECRET_PATTERNS):
        if idx in {0, 4, 5}:
            cleaned = pat.sub("[REDACTED]", cleaned)
        else:
            cleaned = pat.sub(r"\1[REDACTED]", cleaned)
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", cleaned).strip()
    cleaned = scrub_reference_image_text(cleaned)
    return cleaned


def _sanitize_cached_payload(
    payload: dict[str, Any],
    *,
    secrets_to_redact: tuple[str, ...] = (),
    reference_image: ReferenceImage | None = None,
) -> tuple[dict[str, Any], bool]:
    """Sanitize legacy/persisted error detail and display metadata fields (never mutating V6 JSON)."""
    changed = False
    data = dict(payload)
    for top_key in ("query", "intent_summary"):
        val = data.get(top_key)
        if isinstance(val, str) and val:
            if contains_image_data_blob(val, reference_image=reference_image):
                new_val = "Visual product match"
            else:
                new_val = scrub_reference_image_text(val, reference_image=reference_image)
                if sanitize_display_text(new_val) is None:
                    new_val = "Visual product match"
            if new_val != val:
                data[top_key] = new_val
                changed = True

    prods = data.get("products")
    if isinstance(prods, list):
        new_prods: list[Any] = []
        for p in prods:
            if not isinstance(p, dict):
                new_prods.append(p)
                continue
            p_copy = dict(p)
            mr = p_copy.get("match_reason")
            if isinstance(mr, str) and mr:
                clean_mr = sanitize_display_text(mr)
                if clean_mr is None or contains_image_data_blob(
                    clean_mr, reference_image=reference_image
                ):
                    p_copy["match_reason"] = None
                    changed = True
                else:
                    scrubbed_mr = scrub_reference_image_text(
                        clean_mr, reference_image=reference_image
                    )
                    if scrubbed_mr != mr:
                        p_copy["match_reason"] = scrubbed_mr
                        changed = True
            new_prods.append(p_copy)
        data["products"] = new_prods

    for list_key in ("search_errors", "skipped_stores", "skip_ledger"):
        entries = data.get(list_key)
        if not isinstance(entries, list):
            continue
        new_entries: list[Any] = []
        for item in entries:
            if not isinstance(item, dict):
                new_entries.append(item)
                continue
            item_copy = dict(item)
            for field_name in ("detail", "skip_detail", "raw_error", "message"):
                val = item_copy.get(field_name)
                if isinstance(val, str) and val:
                    sanitized = _sanitize_error_text(val, secrets_to_redact=secrets_to_redact)
                    if reference_image is not None:
                        sanitized = scrub_reference_image_text(
                            sanitized, reference_image=reference_image
                        )
                    if sanitized != val:
                        item_copy[field_name] = sanitized
                        changed = True
            new_entries.append(item_copy)
        data[list_key] = new_entries

    rounds = data.get("rounds")
    if isinstance(rounds, list):
        new_rounds: list[Any] = []
        for rnd in rounds:
            if not isinstance(rnd, dict):
                new_rounds.append(rnd)
                continue
            r_copy = dict(rnd)
            sqs = r_copy.get("sub_queries")
            if isinstance(sqs, list):
                filtered_sqs = [
                    sq
                    for sq in sqs
                    if isinstance(sq, str)
                    and not contains_image_data_blob(sq, reference_image=reference_image)
                ]
                if filtered_sqs != sqs:
                    r_copy["sub_queries"] = filtered_sqs
                    changed = True
            new_rounds.append(r_copy)
        data["rounds"] = new_rounds
    return data, changed


def _sanitize_http_url(url: Any) -> str | None:
    """Allow only absolute http:// or https:// URLs with a non-empty host."""
    if not isinstance(url, str):
        return None
    cleaned = url.strip()
    if not cleaned:
        return None
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return None
    return cleaned


def _humanize_domain(url: str) -> str:
    parsed = urlparse(url or "")
    host = (parsed.netloc or "").lower().split(":", 1)[0]
    return host[4:] if host.startswith("www.") else host


def _humanize_product_from_url(url: str) -> str:
    """Derive a clean, readable product label from a merchant URL."""
    if not url or not url.startswith("http"):
        return url.removeprefix("subquery://")
    parsed = urlparse(url)
    qs = parse_qs(parsed.query)
    segments = [unquote(s) for s in (parsed.path or "").split("/") if s]
    slug = ""
    if "products" in segments:
        idx = segments.index("products")
        if idx + 1 < len(segments):
            slug = segments[idx + 1]
    elif "product" in segments:
        idx = segments.index("product")
        if idx + 1 < len(segments):
            slug = segments[idx + 1]
    elif "item" in segments:
        idx = segments.index("item")
        if idx + 1 < len(segments):
            slug = segments[idx + 1]
    elif segments:
        slug = segments[-1]

    slug = re.sub(r"\.(html?|php|do|aspx)$", "", slug, flags=re.IGNORECASE)
    if slug.lower() in {"product", "browse", "item", "index", ""} or slug.isdigit():
        pid = (qs.get("pid") or qs.get("id") or qs.get("ID") or [""])[0].strip()
        if pid:
            return f"Product #{pid}"
        return f"Product #{slug}" if slug.isdigit() else "Product page"

    words = [w for w in re.split(r"[-_]+", slug) if w]
    formatted = " ".join(
        w.upper() if len(w) <= 2 and w.isalpha() and w.lower() in {"us", "uk", "eu"} else w.capitalize()
        for w in words[:8]
    )
    return formatted or "Product page"


def _is_routable_image_url(url: str | None) -> bool:
    if not url or not isinstance(url, str) or not url.startswith("https://"):
        return False
    host = urlparse(url).netloc.lower()
    if host.endswith(".example") or host == "example.com" or "/1/000" in url:
        return False
    return True


def _official_cli_verify_records(records: list[dict[str, Any]]) -> tuple[bool, int, dict[str, str]]:
    """Run the untouched official `validate_response.py` CLI on assembled records."""
    if not records:
        return True, 0, {}
    with tempfile.TemporaryDirectory(prefix="dalet-v6-cli-") as td:
        paths: list[Path] = []
        by_path: dict[str, str] = {}
        for idx, rec in enumerate(records, start=1):
            fp = Path(td) / f"{idx:02d}_{rec['item_code'][:16]}.json"
            fp.write_text(json.dumps(rec), encoding="utf-8")
            paths.append(fp)
            by_path[str(fp)] = rec["item_code"]
        res = run_official_validator_cli(paths)
        per_item: dict[str, str] = {}
        for row in res.results:
            if isinstance(row, dict) and "file" in row and "status" in row:
                ic = by_path.get(str(row["file"]))
                if ic:
                    per_item[ic] = str(row["status"])
        return res.passed, res.returncode, per_item


def _summarize_product_card(
    record: dict[str, Any],
    *,
    completeness_source: str | None,
    snapshot_sha256: str | None,
    cli_status: str,
    match_reason: str | None = None,
) -> dict[str, Any]:
    variants = record.get("variants") or []
    sold_out = sum(1 for v in variants if v.get("availability") == "out_of_stock")
    in_stock = sum(1 for v in variants if v.get("availability") == "in_stock")
    preorder = sum(1 for v in variants if v.get("availability") == "preorder")
    backorder = sum(1 for v in variants if v.get("availability") == "backorder")
    other_avail = len(variants) - sold_out - in_stock - preorder - backorder
    prices = [v["price_minor"] for v in variants if isinstance(v.get("price_minor"), int)]
    min_price = min(prices) / 100.0 if prices else None
    max_price = max(prices) / 100.0 if prices else None
    has_price_spread = min_price is not None and max_price is not None and min_price != max_price
    images = record.get("images") or []
    raw_hero = images[0]["url"] if images else None
    hero_url = raw_hero if _is_routable_image_url(raw_hero) else None
    page = record.get("product_page_v6") or {}
    modules = (page.get("source_metadata") or {}).get("modules") or {}

    return {
        "item_code": record["item_code"],
        "title": record["title"],
        "brand": record.get("brand"),
        "retailer_id": record["retailer_id"],
        "retailer_name": record["retailer_name"],
        "product_url": _sanitize_http_url(record.get("product_url")) or "",
        "country": record["country"],
        "currency": record["currency"],
        "observed_at": record["observed_at"],
        "hero_image_url": hero_url,
        "image_count": len(images),
        "options": record.get("options") or [],
        "variants": variants,
        "variant_count": len(variants),
        "variant_count_total": record.get("variant_count_total"),
        "in_stock_count": in_stock,
        "sold_out_count": sold_out,
        "preorder_count": preorder,
        "backorder_count": backorder,
        "other_availability_count": other_avail,
        "min_price_usd": min_price,
        "max_price_usd": max_price,
        "has_price_spread": has_price_spread,
        "completeness_source": completeness_source,
        "source_label": SOURCE_HUMAN_LABELS.get(completeness_source or "", "Store data"),
        "snapshot_sha256": snapshot_sha256,
        "official_validator_status": cli_status,
        "match_reason": match_reason,
        "selected_options": page.get("selected_options") or {},
        "source_modules": modules,
        "v6_record": record,
    }


def _split_ledger_entries(
    candidates: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate skipped store pages from upstream search API errors cleanly."""
    skipped_stores: list[dict[str, Any]] = []
    search_errors: list[dict[str, Any]] = []

    for c in candidates:
        if c.get("outcome") is not None and c.get("outcome") != "skipped":
            continue
        reason = c.get("skip_reason") or "unknown"
        group_title, explanation = SKIP_REASON_META.get(
            reason,
            ("Skipped by verification gate", "Candidate did not meet strict verification requirements."),
        )
        raw_url = c.get("canonical_url") or c.get("url") or c.get("original_url") or ""
        raw_detail = str(c.get("skip_detail") or c.get("detail") or "").strip()
        if reason in SEARCH_ERROR_REASONS or raw_url.startswith("subquery://"):
            sub_q = raw_url.removeprefix("subquery://")
            search_errors.append(
                {
                    "sub_query": sub_q,
                    "skip_reason": reason,
                    "group_title": group_title,
                    "explanation": explanation,
                    "http_status": c.get("http_status"),
                    "detail": raw_detail,
                    "attempted_at": c.get("attempted_at"),
                }
            )
        else:
            safe_url = _sanitize_http_url(raw_url)
            domain = _humanize_domain(safe_url or "")
            product_label = _humanize_product_from_url(safe_url or raw_url)
            skipped_stores.append(
                {
                    "url": safe_url or "",
                    "domain": domain,
                    "display_name": f"{domain} · {product_label}" if domain else product_label,
                    "product_label": product_label,
                    "skip_reason": reason,
                    "group_title": group_title,
                    "explanation": explanation,
                    "http_status": c.get("http_status"),
                    "detail": raw_detail,
                    "attempted_at": c.get("attempted_at"),
                }
            )

    return skipped_stores, search_errors


def _normalize_live_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Ensure cached or freshly run live payloads expose clean separated counts & display fields."""
    data = dict(payload)
    norm_products: list[dict[str, Any]] = []
    for p in data.get("products") or []:
        pc = dict(p)
        lo, hi = pc.get("min_price_usd"), pc.get("max_price_usd")
        pc["has_price_spread"] = bool(lo is not None and hi is not None and lo != hi)
        pc["source_label"] = SOURCE_HUMAN_LABELS.get(
            pc.get("completeness_source") or "", "Store data"
        )
        pc["product_url"] = _sanitize_http_url(pc.get("product_url")) or ""
        if not _is_routable_image_url(pc.get("hero_image_url")):
            pc["hero_image_url"] = None
        variants = pc.get("variants") or []
        if variants:
            pc["variant_count"] = len(variants)
            pc["in_stock_count"] = sum(1 for v in variants if v.get("availability") == "in_stock")
            pc["sold_out_count"] = sum(1 for v in variants if v.get("availability") == "out_of_stock")
            pc["preorder_count"] = sum(1 for v in variants if v.get("availability") == "preorder")
            pc["backorder_count"] = sum(1 for v in variants if v.get("availability") == "backorder")
            pc["other_availability_count"] = (
                len(variants)
                - pc["in_stock_count"]
                - pc["sold_out_count"]
                - pc["preorder_count"]
                - pc["backorder_count"]
            )
        norm_products.append(pc)
    data["products"] = norm_products

    if "skipped_stores" in data and "search_errors" in data:
        skipped_stores = [
            {**dict(s), "url": _sanitize_http_url(s.get("url")) or ""}
            for s in (data["skipped_stores"] or [])
            if isinstance(s, dict)
        ]
        search_errors = data["search_errors"]
        data["skipped_stores"] = skipped_stores
    else:
        skipped_stores, search_errors = _split_ledger_entries(data.get("skip_ledger") or [])
        data["skipped_stores"] = skipped_stores
        data["search_errors"] = search_errors

    summary = dict(data.get("summary") or {})
    summary["skipped_stores_count"] = len(skipped_stores)
    summary["search_errors_count"] = len(search_errors)
    summary["accepted_count"] = len(norm_products)
    data["summary"] = summary
    return data


def execute_live_demo_search(
    *,
    query: str,
    api_key: str,
    provider: str = "openai",
    model: str | None = DEFAULT_DEMO_MODEL,
    max_results: int = 5,
    max_candidates: int = 30,
    max_rounds: int = 3,
    timeout_s: float = 9.0,
    reference_image: ReferenceImage | None = None,
    enable_vision_rerank: bool = True,
    enforce_ssrf: bool = True,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run live Stage 1->4 search + official CLI verification and build UI-ready JSON payload.

    Strictly passes per-request `api_key` directly to the provider instance without touching `os.environ`.
    """
    clean_provider, clean_model = validate_provider_and_model(
        provider, model, strict_model=False
    )
    clean_key = validate_api_key(api_key, provider_name=clean_provider)
    budget = BudgetConfig(
        max_results=max(1, min(10, int(max_results))),
        max_candidates=max(5, min(40, int(max_candidates))),
        max_discovery_rounds=max(1, min(3, int(max_rounds))),
        per_site_timeout_s=max(3.0, min(20.0, float(timeout_s))),
    )
    active_provider = (
        OpenAIWebSearchProvider(clean_key, model=clean_model)
        if clean_provider == "openai"
        else get_discovery_provider(clean_provider, api_key=clean_key, model=clean_model)
    )
    fetcher = LiveHttpFetcher(timeout_s=budget.per_site_timeout_s, enforce_ssrf=enforce_ssrf)
    t0 = time.monotonic()
    output = run_live_search(
        query=(query or "").strip(),
        provider_name=clean_provider,
        api_key=clean_key,
        budget=budget,
        out_dir=None,
        provider=active_provider,
        fetcher=fetcher,
        reference_image=reference_image,
        enable_vision_rerank=bool(enable_vision_rerank and clean_provider == "openai"),
        enforce_ssrf=enforce_ssrf,
        progress_callback=progress_callback,
    )
    elapsed_s = round(time.monotonic() - t0, 2)

    ledger_dict = output.ledger.to_dict()
    cli_passed, cli_rc, per_item_cli = _official_cli_verify_records(output.records)
    cand_by_item = {
        c["item_code"]: c
        for c in ledger_dict["candidates"]
        if c.get("outcome") == "accepted" and c.get("item_code")
    }
    match_reasons = ledger_dict.get("match_reasons") or {}
    cards = [
        _summarize_product_card(
            rec,
            completeness_source=(cand_by_item.get(rec["item_code"]) or {}).get("completeness_source"),
            snapshot_sha256=(cand_by_item.get(rec["item_code"]) or {}).get("snapshot_sha256"),
            cli_status=per_item_cli.get(rec["item_code"], "passed" if cli_passed else "rejected"),
            match_reason=match_reasons.get(rec["item_code"]),
        )
        for rec in output.records
    ]
    discovered_urls_count = sum(
        len(r.get("new_candidate_urls") or []) for r in ledger_dict.get("rounds") or []
    )
    skipped_stores, search_errors = _split_ledger_entries(ledger_dict["candidates"])

    raw_result = _normalize_live_payload(
        {
            "mode": "live",
            "query": ledger_dict.get("query") or (query or "").strip(),
            "query_mode": ledger_dict.get("query_mode") or "text_semantic",
            "intent_summary": ledger_dict.get("intent_summary"),
            "rerank_mode": ledger_dict.get("rerank_mode"),
            "stage_timings": ledger_dict.get("stage_timings") or {},
            "provider": clean_provider,
            "model": clean_model,
            "generated_at": utc_now_iso(),
            "elapsed_s": elapsed_s,
            "budget": ledger_dict["budget"],
            "discovered_urls_count": discovered_urls_count,
            "official_cli_passed": cli_passed,
            "official_cli_returncode": cli_rc,
            "summary": ledger_dict["summary"],
            "products": cards,
            "skipped_stores": skipped_stores,
            "search_errors": search_errors,
            "rounds": ledger_dict["rounds"],
        }
    )
    sanitized_result, _ = _sanitize_cached_payload(
        raw_result,
        secrets_to_redact=(clean_key,),
        reference_image=reference_image,
    )
    return sanitized_result


def build_offline_fixtures_payload(fixtures_dir: Path = DEFAULT_FIXTURES_DIR) -> dict[str, Any]:
    """Evaluate all frozen CI fixtures deterministically for instant zero-cost UI replay."""
    t0 = time.monotonic()
    fixture_files = sorted(fixtures_dir.glob("*.json"))
    items: list[dict[str, Any]] = []
    accepted_records: list[dict[str, Any]] = []
    pending_cards: list[tuple[int, dict[str, Any], str | None, str]] = []

    for fp in fixture_files:
        raw = json.loads(fp.read_text(encoding="utf-8"))
        html_text = raw["html"]
        js_obj = raw.get("shopify_js")
        json_obj = raw.get("shopify_json")
        digest = compute_snapshot_sha256(
            html_text.encode("utf-8"),
            json.dumps(js_obj, sort_keys=True).encode("utf-8") if js_obj is not None else None,
            json.dumps(json_obj, sort_keys=True).encode("utf-8") if json_obj is not None else None,
        )
        now_ts = utc_now_iso()
        snap = SnapshotBundle(
            requested_url=raw["url"],
            final_url=raw.get("final_url") or raw["url"],
            http_status=int(raw.get("http_status", 200)),
            observed_at=now_ts,
            snapshot_sha256=digest,
            html_text=html_text,
            shopify_js=js_obj,
            shopify_js_url=raw.get("shopify_js_url"),
            shopify_json=json_obj,
            shopify_json_url=raw.get("shopify_json_url"),
        )
        entry = CandidateLedgerEntry(
            canonical_url=canonicalize_url(snap.final_url),
            original_url=snap.requested_url,
            http_status=snap.http_status,
            final_url=snap.final_url,
            snapshot_sha256=snap.snapshot_sha256,
            attempted_at=now_ts,
            observed_at=snap.observed_at,
        )
        record: dict[str, Any] | None = None
        module_attr: dict[str, str] = {}
        try:
            ir = parse_snapshot_to_ir(snap)
            entry.adapter = ir.adapter_name
            entry.completeness_source = ir.completeness_proof.independent_source
            entry.variant_count = len(ir.variants)
            entry.sold_out_variant_count = sum(
                1 for v in ir.variants if v.availability == "out_of_stock"
            )
            record = assemble_v6_response(ir)
            val = validate_v6_record(record)
            module_attr = val.module_attribution
            if val.passed:
                entry.outcome = "accepted"
                entry.item_code = record["item_code"]
            else:
                entry.outcome = "skipped"
                entry.skip_reason = "v6_validation_failed"
                entry.skip_detail = val.all_errors[0] if val.all_errors else "Validation failed"
                record = None
        except (CandidateSkipError, UngroundedFieldError) as exc:
            entry.outcome = "skipped"
            entry.skip_reason = (
                exc.reason if isinstance(exc, CandidateSkipError) else "ungrounded_ir_field"
            )
            entry.skip_detail = str(exc)

        expected_outcome = raw["expected_outcome"]
        expected_skip = raw.get("expected_skip_reason")
        matched = entry.outcome == expected_outcome and (
            expected_skip is None or entry.skip_reason == expected_skip
        )

        item_idx = len(items)
        display_label = FIXTURE_DISPLAY_LABELS.get(fp.stem, fp.stem.replace("_", " ").title())
        item_payload: dict[str, Any] = {
            "id": fp.stem,
            "display_label": display_label,
            "fixture": fp.name,
            "name": raw.get("name") or fp.stem,
            "url": snap.final_url,
            "expected_outcome": expected_outcome,
            "expected_skip_reason": expected_skip,
            "actual_outcome": entry.outcome,
            "actual_skip_reason": entry.skip_reason,
            "actual_skip_detail": entry.skip_detail,
            "matched": matched,
            "module_attribution": module_attr,
            "product": None,
            "skip_entry": None,
        }
        if record is not None:
            accepted_records.append(record)
            pending_cards.append((item_idx, record, entry.completeness_source, snap.snapshot_sha256))
        else:
            stores, _ = _split_ledger_entries(
                [
                    {
                        "canonical_url": entry.canonical_url,
                        "original_url": entry.original_url,
                        "http_status": entry.http_status,
                        "outcome": "skipped",
                        "skip_reason": entry.skip_reason,
                        "skip_detail": entry.skip_detail,
                        "attempted_at": entry.attempted_at,
                    }
                ]
            )
            skip_obj = stores[0]
            skip_obj["fixture"] = fp.name
            item_payload["skip_entry"] = skip_obj
        items.append(item_payload)

    cli_passed, cli_rc, per_item_cli = _official_cli_verify_records(accepted_records)
    for item_idx, rec, comp_src, sha in pending_cards:
        items[item_idx]["product"] = _summarize_product_card(
            rec,
            completeness_source=comp_src,
            snapshot_sha256=sha,
            cli_status=per_item_cli.get(rec["item_code"], "passed" if cli_passed else "rejected"),
        )

    elapsed_s = round(time.monotonic() - t0, 3)
    return {
        "mode": "offline_fixtures",
        "elapsed_s": elapsed_s,
        "official_cli_passed": cli_passed,
        "official_cli_returncode": cli_rc,
        "total_fixtures": len(items),
        "matched_count": sum(1 for i in items if i["matched"]),
        "accepted_count": sum(1 for i in items if i["actual_outcome"] == "accepted"),
        "skipped_count": sum(1 for i in items if i["actual_outcome"] == "skipped"),
        "fixtures": items,
    }


class DemoState:
    """Thread-safe in-memory state for the demo HTTP server (local or public BYOK mode)."""

    def __init__(
        self,
        *,
        use_magpie_oai: bool = False,
        sample_dir: Path | None = None,
        fixtures_dir: Path = DEFAULT_FIXTURES_DIR,
        model: str = DEFAULT_DEMO_MODEL,
        public_byok: bool = False,
        cors_origins: tuple[str, ...] | list[str] | None = None,
        trust_proxy: bool = False,
        max_concurrency: int | None = None,
        rate_limit_max: int = 10,
        rate_limit_window_s: float = 600.0,
        recorded_runs_path: Path | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.public_byok = bool(public_byok)
        self._use_magpie_oai = False if self.public_byok else bool(use_magpie_oai)
        self.sample_dir = None if self.public_byok else sample_dir
        self.fixtures_dir = fixtures_dir
        self.recorded_runs_path = recorded_runs_path
        self.model = model if model in ALLOWED_DEMO_MODELS else DEFAULT_DEMO_MODEL
        self.csrf_token = secrets.token_urlsafe(24)
        self.cors_origins: frozenset[str] = frozenset(
            norm
            for raw in (cors_origins or ())
            if (norm := _normalize_cors_origin(raw)) is not None
        )
        self.trust_proxy = bool(trust_proxy)
        self._latest_live: dict[str, Any] | None = (
            None if self.public_byok else self._load_cached_live()
        )
        self._fixtures_cache: dict[str, Any] | None = None
        self._jobs: dict[str, dict[str, Any]] = {}
        self._job_order: list[str] = []
        default_conc = 3 if self.public_byok else 2
        self._max_active_searches = max(
            1, int(max_concurrency if max_concurrency is not None else default_conc)
        )
        self._concurrency_sem = threading.BoundedSemaphore(self._max_active_searches)
        self._active_searches = 0
        self._rate_limit_max = max(1, int(rate_limit_max))
        self._rate_limit_window_s = max(1.0, float(rate_limit_window_s))
        self._rate_buckets: dict[str, deque[float]] = {}
        self._thread_local = threading.local()

    def _sample_file(self) -> Path | None:
        if self.public_byok or self.sample_dir is None:
            return None
        return self.sample_dir / "latest_live.json"

    def _load_cached_live(self) -> dict[str, Any] | None:
        fp = self._sample_file()
        if fp is None or not fp.is_file():
            return None
        try:
            raw_data = json.loads(fp.read_text(encoding="utf-8"))
            if not isinstance(raw_data, dict):
                return None
            known = _collect_known_secrets(use_magpie_oai=self._use_magpie_oai)
            sanitized_raw, raw_changed = _sanitize_cached_payload(raw_data, secrets_to_redact=known)
            normalized = _normalize_live_payload(sanitized_raw)
            normalized, norm_changed = _sanitize_cached_payload(normalized, secrets_to_redact=known)
            if raw_changed or norm_changed:
                normalized.pop("skip_ledger", None)
                try:
                    fp.write_text(json.dumps(normalized, indent=2), encoding="utf-8")
                except OSError:
                    pass
            return normalized
        except (OSError, ValueError):
            return None

    def get_health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "mode": "public-byok" if self.public_byok else "local",
            "providers": sorted(ALLOWED_PROVIDERS),
        }

    def get_status(self) -> dict[str, Any]:
        if self.public_byok:
            return {
                "ok": True,
                "mode": "public-byok",
                "provider": "openai",
                "providers": sorted(ALLOWED_PROVIDERS),
                "models": {p: sorted(ms) for p, ms in ALLOWED_PROVIDER_MODELS.items()},
                "model": self.model,
                "live_search_ready": False,
                "key_source": "byok_header",
                "default_budget": {
                    "max_results": PUBLIC_BYOK_MAX_RESULTS,
                    "max_candidates": 30,
                    "max_rounds": 3,
                    "timeout_s": 9.0,
                },
                "has_cached_live": False,
            }
        key, source = resolve_openai_key_in_memory(use_magpie_oai=self._use_magpie_oai)
        return {
            "ok": True,
            "mode": "local",
            "provider": "openai",
            "providers": sorted(ALLOWED_PROVIDERS),
            "models": {p: sorted(ms) for p, ms in ALLOWED_PROVIDER_MODELS.items()},
            "model": self.model,
            "live_search_ready": bool(key),
            "key_source": source,
            "default_budget": {
                "max_results": 5,
                "max_candidates": 30,
                "max_rounds": 3,
                "timeout_s": 9.0,
            },
            "has_cached_live": self._latest_live is not None,
        }

    def get_recorded_runs(self) -> dict[str, Any]:
        raw_text: str | None = None
        if self.recorded_runs_path is not None and self.recorded_runs_path.is_file():
            try:
                raw_text = self.recorded_runs_path.read_text(encoding="utf-8")
            except OSError:
                raw_text = None
        if raw_text is None:
            raw_text = read_packaged_doc_text("recorded-runs.json")
        if raw_text is None and self.recorded_runs_path is None:
            repo_docs = resolve_verified_repo_docs_dir(__file__)
            if repo_docs is not None:
                candidate = repo_docs / "recorded-runs.json"
                if candidate.is_file():
                    try:
                        raw_text = candidate.read_text(encoding="utf-8")
                    except OSError:
                        raw_text = None
        if raw_text is None:
            return {"runs": []}
        try:
            data = json.loads(raw_text)
            return data if isinstance(data, dict) else {"runs": []}
        except ValueError:
            return {"runs": []}

    def get_latest_live(self) -> dict[str, Any] | None:
        if self.public_byok:
            return None
        with self._lock:
            if self._latest_live is None:
                return None
            known = _collect_known_secrets(use_magpie_oai=self._use_magpie_oai)
            sanitized, changed = _sanitize_cached_payload(
                self._latest_live, secrets_to_redact=known
            )
            if changed:
                sanitized.pop("skip_ledger", None)
                self._latest_live = sanitized
                fp = self._sample_file()
                if fp is not None:
                    try:
                        fp.write_text(json.dumps(sanitized, indent=2), encoding="utf-8")
                    except OSError:
                        pass
            return self._latest_live

    def get_fixtures(self) -> dict[str, Any]:
        with self._lock:
            if self._fixtures_cache is None:
                self._fixtures_cache = build_offline_fixtures_payload(self.fixtures_dir)
            return self._fixtures_cache

    def check_rate_limit(self, client_ip: str) -> None:
        """Enforce sliding-window per-IP rate limit in public BYOK mode."""
        if not self.public_byok:
            return
        ip_key = (client_ip or "unknown").strip() or "unknown"
        now = time.monotonic()
        cutoff = now - self._rate_limit_window_s
        with self._lock:
            bucket = self._rate_buckets.get(ip_key)
            if bucket is None:
                if len(self._rate_buckets) >= 4096:
                    expired = [
                        k for k, dq in self._rate_buckets.items() if not dq or dq[-1] < cutoff
                    ]
                    for k in expired:
                        self._rate_buckets.pop(k, None)
                    if len(self._rate_buckets) >= 4096:
                        oldest_k = min(
                            self._rate_buckets,
                            key=lambda k: self._rate_buckets[k][-1]
                            if self._rate_buckets[k]
                            else 0.0,
                        )
                        self._rate_buckets.pop(oldest_k, None)
                bucket = deque()
                self._rate_buckets[ip_key] = bucket
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self._rate_limit_max:
                retry_after = max(1, int(self._rate_limit_window_s - (now - bucket[0])) + 1)
                raise RateLimitError(
                    f"Rate limit exceeded ({self._rate_limit_max} searches per {int(self._rate_limit_window_s)}s). Please try again later.",
                    retry_after_s=retry_after,
                )
            bucket.append(now)

    def _acquire_search_slot(self) -> None:
        if not self._concurrency_sem.acquire(blocking=False):
            raise SearchBusyError(
                "Too many live searches are currently running; please wait a moment and try again."
            )
        with self._lock:
            self._active_searches += 1

    def _release_search_slot(self) -> None:
        with self._lock:
            self._active_searches = max(0, self._active_searches - 1)
        try:
            self._concurrency_sem.release()
        except ValueError:
            pass

    def _resolve_request_credentials(
        self,
        *,
        provider: str,
        model: str | None,
        api_key: str | None,
    ) -> tuple[str, str, str]:
        """Resolve `(clean_provider, clean_model, clean_api_key)` without cross-request env pollution."""
        clean_provider, clean_model = validate_provider_and_model(
            provider,
            model if model is not None else (self.model if provider == "openai" else None),
            strict_model=self.public_byok,
        )
        if self.public_byok:
            if not api_key or not api_key.strip():
                raise ValueError(
                    "Missing X-Provider-Api-Key header. Public BYOK mode requires your own provider API key per request."
                )
            clean_key = validate_api_key(api_key, provider_name=clean_provider)
            return clean_provider, clean_model, clean_key

        if api_key is not None and api_key.strip():
            clean_key = validate_api_key(api_key, provider_name=clean_provider)
            return clean_provider, clean_model, clean_key

        if clean_provider == "openai":
            key, source = resolve_openai_key_in_memory(use_magpie_oai=self._use_magpie_oai)
            if source == "invalid":
                raise ValueError(
                    "Configured OpenAI API key contains invalid control characters or newlines."
                )
            if not key:
                raise ValueError(
                    "Live search requires OPENAI_API_KEY in the environment (or start demo with --magpie-oai)."
                )
            return clean_provider, clean_model, key
        if clean_provider == "gemini":
            raw_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
            if not raw_key.strip():
                raise ValueError(
                    "Live search with Gemini requires GEMINI_API_KEY or X-Provider-Api-Key."
                )
            return clean_provider, clean_model, validate_api_key(raw_key, provider_name="gemini")
        raw_key = os.environ.get("ANTHROPIC_API_KEY") or ""
        if not raw_key.strip():
            raise ValueError(
                "Live search with Anthropic requires ANTHROPIC_API_KEY or X-Provider-Api-Key."
            )
        return clean_provider, clean_model, validate_api_key(raw_key, provider_name="anthropic")

    def _evict_completed_jobs_locked(self) -> None:
        """Keep at most 20 historical jobs by evicting ONLY completed/failed jobs, never running ones."""
        while len(self._job_order) > 20:
            evict_idx = None
            for idx, jid in enumerate(self._job_order):
                st = self._jobs.get(jid)
                if st is None or st.get("status") != "running":
                    evict_idx = idx
                    break
            if evict_idx is None:
                break
            old_id = self._job_order.pop(evict_idx)
            self._jobs.pop(old_id, None)

    @staticmethod
    def _job_key_digest(job_id: str, api_key: str) -> str:
        return hashlib.sha256(f"{job_id}:{api_key}".encode("utf-8")).hexdigest()

    def run_live(
        self,
        *,
        query: str,
        provider: str = "openai",
        model: str | None = None,
        api_key: str | None = None,
        max_results: int = 5,
        max_candidates: int = 30,
        max_rounds: int = 3,
        timeout_s: float = 9.0,
        reference_image: ReferenceImage | None = None,
        enable_vision_rerank: bool = True,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        client_ip: str | None = None,
    ) -> dict[str, Any]:
        clean_provider, clean_model, key = self._resolve_request_credentials(
            provider=provider, model=model, api_key=api_key
        )
        if self.public_byok:
            if max_results < 1 or max_results > PUBLIC_BYOK_MAX_RESULTS:
                raise ValueError(
                    f"limit/max_results must be between 1 and {PUBLIC_BYOK_MAX_RESULTS} in public BYOK mode."
                )
            max_candidates = min(30, max(5, int(max_candidates)))
            max_rounds = min(3, max(1, int(max_rounds)))
            timeout_s = min(12.0, max(3.0, float(timeout_s)))
            if reference_image is not None:
                raise ValueError("Reference image upload is disabled in public BYOK mode.")
        already_held = bool(getattr(self._thread_local, "holds_slot", False))
        if not already_held:
            if client_ip is not None:
                self.check_rate_limit(client_ip)
            self._acquire_search_slot()
        try:
            result = execute_live_demo_search(
                query=query,
                api_key=key,
                provider=clean_provider,
                model=clean_model,
                max_results=max_results,
                max_candidates=max_candidates,
                max_rounds=max_rounds,
                timeout_s=timeout_s,
                reference_image=reference_image,
                enable_vision_rerank=enable_vision_rerank,
                enforce_ssrf=True,
                progress_callback=progress_callback,
            )
            if not self.public_byok:
                with self._lock:
                    self._latest_live = result
                    fp = self._sample_file()
                    if fp is not None:
                        fp.parent.mkdir(parents=True, exist_ok=True)
                        fp.write_text(json.dumps(result, indent=2), encoding="utf-8")
            return result
        finally:
            if not already_held:
                self._release_search_slot()

    def start_live_job(
        self,
        *,
        query: str,
        provider: str = "openai",
        model: str | None = None,
        api_key: str | None = None,
        max_results: int = 5,
        max_candidates: int = 30,
        max_rounds: int = 3,
        timeout_s: float = 9.0,
        reference_image: ReferenceImage | None = None,
        enable_vision_rerank: bool = True,
        client_ip: str | None = None,
    ) -> dict[str, Any]:
        clean_provider, clean_model, key = self._resolve_request_credentials(
            provider=provider, model=model, api_key=api_key
        )
        if self.public_byok:
            if max_results < 1 or max_results > PUBLIC_BYOK_MAX_RESULTS:
                raise ValueError(
                    f"limit/max_results must be between 1 and {PUBLIC_BYOK_MAX_RESULTS} in public BYOK mode."
                )
            max_candidates = min(30, max(5, int(max_candidates)))
            max_rounds = min(3, max(1, int(max_rounds)))
            timeout_s = min(12.0, max(3.0, float(timeout_s)))
            if reference_image is not None:
                raise ValueError("Reference image upload is disabled in public BYOK mode.")
        if client_ip is not None:
            self.check_rate_limit(client_ip)

        self._acquire_search_slot()
        job_id = secrets.token_hex(12)
        started_mono = time.monotonic()
        max_cap = PUBLIC_BYOK_MAX_RESULTS if self.public_byok else 10
        target_clamped = max(1, min(max_cap, int(max_results)))
        job_state: dict[str, Any] = {
            "job_id": job_id,
            "status": "running",
            "stage": "intent",
            "message": (
                "Analyzing reference photo…"
                if reference_image is not None
                else "Understanding intent & starting search…"
            ),
            "accepted_so_far": 0,
            "target_results": target_clamped,
            "elapsed_s": 0.0,
            "result": None,
            "error": None,
            "_started_mono": started_mono,
            "_key_digest": self._job_key_digest(job_id, key) if self.public_byok else None,
        }
        with self._lock:
            self._jobs[job_id] = job_state
            self._job_order.append(job_id)
            self._evict_completed_jobs_locked()

        def _on_progress(ev: dict[str, Any]) -> None:
            with self._lock:
                st = self._jobs.get(job_id)
                if st is None or st["status"] != "running":
                    return
                if ev.get("stage"):
                    st["stage"] = str(ev["stage"])
                if ev.get("message"):
                    st["message"] = str(ev["message"])
                if isinstance(ev.get("accepted"), int):
                    st["accepted_so_far"] = ev["accepted"]
                st["elapsed_s"] = round(time.monotonic() - started_mono, 1)

        def _worker() -> None:
            self._thread_local.holds_slot = True
            try:
                run_kwargs: dict[str, Any] = {
                    "query": query,
                    "max_results": target_clamped,
                    "max_candidates": max_candidates,
                    "max_rounds": max_rounds,
                    "timeout_s": timeout_s,
                    "reference_image": reference_image,
                    "enable_vision_rerank": enable_vision_rerank,
                    "progress_callback": _on_progress,
                }
                if (
                    self.public_byok
                    or provider != "openai"
                    or api_key is not None
                    or model is not None
                ):
                    run_kwargs["provider"] = clean_provider
                    run_kwargs["model"] = clean_model
                    run_kwargs["api_key"] = key
                res = self.run_live(**run_kwargs)
                with self._lock:
                    st = self._jobs.get(job_id)
                    if st is not None:
                        st["status"] = "done"
                        st["stage"] = "done"
                        st["message"] = "Completed"
                        st["accepted_so_far"] = len(res.get("products") or [])
                        st["elapsed_s"] = round(time.monotonic() - started_mono, 2)
                        st["result"] = res
            except (ValueError, ProviderNotConfiguredError) as exc:
                secrets_bag = (
                    (key,)
                    if self.public_byok
                    else (*_collect_known_secrets(use_magpie_oai=self._use_magpie_oai), key)
                )
                safe_msg = _sanitize_error_text(
                    scrub_reference_image_text(
                        sanitize_error_detail(exc, secrets=secrets_bag),
                        reference_image=reference_image,
                    ),
                    secrets_to_redact=secrets_bag,
                )
                with self._lock:
                    st = self._jobs.get(job_id)
                    if st is not None:
                        st["status"] = "failed"
                        st["stage"] = "failed"
                        st["elapsed_s"] = round(time.monotonic() - started_mono, 2)
                        st["error"] = safe_msg
            except Exception:  # noqa: BLE001
                with self._lock:
                    st = self._jobs.get(job_id)
                    if st is not None:
                        st["status"] = "failed"
                        st["stage"] = "failed"
                        st["elapsed_s"] = round(time.monotonic() - started_mono, 2)
                        st["error"] = "Live search failed due to an internal server error."
            finally:
                self._thread_local.holds_slot = False
                self._release_search_slot()

        try:
            threading.Thread(target=_worker, daemon=True).start()
        except Exception:
            self._release_search_slot()
            with self._lock:
                self._jobs.pop(job_id, None)
                if job_id in self._job_order:
                    self._job_order.remove(job_id)
            raise
        return self.get_job(job_id, api_key=key if self.public_byok else None) or {
            "job_id": job_id,
            "status": "running",
        }

    def get_job(self, job_id: str, *, api_key: str | None = None) -> dict[str, Any] | None:
        with self._lock:
            st = self._jobs.get(job_id)
            if st is None:
                return None
            if self.public_byok:
                expected_digest = st.get("_key_digest")
                if not expected_digest or not api_key:
                    return None
                provided_digest = self._job_key_digest(job_id, api_key.strip())
                if not secrets.compare_digest(provided_digest, expected_digest):
                    return None
            out = {k: v for k, v in st.items() if not k.startswith("_")}
            if out["status"] == "running":
                out["elapsed_s"] = round(time.monotonic() - st["_started_mono"], 1)
            return out
