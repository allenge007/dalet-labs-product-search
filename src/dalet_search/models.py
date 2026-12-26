"""Core shared data models, errors, budget configuration, and Run & Skip Ledger."""

from __future__ import annotations

import base64
import binascii
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import re
from typing import Any, Iterable


MAX_REFERENCE_IMAGE_BYTES = 4 * 1024 * 1024  # 4 MB max user upload (memory only)
MAX_RERANK_IMAGE_BYTES = 1_500_000  # 1.5 MB max merchant hero image for visual rerank
ALLOWED_IMAGE_MIME_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})


def detect_image_mime(data: bytes) -> str | None:
    """Verify real image magic bytes (JPEG, PNG, WEBP); never trust file extensions alone."""
    if not isinstance(data, (bytes, bytearray)) or len(data) < 12:
        return None
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


@dataclass(frozen=True)
class ReferenceImage:
    """In-memory validated reference image (NEVER persisted to disk, logs, or cache JSON)."""

    data: bytes
    mime_type: str

    def to_data_url(self) -> str:
        encoded = base64.b64encode(self.data).decode("ascii")
        return f"data:{self.mime_type};base64,{encoded}"


def validate_reference_image(
    data: bytes,
    *,
    max_bytes: int = MAX_REFERENCE_IMAGE_BYTES,
) -> ReferenceImage:
    """Validate raw image bytes for size <= max_bytes and real JPEG/PNG/WEBP magic bytes."""
    if not isinstance(data, (bytes, bytearray)) or len(data) == 0:
        raise ValueError("Reference image is empty.")
    if len(data) > max_bytes:
        raise ValueError(
            f"Reference image exceeds maximum size ({max_bytes // (1024 * 1024)} MB limit)."
        )
    mime = detect_image_mime(bytes(data))
    if mime not in ALLOWED_IMAGE_MIME_TYPES:
        raise ValueError("Unsupported image format; only JPEG, PNG, and WEBP images are allowed.")
    return ReferenceImage(data=bytes(data), mime_type=mime)


def decode_reference_image_base64(
    raw_b64: str,
    *,
    max_bytes: int = MAX_REFERENCE_IMAGE_BYTES,
) -> ReferenceImage:
    """Decode and validate a base64 or data-URL image strictly in memory."""
    if not isinstance(raw_b64, str) or not raw_b64.strip():
        raise ValueError("Reference image payload is empty.")
    payload = raw_b64.strip()
    if payload.startswith("data:"):
        comma = payload.find(",")
        if comma == -1 or ";base64" not in payload[:comma].lower():
            raise ValueError("Invalid image data URL encoding.")
        payload = payload[comma + 1 :].strip()
    # Reject oversized base64 before decoding to bound memory usage.
    max_encoded = ((max_bytes + 2) // 3) * 4 + 64
    if len(payload) > max_encoded:
        raise ValueError(
            f"Reference image exceeds maximum size ({max_bytes // (1024 * 1024)} MB limit)."
        )
    try:
        raw_bytes = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Malformed base64 image payload.") from exc
    return validate_reference_image(raw_bytes, max_bytes=max_bytes)


@dataclass(frozen=True)
class IntentExpansionResult:
    """Result of semantic intent expansion or image-to-query description extraction."""

    intent_summary: str
    sub_queries: list[str]
    query_mode: str  # "text_semantic" | "text_fallback" | "image_description_search"
    used_fallback: bool = False
    fallback_reason: str | None = None
    elapsed_s: float = 0.0


@dataclass(frozen=True)
class RerankResult:
    """Zero-pollution reranking output (ordered item codes + display-only match reasons)."""

    ordered_item_codes: list[str]
    match_reasons: dict[str, str]
    rerank_mode: str  # "vision" | "text_fallback" | "heuristic_fallback"
    rerank_elapsed_s: float
    images_fetched: int = 0
    fallback_reason: str | None = None


_DATA_IMAGE_URI_RE = re.compile(r"(?i)data:image/[a-z0-9.+-]+;base64,[A-Za-z0-9+/=\s]+")
_IMAGE_B64_SIG_RE = re.compile(r"(?:iVBORw0KGgo|/9j/|UklGR[A-Za-z0-9+/]{6}XRUJQ)[A-Za-z0-9+/=]{16,}")
_LONG_B64_BLOB_RE = re.compile(r"[A-Za-z0-9+/]{120,}={0,2}")


def has_unpaired_surrogates(text: str) -> bool:
    """Return True if text contains UTF-16 surrogate code points (0xD800..0xDFFF)."""
    return any(0xD800 <= ord(ch) <= 0xDFFF for ch in text)


def sanitize_display_text(text: Any) -> str | None:
    """Reject or normalize invalid Unicode surrogates in LLM-generated display strings."""
    if not isinstance(text, str):
        return None
    if has_unpaired_surrogates(text):
        return None
    cleaned = " ".join(text.strip().split())
    return cleaned or None


def contains_image_data_blob(
    text: str,
    *,
    reference_image: ReferenceImage | None = None,
) -> bool:
    """Detect echoed data:image/... URIs, base64 image signatures, or exact/wrapped reference payloads."""
    if not isinstance(text, str) or not text:
        return False
    compact = re.sub(r"\s+", "", text)
    if (
        _DATA_IMAGE_URI_RE.search(text)
        or _DATA_IMAGE_URI_RE.search(compact)
        or _IMAGE_B64_SIG_RE.search(text)
        or _IMAGE_B64_SIG_RE.search(compact)
    ):
        return True
    if reference_image is not None:
        raw_b64 = base64.b64encode(reference_image.data).decode("ascii")
        if raw_b64 and (raw_b64 in text or raw_b64 in compact):
            return True
        if len(raw_b64) >= 32 and (raw_b64[:32] in text or raw_b64[:32] in compact):
            return True
    return False


def scrub_reference_image_text(
    text: str,
    *,
    reference_image: ReferenceImage | None = None,
) -> str:
    """Scrub echoed reference image data URLs or contiguous/wrapped base64 blobs from diagnostic/display text."""
    if not isinstance(text, str) or not text:
        return ""
    cleaned = text
    if reference_image is not None:
        data_url = reference_image.to_data_url()
        raw_b64 = base64.b64encode(reference_image.data).decode("ascii")
        if data_url:
            cleaned = cleaned.replace(data_url, "[REDACTED_IMAGE]")
        if raw_b64:
            cleaned = cleaned.replace(raw_b64, "[REDACTED_IMAGE]")
    cleaned = _DATA_IMAGE_URI_RE.sub("[REDACTED_IMAGE]", cleaned)
    cleaned = _IMAGE_B64_SIG_RE.sub("[REDACTED_IMAGE]", cleaned)
    if reference_image is not None:
        cleaned = _LONG_B64_BLOB_RE.sub("[REDACTED_IMAGE]", cleaned)
    if contains_image_data_blob(cleaned, reference_image=reference_image):
        return "[REDACTED_IMAGE]"
    return cleaned


_HEADER_SECRET_PATTERNS = (
    re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s,'\"\\]+"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"(?i)((?:x-api-key|x-goog-api-key|api[_-]?key)\s*[:=]\s*)[^\s,'\"\\]+"),
    re.compile(r"(?i)(illegal header value\s+)b?['\"].*?['\"]"),
)


def validate_api_key(key: str, *, provider_name: str = "provider") -> str:
    """Validate that an API key is non-empty and free of control characters/newlines.

    Raises ValueError with a safe message that NEVER includes the key value.
    """
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f"Configured {provider_name} API key is empty.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in key):
        raise ValueError(
            f"Configured {provider_name} API key contains invalid control characters or newlines."
        )
    return key.strip()


def sanitize_error_detail(exc: Exception, *, secrets: Iterable[str] = ()) -> str:
    """Return a safe, redacted error summary that never leaks API keys or raw auth headers."""
    exc_name = type(exc).__name__
    # Never echo raw httpx LocalProtocolError/ProtocolError text (it can embed rejected header bytes).
    if exc_name in {"LocalProtocolError", "ProtocolError"}:
        return f"{exc_name}: invalid HTTP request or header formatting"
    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    if exc_name == "HTTPStatusError" and isinstance(status_code, int):
        return f"HTTPStatusError: upstream returned HTTP {status_code}"

    msg = str(exc) or exc_name
    for raw_secret in secrets:
        if not raw_secret:
            continue
        # Redact both the full value and any individual lines/tokens if the secret was malformed.
        tokens = [raw_secret, raw_secret.strip()]
        tokens.extend(part.strip() for part in re.split(r"[\r\n\x00]+", raw_secret) if len(part.strip()) >= 6)
        for tok in sorted(set(t for t in tokens if t), key=len, reverse=True):
            msg = msg.replace(tok, "[REDACTED]")

    for pat in _HEADER_SECRET_PATTERNS:
        msg = pat.sub(r"\1[REDACTED]", msg)

    return f"{exc_name}: {msg}" if not msg.startswith(exc_name) else msg


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted with millisecond precision and trailing Z."""
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z"


class DaletSearchError(Exception):
    """Base error for dalet_search."""


class ProviderNotConfiguredError(DaletSearchError):
    """Raised when no live web search provider API key is configured."""


class DiscoverySearchNotExecutedError(DaletSearchError):
    """Raised when a live discovery provider returned text without running web search."""

    def __init__(self, provider: str, detail: str, http_status: int | None = None) -> None:
        super().__init__(f"{provider}: {detail}")
        self.provider = provider
        self.detail = detail
        self.http_status = http_status


class CandidateSkipError(DaletSearchError):
    """Raised when a candidate product fails a hard contract or verification gate."""

    def __init__(self, reason: str, detail: str, http_status: int | None = None) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail
        self.http_status = http_status


class UngroundedFieldError(DaletSearchError):
    """Raised when an IR field lacks a valid EvidencePointer bound to the snapshot."""

    def __init__(self, field_path: str, detail: str) -> None:
        super().__init__(f"Ungrounded field {field_path}: {detail}")
        self.field_path = field_path
        self.detail = detail


@dataclass(frozen=True)
class BudgetConfig:
    """Hard runtime budget guards for discovery and acquisition."""

    max_results: int = 5
    max_candidates: int = 30
    max_discovery_rounds: int = 3
    per_site_timeout_s: float = 9.0

    def __post_init__(self) -> None:
        if self.max_results < 1:
            raise ValueError("max_results must be >= 1")
        if self.max_candidates < 1:
            raise ValueError("max_candidates must be >= 1")
        if self.max_discovery_rounds < 1:
            raise ValueError("max_discovery_rounds must be >= 1")
        if self.per_site_timeout_s <= 0:
            raise ValueError("per_site_timeout_s must be > 0")


@dataclass(frozen=True)
class SearchHit:
    """One live web search hit returned by a DiscoveryProvider."""

    url: str
    title: str
    snippet: str
    rank: int
    sub_query: str
    provider: str


@dataclass
class RankedCandidate:
    """Canonicalized, deduplicated discovery candidate with RRF ranking provenance."""

    canonical_url: str
    original_url: str
    rrf_score: float
    sub_queries: list[str] = field(default_factory=list)
    original_ranks: dict[str, int] = field(default_factory=dict)
    titles: list[str] = field(default_factory=list)
    snippets: list[str] = field(default_factory=list)


@dataclass
class DiscoveryRoundLog:
    """Ledger entry for a single live discovery round."""

    round_index: int
    sub_queries: list[str]
    raw_hit_count: int
    new_candidate_urls: list[str]
    filtered_urls: list[dict[str, str]] = field(default_factory=list)


@dataclass
class CandidateLedgerEntry:
    """Per-candidate execution and skip audit record."""

    canonical_url: str
    original_url: str
    sub_queries: list[str] = field(default_factory=list)
    original_ranks: dict[str, int] = field(default_factory=dict)
    rrf_score: float = 0.0
    http_status: int | None = None
    final_url: str | None = None
    snapshot_sha256: str | None = None
    attempted_at: str | None = None
    observed_at: str | None = None
    adapter: str | None = None
    completeness_source: str | None = None
    variant_count: int | None = None
    sold_out_variant_count: int | None = None
    outcome: str = "pending"  # "accepted" | "skipped"
    skip_reason: str | None = None
    skip_detail: str | None = None
    validation_errors: list[str] = field(default_factory=list)
    item_code: str | None = None


_NON_EVALUATED_SKIP_REASONS = frozenset(
    {
        "budget_exhausted",
        "domain_short_circuited",
        "duplicate_canonical_url",
        "discovery_subquery_error",
        "discovery_search_not_executed",
        "discovery_cancelled_early",
    }
)


@dataclass
class RunLedger:
    """Structured Run & Skip Ledger persisted to `run_ledger.json`."""

    mode: str  # "search" | "acquire-urls" | "eval-offline"
    query: str | None
    provider: str | None
    started_at: str
    finished_at: str | None = None
    budget: dict[str, Any] = field(default_factory=dict)
    query_mode: str = "text_semantic"
    intent_summary: str | None = None
    intent_expansion_fallback: str | None = None
    rerank_mode: str | None = None
    rerank_fallback_reason: str | None = None
    match_reasons: dict[str, str] = field(default_factory=dict)
    stage_timings: dict[str, float] = field(default_factory=dict)
    rounds: list[DiscoveryRoundLog] = field(default_factory=list)
    candidates: list[CandidateLedgerEntry] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        accepted = [c for c in self.candidates if c.outcome == "accepted"]
        evaluated = [
            c
            for c in self.candidates
            if c.outcome == "accepted"
            or (c.outcome == "skipped" and c.skip_reason not in _NON_EVALUATED_SKIP_REASONS)
        ]
        budget_skipped = [
            c for c in self.candidates if c.skip_reason == "budget_exhausted"
        ]
        discovery_errors = [
            c
            for c in self.candidates
            if c.skip_reason in {"discovery_subquery_error", "discovery_search_not_executed"}
        ]
        skipped_all = [c for c in self.candidates if c.outcome == "skipped"]
        skip_breakdown: dict[str, int] = {}
        for entry in skipped_all:
            key = entry.skip_reason or "unknown"
            skip_breakdown[key] = skip_breakdown.get(key, 0) + 1
        return {
            "mode": self.mode,
            "query": self.query,
            "provider": self.provider,
            "query_mode": self.query_mode,
            "intent_summary": self.intent_summary,
            "intent_expansion_fallback": self.intent_expansion_fallback,
            "rerank_mode": self.rerank_mode,
            "rerank_fallback_reason": self.rerank_fallback_reason,
            "match_reasons": dict(self.match_reasons),
            "stage_timings": dict(self.stage_timings),
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "budget": self.budget,
            "summary": {
                "total_candidates_evaluated": len(evaluated),
                "candidates_evaluated": len(evaluated),
                "candidates_skipped_budget": len(budget_skipped),
                "discovery_errors": len(discovery_errors),
                "total_ledger_entries": len(self.candidates),
                "accepted_count": len(accepted),
                "skipped_count": len(skipped_all),
                "skip_reasons": skip_breakdown,
            },
            "rounds": [asdict(r) for r in self.rounds],
            "candidates": [asdict(c) for c in self.candidates],
        }
