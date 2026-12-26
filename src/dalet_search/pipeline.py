"""Stage 4 — End-to-End Orchestrator for Live Search, Live URL Acquisition, and Offline CI Eval."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
import inspect
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable
from urllib.parse import urlparse

import httpx

from dalet_search.acquisition.http import (
    LiveHttpFetcher,
    SnapshotBundle,
    compute_snapshot_sha256,
)
from dalet_search.acquisition.parsers import parse_snapshot_to_ir
from dalet_search.discovery.fusion import get_discovery_provider, reciprocal_rank_fusion
from dalet_search.discovery.query import canonicalize_url, expand_us_shopping_queries
from dalet_search.providers import (
    DEFAULT_OPENAI_SEARCH_MODEL,
    DiscoveryProvider,
    expand_semantic_intent_openai,
)
from dalet_search.models import (
    BudgetConfig,
    CandidateLedgerEntry,
    CandidateSkipError,
    DiscoveryRoundLog,
    DiscoverySearchNotExecutedError,
    IntentExpansionResult,
    RankedCandidate,
    ReferenceImage,
    RunLedger,
    SearchHit,
    UngroundedFieldError,
    contains_image_data_blob,
    sanitize_error_detail,
    scrub_reference_image_text,
    utc_now_iso,
)
from dalet_search.rerank import rerank_verified_products
from dalet_search.contract.v6_assembler import assemble_v6_response
from dalet_search.contract.validation import validate_v6_record


@dataclass
class PipelineOutput:
    """Complete output of a live search or acquire-urls run."""

    records: list[dict[str, Any]]
    ledger: RunLedger
    product_files: list[Path]


def _accepts_kwarg(fn: Any, kwarg_name: str) -> bool:
    """Return True if callable `fn` explicitly accepts keyword argument `kwarg_name` or **kwargs."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == kwarg_name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _evaluate_candidate(
    candidate: RankedCandidate,
    fetcher: LiveHttpFetcher,
    *,
    cancel_event: threading.Event | None = None,
) -> tuple[dict[str, Any] | None, CandidateLedgerEntry]:
    entry = CandidateLedgerEntry(
        canonical_url=candidate.canonical_url,
        original_url=candidate.original_url,
        sub_queries=list(candidate.sub_queries),
        original_ranks=dict(candidate.original_ranks),
        rrf_score=round(candidate.rrf_score, 6),
        attempted_at=utc_now_iso(),
    )

    if cancel_event is not None and cancel_event.is_set():
        entry.outcome = "skipped"
        entry.skip_reason = "cancelled_grace_expired"
        entry.skip_detail = "Cancelled after grace window expired."
        return None, entry

    try:
        if cancel_event is not None and _accepts_kwarg(fetcher.fetch_snapshot, "cancel_event"):
            snapshot = fetcher.fetch_snapshot(candidate.original_url, cancel_event=cancel_event)
        else:
            snapshot = fetcher.fetch_snapshot(candidate.original_url)
    except CandidateSkipError as exc:
        entry.http_status = exc.http_status
        entry.outcome = "skipped"
        entry.skip_reason = exc.reason
        entry.skip_detail = exc.detail
        # Keep observed_at=None on failed fetches (honest attempt timestamp in attempted_at).
        return None, entry

    entry.http_status = snapshot.http_status
    entry.final_url = snapshot.final_url
    entry.snapshot_sha256 = snapshot.snapshot_sha256
    entry.observed_at = snapshot.observed_at

    return _process_snapshot(snapshot, entry)


def _process_snapshot(
    snapshot: SnapshotBundle,
    entry: CandidateLedgerEntry,
) -> tuple[dict[str, Any] | None, CandidateLedgerEntry]:
    try:
        ir = parse_snapshot_to_ir(snapshot)
    except CandidateSkipError as exc:
        entry.outcome = "skipped"
        entry.skip_reason = exc.reason
        entry.skip_detail = exc.detail
        return None, entry

    entry.adapter = ir.adapter_name
    entry.completeness_source = ir.completeness_proof.independent_source
    entry.variant_count = len(ir.variants)
    entry.sold_out_variant_count = sum(
        1 for v in ir.variants if v.availability == "out_of_stock"
    )

    try:
        record = assemble_v6_response(ir)
    except (CandidateSkipError, UngroundedFieldError) as exc:
        entry.outcome = "skipped"
        entry.skip_reason = (
            exc.reason if isinstance(exc, CandidateSkipError) else "ungrounded_ir_field"
        )
        entry.skip_detail = str(exc)
        return None, entry

    val = validate_v6_record(record)
    if not val.passed:
        entry.outcome = "skipped"
        entry.skip_reason = "v6_validation_failed"
        entry.skip_detail = val.all_errors[0] if val.all_errors else "Validation failed"
        entry.validation_errors = val.all_errors
        return None, entry

    entry.outcome = "accepted"
    entry.item_code = record["item_code"]
    return record, entry


_DOMAIN_IMMEDIATE_SHORT_CIRCUIT_REASONS = frozenset(
    {
        "robots_disallowed",
        "http_403_blocked",
        "http_429_rate_limited",
        "unsupported_storefront",
        "ssrf_blocked",
    }
)
_DOMAIN_STREAK_SHORT_CIRCUIT_REASONS = frozenset(
    {
        "unverified_variant_completeness",
        "non_us_eligibility",
        "unverified_us_eligibility",
        "non_usd_currency",
        "bot_challenge_detected",
    }
)
_DOMAIN_STREAK_LIMIT = 2
_MAX_CONCURRENT_DOMAINS = 6
_MAX_URLS_PER_DOMAIN_FIRST_PASS = 1
_DEFAULT_GRACE_WINDOW_S = 3.0


def _normalized_domain(url: str) -> str:
    host = (urlparse(url).netloc or "").lower().strip()
    if ":" in host:
        host = host.split(":", 1)[0]
    if host.startswith("www."):
        host = host[4:]
    return host


def prioritize_candidates_by_domain_quota(
    candidates: list[RankedCandidate],
    *,
    max_per_domain_first_pass: int = _MAX_URLS_PER_DOMAIN_FIRST_PASS,
    prior_domain_counts: dict[str, int] | None = None,
) -> list[RankedCandidate]:
    """Reorder RRF-ranked candidates so each domain gets at most `max_per_domain_first_pass`
    slots before overflow URLs from the same domain are tried (round-robin across overflow tiers).
    """
    primary: list[RankedCandidate] = []
    overflow_by_tier: dict[int, list[RankedCandidate]] = {}
    counts: dict[str, int] = dict(prior_domain_counts or {})

    for cand in candidates:
        dom = _normalized_domain(cand.canonical_url)
        seen_n = counts.get(dom, 0)
        counts[dom] = seen_n + 1
        if seen_n < max_per_domain_first_pass:
            primary.append(cand)
        else:
            overflow_by_tier.setdefault(seen_n, []).append(cand)

    ordered = list(primary)
    for tier in sorted(overflow_by_tier):
        ordered.extend(overflow_by_tier[tier])
    return ordered


def _run_sub_query(
    provider: DiscoveryProvider,
    sq: str,
    timeout_s: float,
    *,
    cancel_event: threading.Event | None = None,
    reference_image: ReferenceImage | None = None,
) -> tuple[str, list[SearchHit], CandidateLedgerEntry | None]:
    if cancel_event is not None and cancel_event.is_set():
        return (
            sq,
            [],
            CandidateLedgerEntry(
                canonical_url=f"subquery://{sq}",
                original_url=sq,
                sub_queries=[sq],
                attempted_at=utc_now_iso(),
                outcome="skipped",
                skip_reason="discovery_cancelled_early",
                skip_detail="Cancelled after target results were reached.",
            ),
        )
    # Give Stage 1 live web_search calls a practical 22s floor while capping retry stall.
    search_timeout_s = max(timeout_s, 22.0)
    provider_secret = getattr(provider, "api_key", "")
    secrets = (provider_secret,) if isinstance(provider_secret, str) and provider_secret else ()
    try:
        if cancel_event is not None and _accepts_kwarg(provider.search, "cancel_event"):
            hits = provider.search(
                sq, max_results=10, timeout_s=search_timeout_s, cancel_event=cancel_event
            )
        else:
            hits = provider.search(sq, max_results=10, timeout_s=search_timeout_s)
        return sq, hits, None
    except DiscoverySearchNotExecutedError as exc:
        return (
            sq,
            [],
            CandidateLedgerEntry(
                canonical_url=f"subquery://{sq}",
                original_url=sq,
                sub_queries=[sq],
                http_status=exc.http_status,
                attempted_at=utc_now_iso(),
                outcome="skipped",
                skip_reason="discovery_search_not_executed",
                skip_detail=scrub_reference_image_text(
                    sanitize_error_detail(exc, secrets=secrets),
                    reference_image=reference_image,
                ),
            ),
        )
    except httpx.HTTPStatusError as exc:
        return (
            sq,
            [],
            CandidateLedgerEntry(
                canonical_url=f"subquery://{sq}",
                original_url=sq,
                sub_queries=[sq],
                http_status=exc.response.status_code,
                attempted_at=utc_now_iso(),
                outcome="skipped",
                skip_reason="discovery_subquery_error",
                skip_detail=scrub_reference_image_text(
                    sanitize_error_detail(exc, secrets=secrets),
                    reference_image=reference_image,
                ),
            ),
        )
    except Exception as exc:  # noqa: BLE001 - record failed sub-query without crashing run
        return (
            sq,
            [],
            CandidateLedgerEntry(
                canonical_url=f"subquery://{sq}",
                original_url=sq,
                sub_queries=[sq],
                attempted_at=utc_now_iso(),
                outcome="skipped",
                skip_reason="discovery_subquery_error",
                skip_detail=scrub_reference_image_text(
                    sanitize_error_detail(exc, secrets=secrets),
                    reference_image=reference_image,
                ),
            ),
        )


def _emit_progress(
    cb: Callable[[dict[str, Any]], None] | None,
    *,
    stage: str,
    message: str,
    **extra: Any,
) -> None:
    if cb is None:
        return
    try:
        cb({"stage": stage, "message": message, **extra})
    except Exception:  # noqa: BLE001
        return


def _apply_domain_outcome(
    *,
    dom: str,
    record: dict[str, Any] | None,
    entry: CandidateLedgerEntry,
    accepted_item_codes: set[str],
    accepted_records: list[dict[str, Any]],
    accepted_entries_by_code: dict[str, CandidateLedgerEntry],
    rrf_by_code: dict[str, float],
    short_circuited_domains: dict[str, str],
    consecutive_structural_reasons: dict[str, list[str]],
    pool_limit: int,
) -> None:
    if record is not None:
        if dom:
            consecutive_structural_reasons.pop(dom, None)
        if record["item_code"] in accepted_item_codes:
            entry.outcome = "skipped"
            entry.item_code = None
            entry.skip_reason = "duplicate_item_code"
            entry.skip_detail = f"Duplicate product item_code {record['item_code']}."
        elif len(accepted_records) < pool_limit:
            ic = record["item_code"]
            accepted_item_codes.add(ic)
            accepted_records.append(record)
            accepted_entries_by_code[ic] = entry
            rrf_by_code[ic] = entry.rrf_score
        else:
            entry.outcome = "skipped"
            entry.item_code = None
            entry.skip_reason = "rerank_pruned"
            entry.skip_detail = (
                f"Passed V6 validation ({record['item_code']}); pool limit ({pool_limit}) already reached."
            )
    else:
        reason = entry.skip_reason or ""
        if dom and reason in _DOMAIN_IMMEDIATE_SHORT_CIRCUIT_REASONS:
            short_circuited_domains.setdefault(dom, reason)
            consecutive_structural_reasons.pop(dom, None)
        elif dom and reason in _DOMAIN_STREAK_SHORT_CIRCUIT_REASONS:
            streak_list = consecutive_structural_reasons.setdefault(dom, [])
            streak_list.append(reason)
            if len(streak_list) >= _DOMAIN_STREAK_LIMIT:
                if len(set(streak_list)) == 1:
                    desc = f"{len(streak_list)}x {streak_list[0]}"
                else:
                    desc = ", ".join(streak_list)
                short_circuited_domains.setdefault(dom, desc)
        elif dom:
            # Intervening non-structural skips (e.g. timeout, 429, 404) reset the streak.
            consecutive_structural_reasons.pop(dom, None)


def run_live_search(
    *,
    query: str,
    provider_name: str,
    api_key: str | None = None,
    budget: BudgetConfig | None = None,
    out_dir: Path | None = None,
    provider: DiscoveryProvider | None = None,
    fetcher: LiveHttpFetcher | None = None,
    model: str | None = None,
    reference_image: ReferenceImage | None = None,
    enable_vision_rerank: bool = True,
    enforce_ssrf: bool = True,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    grace_window_s: float = _DEFAULT_GRACE_WINDOW_S,
) -> PipelineOutput:
    """Stage 1 (dual-track semantic/image) -> Streaming Stage 2 -> Stage 3 Rerank pipeline.

    NEVER falls back to frozen snapshots or static merchant catalogs.
    """
    t_total_start = time.monotonic()
    cfg = budget or BudgetConfig()
    active_provider = (
        provider
        if provider is not None
        else get_discovery_provider(provider_name, api_key=api_key, model=model)
    )
    active_fetcher = fetcher if fetcher is not None else LiveHttpFetcher(
        timeout_s=cfg.per_site_timeout_s,
        enforce_ssrf=enforce_ssrf,
    )

    clean_query = (query or "").strip()
    if not clean_query and reference_image is None:
        raise ValueError("Search query or reference_image must be provided.")
    if reference_image is not None and not getattr(active_provider, "supports_semantic_intent", False):
        raise ValueError(
            f"Reference image search is only supported with provider 'openai' (got '{active_provider.name}')."
        )

    ledger = RunLedger(
        mode="search",
        query=clean_query or None,
        provider=active_provider.name,
        started_at=utc_now_iso(),
        budget=asdict(cfg),
        query_mode="image_description_search" if reference_image is not None else "text_semantic",
    )

    accepted_records: list[dict[str, Any]] = []
    accepted_item_codes: set[str] = set()
    accepted_entries_by_code: dict[str, CandidateLedgerEntry] = {}
    rrf_by_code: dict[str, float] = {}
    evaluated_urls: set[str] = set()
    seen_urls: set[str] = set()
    short_circuited_domains: dict[str, str] = {}
    consecutive_structural_reasons: dict[str, list[str]] = {}
    attempted_domains: set[str] = set()

    allow_parallel_stage2 = bool(getattr(active_fetcher, "supports_concurrency", False))
    allow_parallel_stage1 = bool(getattr(active_provider, "supports_concurrency", False))
    use_semantic_intent = bool(getattr(active_provider, "supports_semantic_intent", False)) and bool(
        getattr(active_provider, "api_key", None)
    )
    use_streaming = allow_parallel_stage2 or use_semantic_intent or reference_image is not None
    rerank_pool_target = (
        min(cfg.max_results + 3, max(cfg.max_results, 8))
        if (use_semantic_intent or reference_image is not None)
        else cfg.max_results
    )

    intent_s = 0.0
    effective_base_query = clean_query
    t_search_start = time.monotonic()

    if use_streaming:
        for round_index in range(cfg.max_discovery_rounds):
            if len(accepted_records) >= cfg.max_results:
                break
            if len(evaluated_urls) >= cfg.max_candidates:
                break

            round_sub_queries: list[str] = []
            round_raw_hits = 0
            round_new_urls: list[str] = []
            round_filtered: list[dict[str, str]] = []
            round_hits_all: list[SearchHit] = []

            stage1_pool = ThreadPoolExecutor(max_workers=4)
            stage2_pool = ThreadPoolExecutor(
                max_workers=_MAX_CONCURRENT_DOMAINS if allow_parallel_stage2 else 1
            )
            cancel_event = threading.Event()
            in_flight_s1: dict[Future[Any], str] = {}
            in_flight_s2: dict[Future[Any], RankedCandidate] = {}
            in_flight_s2_domains: set[str] = set()
            dispatched_domain_counts: dict[str, int] = {}
            track_b_fut: Future[IntentExpansionResult] | None = None
            track_b_deadline: float | None = None
            pending_queue: list[RankedCandidate] = []
            pending_urls: set[str] = set()
            grace_deadline: float | None = None

            try:
                if round_index == 0 and reference_image is not None:
                    _emit_progress(
                        progress_callback,
                        stage="intent",
                        message="Analyzing reference photo…",
                        accepted=0,
                        target=cfg.max_results,
                    )
                    if not getattr(active_provider, "api_key", None):
                        raise ValueError("Image-based search requires an OpenAI API key.")
                    intent_res = expand_semantic_intent_openai(
                        query=clean_query,
                        api_key=getattr(active_provider, "api_key"),
                        model=getattr(active_provider, "model", DEFAULT_OPENAI_SEARCH_MODEL),
                        base_url=getattr(
                            active_provider, "base_url", "https://api.openai.com/v1/responses"
                        ),
                        reference_image=reference_image,
                        timeout_s=4.0,
                        client=getattr(active_provider, "_client", None),
                        cancel_event=cancel_event,
                    )
                    intent_s = intent_res.elapsed_s
                    ledger.query_mode = "image_description_search"
                    safe_summary = (
                        clean_query or "Visual product match"
                        if contains_image_data_blob(
                            intent_res.intent_summary, reference_image=reference_image
                        )
                        else scrub_reference_image_text(
                            intent_res.intent_summary, reference_image=reference_image
                        )
                    )
                    ledger.intent_summary = safe_summary
                    if intent_res.used_fallback:
                        ledger.intent_expansion_fallback = scrub_reference_image_text(
                            intent_res.fallback_reason or "Image analysis fallback",
                            reference_image=reference_image,
                        )
                    effective_base_query = clean_query or safe_summary
                    if not ledger.query:
                        ledger.query = safe_summary
                    t_search_start = time.monotonic()
                    _emit_progress(
                        progress_callback,
                        stage="searching",
                        message="Searching US stores from visual description…",
                        accepted=0,
                        target=cfg.max_results,
                    )
                    for sq in intent_res.sub_queries:
                        round_sub_queries.append(sq)
                        if allow_parallel_stage1:
                            fut = stage1_pool.submit(
                                _run_sub_query,
                                active_provider,
                                sq,
                                cfg.per_site_timeout_s,
                                cancel_event=cancel_event,
                                reference_image=reference_image,
                            )
                            in_flight_s1[fut] = sq
                        else:
                            sq_res = _run_sub_query(
                                active_provider,
                                sq,
                                cfg.per_site_timeout_s,
                                cancel_event=cancel_event,
                                reference_image=reference_image,
                            )
                            fut_done: Future[Any] = Future()
                            fut_done.set_result(sq_res)
                            in_flight_s1[fut_done] = sq

                elif round_index == 0 and use_semantic_intent:
                    # Dual-track zero-wait Stage 1:
                    # Track A starts immediately (0s wait) while Track B expands semantic sub-queries in parallel (<= 2.5s).
                    _emit_progress(
                        progress_callback,
                        stage="intent",
                        message="Searching stores & expanding semantic intent…",
                        accepted=0,
                        target=cfg.max_results,
                    )
                    track_a_query = f"{clean_query} buy online US store product page USD"
                    round_sub_queries.append(track_a_query)
                    if allow_parallel_stage1:
                        in_flight_s1[
                            stage1_pool.submit(
                                _run_sub_query,
                                active_provider,
                                track_a_query,
                                cfg.per_site_timeout_s,
                                cancel_event=cancel_event,
                            )
                        ] = track_a_query
                        track_b_deadline = time.monotonic() + 2.5
                        track_b_fut = stage1_pool.submit(
                            expand_semantic_intent_openai,
                            query=clean_query,
                            api_key=getattr(active_provider, "api_key"),
                            model=getattr(active_provider, "model", DEFAULT_OPENAI_SEARCH_MODEL),
                            base_url=getattr(
                                active_provider, "base_url", "https://api.openai.com/v1/responses"
                            ),
                            reference_image=None,
                            timeout_s=2.5,
                            client=getattr(active_provider, "_client", None),
                            cancel_event=cancel_event,
                        )
                    else:
                        # Sequential/injected-client fallback still exercises Track B deterministically.
                        intent_res = expand_semantic_intent_openai(
                            query=clean_query,
                            api_key=getattr(active_provider, "api_key"),
                            model=getattr(active_provider, "model", DEFAULT_OPENAI_SEARCH_MODEL),
                            base_url=getattr(
                                active_provider, "base_url", "https://api.openai.com/v1/responses"
                            ),
                            reference_image=None,
                            timeout_s=2.5,
                            client=getattr(active_provider, "_client", None),
                            cancel_event=cancel_event,
                        )
                        intent_s = intent_res.elapsed_s
                        ledger.query_mode = intent_res.query_mode
                        ledger.intent_summary = intent_res.intent_summary
                        if intent_res.used_fallback:
                            ledger.intent_expansion_fallback = intent_res.fallback_reason
                        for sq in [track_a_query, *intent_res.sub_queries]:
                            if sq not in round_sub_queries:
                                round_sub_queries.append(sq)
                            fut_done = Future()
                            fut_done.set_result(
                                _run_sub_query(
                                    active_provider,
                                    sq,
                                    cfg.per_site_timeout_s,
                                    cancel_event=cancel_event,
                                )
                            )
                            in_flight_s1[fut_done] = sq
                else:
                    exclude_domains = sorted(attempted_domains) if round_index > 0 else []
                    base_for_round = (
                        ledger.intent_summary
                        if (round_index > 0 and ledger.intent_summary and not clean_query)
                        else effective_base_query
                    )
                    sub_queries = expand_us_shopping_queries(
                        base_for_round,
                        round_index=round_index,
                        exclude_domains=exclude_domains,
                    )
                    _emit_progress(
                        progress_callback,
                        stage="searching",
                        message=(
                            "Searching US stores…"
                            if round_index == 0
                            else f"Expanding search (round {round_index + 1})…"
                        ),
                        accepted=len(accepted_records),
                        target=cfg.max_results,
                    )
                    for sq in sub_queries:
                        round_sub_queries.append(sq)
                        if allow_parallel_stage1:
                            in_flight_s1[
                                stage1_pool.submit(
                                    _run_sub_query,
                                    active_provider,
                                    sq,
                                    cfg.per_site_timeout_s,
                                    cancel_event=cancel_event,
                                    reference_image=reference_image,
                                )
                            ] = sq
                        else:
                            fut_done = Future()
                            fut_done.set_result(
                                _run_sub_query(
                                    active_provider,
                                    sq,
                                    cfg.per_site_timeout_s,
                                    cancel_event=cancel_event,
                                    reference_image=reference_image,
                                )
                            )
                            in_flight_s1[fut_done] = sq

                # Streaming event loop: feed Stage 2 immediately as each Stage 1 sub-query finishes.
                while True:
                    # 0. Enforce hard monotonic 2.5s cutoff on Track B even if future hasn't returned yet.
                    if (
                        track_b_fut is not None
                        and track_b_deadline is not None
                        and time.monotonic() >= track_b_deadline
                    ):
                        track_b_fut.cancel()
                        track_b_fut = None
                        track_b_deadline = None
                        intent_s = 2.5
                        ledger.query_mode = "text_fallback"
                        ledger.intent_summary = clean_query
                        ledger.intent_expansion_fallback = "Track B exceeded hard 2.5s wall-clock deadline."
                        if grace_deadline is None:
                            for sq in expand_us_shopping_queries(clean_query, round_index=0)[1:4]:
                                round_sub_queries.append(sq)
                                in_flight_s1[
                                    stage1_pool.submit(
                                        _run_sub_query,
                                        active_provider,
                                        sq,
                                        cfg.per_site_timeout_s,
                                        cancel_event=cancel_event,
                                    )
                                ] = sq

                    # 1. Drain short-circuited domains immediately (zero HTTP, zero budget).
                    kept_pending: list[RankedCandidate] = []
                    for cand in pending_queue:
                        dom = _normalized_domain(cand.canonical_url)
                        if dom in short_circuited_domains:
                            seen_urls.add(cand.canonical_url)
                            pending_urls.discard(cand.canonical_url)
                            ledger.candidates.append(
                                CandidateLedgerEntry(
                                    canonical_url=cand.canonical_url,
                                    original_url=cand.original_url,
                                    sub_queries=list(cand.sub_queries),
                                    original_ranks=dict(cand.original_ranks),
                                    rrf_score=round(cand.rrf_score, 6),
                                    outcome="skipped",
                                    skip_reason="domain_short_circuited",
                                    skip_detail=(
                                        f"Short-circuited '{dom}' after prior site-level failure "
                                        f"({short_circuited_domains[dom]})."
                                    ),
                                )
                            )
                        else:
                            kept_pending.append(cand)
                    pending_queue = kept_pending

                    # 2. Check grace window once we have >= max_results verified products.
                    if len(accepted_records) >= cfg.max_results:
                        if grace_deadline is None:
                            grace_deadline = time.monotonic() + max(0.0, float(grace_window_s))
                        if (
                            len(accepted_records) >= rerank_pool_target
                            or not in_flight_s2
                            or time.monotonic() >= grace_deadline
                        ):
                            break

                    # 3. Submit ready candidates to rolling Stage 2 pool (only before grace window).
                    if grace_deadline is None:
                        s2_cap = _MAX_CONCURRENT_DOMAINS if allow_parallel_stage2 else 1
                        while (
                            len(in_flight_s2) < s2_cap
                            and pending_queue
                            and len(evaluated_urls) < cfg.max_candidates
                        ):
                            picked_idx: int | None = None
                            for idx, cand in enumerate(pending_queue):
                                dom = _normalized_domain(cand.canonical_url)
                                if dom not in in_flight_s2_domains:
                                    picked_idx = idx
                                    break
                            if picked_idx is None:
                                break
                            cand = pending_queue.pop(picked_idx)
                            pending_urls.discard(cand.canonical_url)
                            seen_urls.add(cand.canonical_url)
                            evaluated_urls.add(cand.canonical_url)
                            dom = _normalized_domain(cand.canonical_url)
                            if dom:
                                attempted_domains.add(dom)
                                in_flight_s2_domains.add(dom)
                                dispatched_domain_counts[dom] = (
                                    dispatched_domain_counts.get(dom, 0) + 1
                                )
                            if allow_parallel_stage2:
                                fut_s2 = stage2_pool.submit(
                                    _evaluate_candidate,
                                    cand,
                                    active_fetcher,
                                    cancel_event=cancel_event,
                                )
                            else:
                                fut_s2 = Future()
                                fut_s2.set_result(
                                    _evaluate_candidate(
                                        cand, active_fetcher, cancel_event=cancel_event
                                    )
                                )
                            in_flight_s2[fut_s2] = cand

                        # If budget is exhausted and no Stage 2 work remains, mark pending as budget_exhausted.
                        if (
                            len(evaluated_urls) >= cfg.max_candidates
                            and not in_flight_s2
                            and not in_flight_s1
                            and track_b_fut is None
                        ):
                            for cand in pending_queue:
                                seen_urls.add(cand.canonical_url)
                                ledger.candidates.append(
                                    CandidateLedgerEntry(
                                        canonical_url=cand.canonical_url,
                                        original_url=cand.original_url,
                                        sub_queries=list(cand.sub_queries),
                                        original_ranks=dict(cand.original_ranks),
                                        rrf_score=round(cand.rrf_score, 6),
                                        outcome="skipped",
                                        skip_reason="budget_exhausted",
                                        skip_detail=f"Reached max_candidates={cfg.max_candidates} budget.",
                                    )
                                )
                            pending_queue.clear()
                            break

                    wait_set: set[Future[Any]] = set(in_flight_s2.keys())
                    if grace_deadline is None:
                        wait_set.update(in_flight_s1.keys())
                        if track_b_fut is not None:
                            wait_set.add(track_b_fut)

                    if not wait_set:
                        break

                    timeout_step = 0.25
                    if grace_deadline is not None:
                        timeout_step = min(timeout_step, max(0.01, grace_deadline - time.monotonic()))
                    if track_b_deadline is not None:
                        timeout_step = min(timeout_step, max(0.01, track_b_deadline - time.monotonic()))
                    done_futs, _ = wait(wait_set, timeout=timeout_step, return_when=FIRST_COMPLETED)

                    for fut in done_futs:
                        if fut is track_b_fut:
                            track_b_fut = None
                            track_b_deadline = None
                            try:
                                intent_res = fut.result()
                            except Exception as exc:  # noqa: BLE001
                                intent_res = IntentExpansionResult(
                                    intent_summary=clean_query,
                                    sub_queries=expand_us_shopping_queries(clean_query, round_index=0)[1:4],
                                    query_mode="text_fallback",
                                    used_fallback=True,
                                    fallback_reason=sanitize_error_detail(
                                        exc, secrets=(getattr(active_provider, "api_key", "") or "",)
                                    ),
                                    elapsed_s=0.0,
                                )
                            intent_s = intent_res.elapsed_s
                            ledger.query_mode = intent_res.query_mode
                            ledger.intent_summary = intent_res.intent_summary
                            if intent_res.used_fallback:
                                ledger.intent_expansion_fallback = intent_res.fallback_reason
                            if grace_deadline is None:
                                _emit_progress(
                                    progress_callback,
                                    stage="searching",
                                    message="Searching US stores across semantic variants…",
                                    accepted=len(accepted_records),
                                    target=cfg.max_results,
                                )
                                for sq in intent_res.sub_queries:
                                    round_sub_queries.append(sq)
                                    in_flight_s1[
                                        stage1_pool.submit(
                                            _run_sub_query,
                                            active_provider,
                                            sq,
                                            cfg.per_site_timeout_s,
                                            cancel_event=cancel_event,
                                        )
                                    ] = sq

                        elif fut in in_flight_s1:
                            in_flight_s1.pop(fut)
                            _sq, hits, err_entry = fut.result()
                            if err_entry is not None:
                                ledger.candidates.append(err_entry)
                            elif hits:
                                round_raw_hits += len(hits)
                                round_hits_all.extend(hits)
                                ranked_all, filtered = reciprocal_rank_fusion(round_hits_all)
                                round_filtered = filtered
                                # Rebuild pending queue from newly discovered + still-pending URLs with domain quota priority.
                                fresh_for_queue = [
                                    c
                                    for c in ranked_all
                                    if c.canonical_url not in seen_urls
                                ]
                                prioritized = prioritize_candidates_by_domain_quota(
                                    fresh_for_queue,
                                    prior_domain_counts=dispatched_domain_counts,
                                )
                                for c in prioritized:
                                    if c.canonical_url not in pending_urls:
                                        round_new_urls.append(c.canonical_url)
                                pending_queue = list(prioritized)
                                pending_urls = {c.canonical_url for c in pending_queue}

                        elif fut in in_flight_s2:
                            cand = in_flight_s2.pop(fut)
                            dom = _normalized_domain(cand.canonical_url)
                            in_flight_s2_domains.discard(dom)
                            record, entry = fut.result()
                            _apply_domain_outcome(
                                dom=dom,
                                record=record,
                                entry=entry,
                                accepted_item_codes=accepted_item_codes,
                                accepted_records=accepted_records,
                                accepted_entries_by_code=accepted_entries_by_code,
                                rrf_by_code=rrf_by_code,
                                short_circuited_domains=short_circuited_domains,
                                consecutive_structural_reasons=consecutive_structural_reasons,
                                pool_limit=rerank_pool_target,
                            )
                            ledger.candidates.append(entry)
                            _emit_progress(
                                progress_callback,
                                stage="verifying",
                                message=f"Verifying variants ({len(accepted_records)} of {cfg.max_results} ready)…",
                                accepted=len(accepted_records),
                                target=cfg.max_results,
                            )
            finally:
                # Signal cooperative cancellation to stop further I/O/retries on grace expiry,
                # settle promptly completed tasks, and record explicit outcomes for every started task.
                cancel_event.set()
                if track_b_fut is not None:
                    track_b_fut.cancel()
                for fut in list(in_flight_s1.keys()):
                    fut.cancel()
                for fut in list(in_flight_s2.keys()):
                    fut.cancel()

                settle_set = set(in_flight_s2.keys()) | set(in_flight_s1.keys())
                if track_b_fut is not None:
                    settle_set.add(track_b_fut)
                if settle_set:
                    settled, _ = wait(settle_set, timeout=0.12)
                    for fut in settled:
                        if fut is track_b_fut:
                            track_b_fut = None
                            continue
                        if fut in in_flight_s2:
                            cand = in_flight_s2.pop(fut)
                            dom = _normalized_domain(cand.canonical_url)
                            in_flight_s2_domains.discard(dom)
                            if not fut.cancelled():
                                try:
                                    record, entry = fut.result()
                                    _apply_domain_outcome(
                                        dom=dom,
                                        record=record,
                                        entry=entry,
                                        accepted_item_codes=accepted_item_codes,
                                        accepted_records=accepted_records,
                                        accepted_entries_by_code=accepted_entries_by_code,
                                        rrf_by_code=rrf_by_code,
                                        short_circuited_domains=short_circuited_domains,
                                        consecutive_structural_reasons=consecutive_structural_reasons,
                                        pool_limit=rerank_pool_target,
                                    )
                                    ledger.candidates.append(entry)
                                    continue
                                except Exception:  # noqa: BLE001
                                    pass
                            ledger.candidates.append(
                                CandidateLedgerEntry(
                                    canonical_url=cand.canonical_url,
                                    original_url=cand.original_url,
                                    sub_queries=list(cand.sub_queries),
                                    original_ranks=dict(cand.original_ranks),
                                    rrf_score=round(cand.rrf_score, 6),
                                    attempted_at=utc_now_iso(),
                                    outcome="skipped",
                                    skip_reason="cancelled_grace_expired",
                                    skip_detail="Cancelled after grace window expired.",
                                )
                            )
                        elif fut in in_flight_s1:
                            sq = in_flight_s1.pop(fut)
                            if not fut.cancelled():
                                try:
                                    _sq, _hits, err_entry = fut.result()
                                    if err_entry is not None:
                                        ledger.candidates.append(err_entry)
                                    continue
                                except Exception:  # noqa: BLE001
                                    pass
                            ledger.candidates.append(
                                CandidateLedgerEntry(
                                    canonical_url=f"subquery://{sq}",
                                    original_url=sq,
                                    sub_queries=[sq],
                                    attempted_at=utc_now_iso(),
                                    outcome="skipped",
                                    skip_reason="discovery_cancelled_early",
                                    skip_detail="Cancelled after target results were reached.",
                                )
                            )

                # Account for any remaining started Stage 2 & Stage 1 futures still blocked in I/O.
                for fut, cand in list(in_flight_s2.items()):
                    in_flight_s2.pop(fut, None)
                    ledger.candidates.append(
                        CandidateLedgerEntry(
                            canonical_url=cand.canonical_url,
                            original_url=cand.original_url,
                            sub_queries=list(cand.sub_queries),
                            original_ranks=dict(cand.original_ranks),
                            rrf_score=round(cand.rrf_score, 6),
                            attempted_at=utc_now_iso(),
                            outcome="skipped",
                            skip_reason="cancelled_grace_expired",
                            skip_detail="Cancelled after grace window expired.",
                        )
                    )
                for fut, sq in list(in_flight_s1.items()):
                    in_flight_s1.pop(fut, None)
                    ledger.candidates.append(
                        CandidateLedgerEntry(
                            canonical_url=f"subquery://{sq}",
                            original_url=sq,
                            sub_queries=[sq],
                            attempted_at=utc_now_iso(),
                            outcome="skipped",
                            skip_reason="discovery_cancelled_early",
                            skip_detail="Cancelled after target results were reached.",
                        )
                    )

                stage1_pool.shutdown(wait=False, cancel_futures=True)
                stage2_pool.shutdown(wait=False, cancel_futures=True)

            ledger.rounds.append(
                DiscoveryRoundLog(
                    round_index=round_index,
                    sub_queries=round_sub_queries,
                    raw_hit_count=round_raw_hits,
                    new_candidate_urls=round_new_urls,
                    filtered_urls=round_filtered,
                )
            )
    else:
        # Deterministic sequential path for injected offline mock providers/clients.
        for round_index in range(cfg.max_discovery_rounds):
            if len(accepted_records) >= cfg.max_results:
                break
            if len(evaluated_urls) >= cfg.max_candidates:
                break

            exclude_domains = sorted(attempted_domains) if round_index > 0 else []
            sub_queries = expand_us_shopping_queries(
                clean_query,
                round_index=round_index,
                exclude_domains=exclude_domains,
            )
            round_hits: list[SearchHit] = []
            for sq in sub_queries:
                _sq, hits, err_entry = _run_sub_query(
                    active_provider, sq, cfg.per_site_timeout_s
                )
                if err_entry is not None:
                    ledger.candidates.append(err_entry)
                else:
                    round_hits.extend(hits)

            ranked, filtered = reciprocal_rank_fusion(round_hits)
            fresh = [c for c in ranked if c.canonical_url not in seen_urls]
            prioritized = prioritize_candidates_by_domain_quota(fresh)
            ledger.rounds.append(
                DiscoveryRoundLog(
                    round_index=round_index,
                    sub_queries=sub_queries,
                    raw_hit_count=len(round_hits),
                    new_candidate_urls=[c.canonical_url for c in prioritized],
                    filtered_urls=filtered,
                )
            )

            queue: list[RankedCandidate] = list(prioritized)
            while queue and len(accepted_records) < cfg.max_results:
                remaining_queue: list[RankedCandidate] = []
                for cand in queue:
                    dom = _normalized_domain(cand.canonical_url)
                    if dom in short_circuited_domains:
                        seen_urls.add(cand.canonical_url)
                        ledger.candidates.append(
                            CandidateLedgerEntry(
                                canonical_url=cand.canonical_url,
                                original_url=cand.original_url,
                                sub_queries=list(cand.sub_queries),
                                original_ranks=dict(cand.original_ranks),
                                rrf_score=round(cand.rrf_score, 6),
                                outcome="skipped",
                                skip_reason="domain_short_circuited",
                                skip_detail=(
                                    f"Short-circuited '{dom}' after prior site-level failure "
                                    f"({short_circuited_domains[dom]})."
                                ),
                            )
                        )
                    else:
                        remaining_queue.append(cand)
                queue = remaining_queue
                if not queue:
                    break

                if len(evaluated_urls) >= cfg.max_candidates:
                    for cand in queue:
                        seen_urls.add(cand.canonical_url)
                        ledger.candidates.append(
                            CandidateLedgerEntry(
                                canonical_url=cand.canonical_url,
                                original_url=cand.original_url,
                                sub_queries=list(cand.sub_queries),
                                original_ranks=dict(cand.original_ranks),
                                rrf_score=round(cand.rrf_score, 6),
                                outcome="skipped",
                                skip_reason="budget_exhausted",
                                skip_detail=f"Reached max_candidates={cfg.max_candidates} budget.",
                            )
                        )
                    break

                cand = queue.pop(0)
                seen_urls.add(cand.canonical_url)
                evaluated_urls.add(cand.canonical_url)
                dom = _normalized_domain(cand.canonical_url)
                if dom:
                    attempted_domains.add(dom)
                record, entry = _evaluate_candidate(cand, active_fetcher)
                _apply_domain_outcome(
                    dom=dom,
                    record=record,
                    entry=entry,
                    accepted_item_codes=accepted_item_codes,
                    accepted_records=accepted_records,
                    accepted_entries_by_code=accepted_entries_by_code,
                    rrf_by_code=rrf_by_code,
                    short_circuited_domains=short_circuited_domains,
                    consecutive_structural_reasons=consecutive_structural_reasons,
                    pool_limit=cfg.max_results,
                )
                ledger.candidates.append(entry)

    search_and_verify_s = round(time.monotonic() - t_search_start, 3)

    # --- Stage 3.5: Zero-Pollution Multimodal Vision + Semantic Rerank ---
    rerank_s = 0.0
    if accepted_records and (use_semantic_intent or reference_image is not None or len(accepted_records) > cfg.max_results):
        _emit_progress(
            progress_callback,
            stage="rerank",
            message="Ranking by visual & semantic fit…",
            accepted=len(accepted_records),
            target=cfg.max_results,
        )
        accepted_records, rerank_res = rerank_verified_products(
            records=accepted_records,
            query=effective_base_query,
            max_results=cfg.max_results,
            api_key=(getattr(active_provider, "api_key", None) if use_semantic_intent else None),
            model=getattr(active_provider, "model", DEFAULT_OPENAI_SEARCH_MODEL),
            base_url=getattr(active_provider, "base_url", "https://api.openai.com/v1/responses"),
            fetcher=active_fetcher,
            reference_image=reference_image,
            intent_summary=ledger.intent_summary,
            enable_vision=(enable_vision_rerank and use_semantic_intent),
            client=getattr(active_provider, "_client", None),
            rrf_scores=rrf_by_code,
        )
        rerank_s = rerank_res.rerank_elapsed_s
        ledger.rerank_mode = rerank_res.rerank_mode
        ledger.rerank_fallback_reason = rerank_res.fallback_reason
        ledger.match_reasons = dict(rerank_res.match_reasons)

        kept_codes = set(rerank_res.ordered_item_codes)
        for ic, ent in accepted_entries_by_code.items():
            if ic not in kept_codes:
                ent.outcome = "skipped"
                ent.item_code = None
                ent.skip_reason = "rerank_pruned"
                ent.skip_detail = f"Passed V6 validation ({ic}); ranked outside top {cfg.max_results}."

    total_s = round(time.monotonic() - t_total_start, 3)
    ledger.stage_timings = {
        "intent_s": round(intent_s, 3),
        "search_and_verify_s": search_and_verify_s,
        "rerank_s": round(rerank_s, 3),
        "total_s": total_s,
    }
    if reference_image is not None:
        if ledger.query:
            ledger.query = (
                "Visual product match"
                if contains_image_data_blob(ledger.query, reference_image=reference_image)
                else scrub_reference_image_text(ledger.query, reference_image=reference_image)
            )
        if ledger.intent_summary:
            ledger.intent_summary = (
                "Visual product match"
                if contains_image_data_blob(ledger.intent_summary, reference_image=reference_image)
                else scrub_reference_image_text(
                    ledger.intent_summary, reference_image=reference_image
                )
            )
        if ledger.intent_expansion_fallback:
            ledger.intent_expansion_fallback = scrub_reference_image_text(
                ledger.intent_expansion_fallback, reference_image=reference_image
            )
        if ledger.rerank_fallback_reason:
            ledger.rerank_fallback_reason = scrub_reference_image_text(
                ledger.rerank_fallback_reason, reference_image=reference_image
            )
        ledger.match_reasons = {
            k: scrub_reference_image_text(v, reference_image=reference_image)
            for k, v in ledger.match_reasons.items()
        }
        for rnd in ledger.rounds:
            rnd.sub_queries = [
                sq
                for sq in rnd.sub_queries
                if not contains_image_data_blob(sq, reference_image=reference_image)
            ]
    ledger.finished_at = utc_now_iso()
    product_files = _persist_outputs(out_dir, accepted_records, ledger) if out_dir else []
    return PipelineOutput(records=accepted_records, ledger=ledger, product_files=product_files)


def run_acquire_urls(
    *,
    urls: list[str],
    budget: BudgetConfig | None = None,
    out_dir: Path | None = None,
    fetcher: LiveHttpFetcher | None = None,
) -> PipelineOutput:
    """Run live Stage 2 + Stage 3 + Official Validator directly on provided live merchant URLs."""
    cfg = budget or BudgetConfig(max_results=max(5, len(urls)), max_candidates=max(25, len(urls)))
    active_fetcher = fetcher if fetcher is not None else LiveHttpFetcher(
        timeout_s=cfg.per_site_timeout_s
    )

    ledger = RunLedger(
        mode="acquire-urls",
        query=None,
        provider="direct_urls",
        started_at=utc_now_iso(),
        budget=asdict(cfg),
    )

    accepted_records: list[dict[str, Any]] = []
    accepted_item_codes: set[str] = set()
    seen_canonical: set[str] = set()

    for idx, raw_url in enumerate(urls, start=1):
        canon = canonicalize_url(raw_url)
        if canon in seen_canonical:
            ledger.candidates.append(
                CandidateLedgerEntry(
                    canonical_url=canon,
                    original_url=raw_url,
                    outcome="skipped",
                    skip_reason="duplicate_canonical_url",
                    skip_detail="Canonical URL already evaluated in this run.",
                )
            )
            continue

        if len(seen_canonical) >= cfg.max_candidates:
            ledger.candidates.append(
                CandidateLedgerEntry(
                    canonical_url=canon,
                    original_url=raw_url,
                    outcome="skipped",
                    skip_reason="budget_exhausted",
                    skip_detail=f"Reached max_candidates={cfg.max_candidates} budget.",
                )
            )
            continue

        seen_canonical.add(canon)
        cand = RankedCandidate(
            canonical_url=canon,
            original_url=raw_url,
            rrf_score=1.0 / (60 + idx),
            sub_queries=["direct_url"],
            original_ranks={"direct_url": idx},
        )
        record, entry = _evaluate_candidate(cand, active_fetcher)
        if record is not None:
            if record["item_code"] in accepted_item_codes:
                entry.outcome = "skipped"
                entry.item_code = None
                entry.skip_reason = "duplicate_item_code"
                entry.skip_detail = f"Duplicate product item_code {record['item_code']}."
            else:
                accepted_item_codes.add(record["item_code"])
                accepted_records.append(record)
        ledger.candidates.append(entry)

    ledger.finished_at = utc_now_iso()
    product_files = _persist_outputs(out_dir, accepted_records, ledger) if out_dir else []
    return PipelineOutput(records=accepted_records, ledger=ledger, product_files=product_files)


def run_eval_offline(
    fixtures_dir: Path,
    *,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Deterministic offline CI evaluation over frozen fixtures in `tests/fixtures/`.

    Strictly isolated from live `search` execution.
    """
    fixture_files = sorted(fixtures_dir.glob("*.json"))
    cases: list[dict[str, Any]] = []
    passed_cases = 0

    for fp in fixture_files:
        raw = json.loads(fp.read_text(encoding="utf-8"))
        name = raw.get("name") or fp.stem
        expected_outcome = raw["expected_outcome"]
        expected_skip = raw.get("expected_skip_reason")

        html_text = raw["html"]
        js_obj = raw.get("shopify_js")
        json_obj = raw.get("shopify_json")
        digest = compute_snapshot_sha256(
            html_text.encode("utf-8"),
            json.dumps(js_obj, sort_keys=True).encode("utf-8") if js_obj is not None else None,
            json.dumps(json_obj, sort_keys=True).encode("utf-8") if json_obj is not None else None,
        )
        now_ts = utc_now_iso()
        snapshot = SnapshotBundle(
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
            canonical_url=canonicalize_url(snapshot.final_url),
            original_url=snapshot.requested_url,
            http_status=snapshot.http_status,
            final_url=snapshot.final_url,
            snapshot_sha256=snapshot.snapshot_sha256,
            attempted_at=now_ts,
            observed_at=snapshot.observed_at,
        )
        record, entry = _process_snapshot(snapshot, entry)

        module_attribution: dict[str, str] = {}
        if record is not None:
            val = validate_v6_record(record)
            module_attribution = val.module_attribution

        matched = entry.outcome == expected_outcome and (
            expected_skip is None or entry.skip_reason == expected_skip
        )
        if matched:
            passed_cases += 1

        cases.append(
            {
                "fixture": fp.name,
                "name": name,
                "expected_outcome": expected_outcome,
                "expected_skip_reason": expected_skip,
                "actual_outcome": entry.outcome,
                "actual_skip_reason": entry.skip_reason,
                "actual_skip_detail": entry.skip_detail,
                "matched": matched,
                "adapter": entry.adapter,
                "completeness_source": entry.completeness_source,
                "variant_count": entry.variant_count,
                "sold_out_variant_count": entry.sold_out_variant_count,
                "module_attribution": module_attribution,
                "item_code": entry.item_code,
            }
        )

    report = {
        "mode": "eval-offline",
        "fixtures_dir": str(fixtures_dir),
        "total_cases": len(cases),
        "passed_cases": passed_cases,
        "all_passed": passed_cases == len(cases) and len(cases) > 0,
        "cases": cases,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "eval_offline_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
    return report


def _persist_outputs(
    out_dir: Path,
    records: list[dict[str, Any]],
    ledger: RunLedger,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    products_dir = out_dir / "products"
    products_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"

    # Remove ONLY product files previously written by this tool (recorded in results.json),
    # never deleting unrelated user files inside products/.
    if results_path.exists():
        try:
            prev = json.loads(results_path.read_text(encoding="utf-8"))
            prev_files = prev.get("product_files") if isinstance(prev, dict) else None
            if isinstance(prev_files, list):
                products_root = products_dir.resolve()
                for rel_name in prev_files:
                    if not isinstance(rel_name, str) or not rel_name:
                        continue
                    candidate = (out_dir / rel_name).resolve()
                    if candidate.parent == products_root and candidate.suffix == ".json":
                        candidate.unlink(missing_ok=True)
        except (OSError, ValueError):
            pass

    product_files: list[Path] = []
    relative_product_files: list[str] = []
    for idx, rec in enumerate(records, start=1):
        fname = f"{idx:02d}_{rec['item_code'][:20]}.json"
        fpath = products_dir / fname
        fpath.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        product_files.append(fpath)
        relative_product_files.append(f"products/{fname}")

    ledger_dict = ledger.to_dict()
    (out_dir / "run_ledger.json").write_text(json.dumps(ledger_dict, indent=2), encoding="utf-8")
    results_path.write_text(
        json.dumps(
            {
                "query": ledger.query,
                "provider": ledger.provider,
                "accepted_count": len(records),
                "product_files": relative_product_files,
                "products": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "summary.md").write_text(_render_summary_md(records, ledger_dict), encoding="utf-8")
    return product_files


def _render_summary_md(records: list[dict[str, Any]], ledger_dict: dict[str, Any]) -> str:
    summary = ledger_dict["summary"]
    lines = [
        "# Dalet Product Search Run Summary",
        "",
        f"- **Mode**: `{ledger_dict['mode']}`",
        f"- **Query**: `{ledger_dict.get('query') or 'N/A'}`",
        f"- **Provider**: `{ledger_dict.get('provider') or 'N/A'}`",
        f"- **Started (UTC)**: `{ledger_dict['started_at']}`",
        f"- **Finished (UTC)**: `{ledger_dict['finished_at']}`",
        f"- **Candidates evaluated**: {summary['candidates_evaluated']}",
        f"- **Candidates skipped (budget)**: {summary['candidates_skipped_budget']}",
        f"- **Accepted (V6-validated)**: {summary['accepted_count']}",
        f"- **Skipped**: {summary['skipped_count']}",
        "",
        "## Accepted V6 Products",
        "",
    ]
    if not records:
        lines.append("_No products passed all acquisition, completeness, and V6 validation gates._")
    else:
        lines.append("| # | Title | Brand | Retailer | Variants (Sold-Out) | Price Range (USD) | URL |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for idx, rec in enumerate(records, start=1):
            variants = rec["variants"]
            sold_out = sum(1 for v in variants if v["availability"] == "out_of_stock")
            prices = [v["price_minor"] for v in variants if v["price_minor"] is not None]
            if prices:
                lo, hi = min(prices) / 100.0, max(prices) / 100.0
                p_str = f"${lo:.2f}" if lo == hi else f"${lo:.2f}–${hi:.2f}"
            else:
                p_str = "N/A"
            lines.append(
                f"| {idx} | {rec['title']} | {rec['brand'] or '—'} | {rec['retailer_name']} "
                f"| {len(variants)} ({sold_out}) | {p_str} | {rec['product_url']} |"
            )

    lines.extend(["", "## Skip Ledger Breakdown", ""])
    skip_reasons = summary["skip_reasons"]
    if not skip_reasons:
        lines.append("_No candidates were skipped._")
    else:
        lines.append("| Skip Reason | Count |")
        lines.append("| --- | --- |")
        for reason, count in sorted(skip_reasons.items()):
            lines.append(f"| `{reason}` | {count} |")

    return "\n".join(lines) + "\n"
