"""Candidate deduplication, Reciprocal Rank Fusion (RRF), and provider dispatch."""

from __future__ import annotations

import os

import httpx

from dalet_search.discovery.query import canonicalize_url, classify_candidate_url
from dalet_search.models import (
    ProviderNotConfiguredError,
    RankedCandidate,
    SearchHit,
    validate_api_key,
)
from dalet_search.providers.anthropic import AnthropicWebSearchProvider
from dalet_search.providers.base import DEFAULT_OPENAI_SEARCH_MODEL, DiscoveryProvider
from dalet_search.providers.gemini import GeminiWebSearchProvider
from dalet_search.providers.openai import OpenAIWebSearchProvider


def reciprocal_rank_fusion(
    hits: list[SearchHit],
    *,
    k: int = 60,
) -> tuple[list[RankedCandidate], list[dict[str, str]]]:
    """Canonicalize, deduplicate, and rank search hits via Reciprocal Rank Fusion (RRF)."""
    filtered: list[dict[str, str]] = []
    by_canonical: dict[str, RankedCandidate] = {}

    for hit in hits:
        ok, reason = classify_candidate_url(hit.url)
        if not ok:
            filtered.append({"url": hit.url, "reason": reason or "filtered_url"})
            continue

        canonical = canonicalize_url(hit.url)
        contribution = 1.0 / (k + max(1, hit.rank))
        candidate = by_canonical.get(canonical)
        if candidate is None:
            candidate = RankedCandidate(
                canonical_url=canonical,
                original_url=hit.url,
                rrf_score=contribution,
                sub_queries=[hit.sub_query],
                original_ranks={hit.sub_query: hit.rank},
                titles=[hit.title] if hit.title else [],
                snippets=[hit.snippet] if hit.snippet else [],
            )
            by_canonical[canonical] = candidate
        else:
            prev_rank = candidate.original_ranks.get(hit.sub_query)
            if prev_rank is None:
                candidate.rrf_score += contribution
                candidate.sub_queries.append(hit.sub_query)
                candidate.original_ranks[hit.sub_query] = hit.rank
            elif hit.rank < prev_rank:
                candidate.rrf_score += (1.0 / (k + max(1, hit.rank))) - (
                    1.0 / (k + max(1, prev_rank))
                )
                candidate.original_ranks[hit.sub_query] = hit.rank
            if hit.title and hit.title not in candidate.titles:
                candidate.titles.append(hit.title)
            if hit.snippet and hit.snippet not in candidate.snippets:
                candidate.snippets.append(hit.snippet)

    ranked = sorted(
        by_canonical.values(),
        key=lambda c: (
            -c.rrf_score,
            min(c.original_ranks.values()) if c.original_ranks else 9999,
            c.canonical_url,
        ),
    )
    return ranked, filtered


def get_discovery_provider(
    provider_name: str,
    *,
    api_key: str | None = None,
    model: str | None = None,
    env: dict[str, str] | None = None,
    client: httpx.Client | None = None,
) -> DiscoveryProvider:
    """Instantiate a configured live web search provider or fail explicitly.

    When `api_key` is explicitly supplied, it is used directly per request without
    reading or mutating process environment variables (thread-safe BYOK).
    NEVER falls back to static store URLs or frozen snapshot files.
    """
    environ = {} if api_key is not None else (os.environ if env is None else env)
    normalized = (provider_name or "").strip().lower()

    if normalized == "openai":
        raw_key = api_key if api_key is not None else (environ.get("OPENAI_API_KEY") or "")
        if not raw_key.strip():
            raise ProviderNotConfiguredError(
                "Discovery provider 'openai' requires OPENAI_API_KEY in the environment. "
                "Set OPENAI_API_KEY (or use --provider gemini with GEMINI_API_KEY, or "
                "--provider anthropic with ANTHROPIC_API_KEY). Live search never falls back "
                "to static store lists or offline fixtures."
            )
        key = validate_api_key(raw_key, provider_name="openai")
        resolved_model = (
            model
            or (environ.get("OPENAI_MODEL") or "").strip()
            or (environ.get("OPENAI_SEARCH_MODEL") or "").strip()
            or DEFAULT_OPENAI_SEARCH_MODEL
        )
        return OpenAIWebSearchProvider(key, model=resolved_model, client=client)

    if normalized == "gemini":
        raw_key = (
            api_key
            if api_key is not None
            else (environ.get("GEMINI_API_KEY") or environ.get("GOOGLE_API_KEY") or "")
        )
        if not raw_key.strip():
            raise ProviderNotConfiguredError(
                "Discovery provider 'gemini' requires GEMINI_API_KEY (or GOOGLE_API_KEY) in the "
                "environment. Set GEMINI_API_KEY (or use --provider openai with OPENAI_API_KEY, "
                "or --provider anthropic with ANTHROPIC_API_KEY). Live search never falls back "
                "to static store lists or offline fixtures."
            )
        key = validate_api_key(raw_key, provider_name="gemini")
        resolved_model = model or (environ.get("GEMINI_SEARCH_MODEL") or "").strip() or "gemini-2.5-flash"
        return GeminiWebSearchProvider(key, model=resolved_model, client=client)

    if normalized == "anthropic":
        raw_key = api_key if api_key is not None else (environ.get("ANTHROPIC_API_KEY") or "")
        if not raw_key.strip():
            raise ProviderNotConfiguredError(
                "Discovery provider 'anthropic' requires ANTHROPIC_API_KEY in the environment. "
                "Set ANTHROPIC_API_KEY (or use --provider openai with OPENAI_API_KEY, or "
                "--provider gemini with GEMINI_API_KEY). Live search never falls back "
                "to static store lists or offline fixtures."
            )
        key = validate_api_key(raw_key, provider_name="anthropic")
        resolved_model = model or (environ.get("ANTHROPIC_SEARCH_MODEL") or "").strip() or "claude-sonnet-4-6"
        return AnthropicWebSearchProvider(key, model=resolved_model, client=client)

    raise ProviderNotConfiguredError(
        f"Unsupported discovery provider '{provider_name}'. "
        "Supported live web search providers are: openai, gemini, anthropic."
    )
