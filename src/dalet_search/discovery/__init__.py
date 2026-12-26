"""Stage 1 — Query planning, URL canonicalization, RRF candidate fusion, and provider dispatch."""

from dalet_search.discovery.fusion import get_discovery_provider, reciprocal_rank_fusion
from dalet_search.discovery.query import (
    canonicalize_url,
    classify_candidate_url,
    expand_us_shopping_queries,
)
from dalet_search.providers import (
    AnthropicWebSearchProvider,
    DEFAULT_OPENAI_SEARCH_MODEL,
    DiscoveryProvider,
    GeminiWebSearchProvider,
    OpenAIWebSearchProvider,
    SearchProvider,
    expand_semantic_intent_openai,
    is_google_grounding_redirect,
)

__all__ = [
    "AnthropicWebSearchProvider",
    "DEFAULT_OPENAI_SEARCH_MODEL",
    "DiscoveryProvider",
    "GeminiWebSearchProvider",
    "OpenAIWebSearchProvider",
    "SearchProvider",
    "canonicalize_url",
    "classify_candidate_url",
    "expand_semantic_intent_openai",
    "expand_us_shopping_queries",
    "get_discovery_provider",
    "is_google_grounding_redirect",
    "reciprocal_rank_fusion",
]
