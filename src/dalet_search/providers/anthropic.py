"""Anthropic Messages API web_search_20250305 live web search provider."""

from __future__ import annotations

import os
import threading

import httpx

from dalet_search.discovery.query import canonicalize_url
from dalet_search.models import DiscoverySearchNotExecutedError, SearchHit, validate_api_key
from dalet_search.providers.base import DiscoveryProvider, _extract_urls_from_text, _post_json


class AnthropicWebSearchProvider(DiscoveryProvider):
    """Anthropic Messages API with built-in `web_search_20250305` tool (forced tool execution)."""

    name = "anthropic"

    def __init__(
        self,
        api_key: str,
        *,
        model: str | None = None,
        base_url: str = "https://api.anthropic.com/v1/messages",
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = validate_api_key(api_key, provider_name=self.name)
        # Active search-capable Anthropic model (claude-sonnet-4-20250514 was retired June 15, 2026).
        self.model = model or os.environ.get("ANTHROPIC_SEARCH_MODEL", "claude-sonnet-4-6")
        self.base_url = base_url
        self._client = client
        self.supports_concurrency = client is None

    def search(
        self,
        sub_query: str,
        *,
        max_results: int = 10,
        timeout_s: float = 15.0,
        cancel_event: threading.Event | None = None,
    ) -> list[SearchHit]:
        payload = {
            "model": self.model,
            "max_tokens": 1024,
            "tools": [
                {
                    "type": "web_search_20250305",
                    "name": "web_search",
                    "max_uses": 3,
                    "user_location": {"type": "approximate", "country": "US"},
                }
            ],
            "tool_choice": {"type": "tool", "name": "web_search"},
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"Find up to {max_results} direct US online store product pages for: "
                        f"{sub_query}. Return exact HTTPS product URLs."
                    ),
                }
            ],
        }
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        data, status_code = _post_json(
            self.base_url,
            payload,
            headers,
            timeout_s,
            self._client,
            cancel_event=cancel_event,
        )

        search_executed = False
        hits: list[SearchHit] = []
        text_fallback_urls: list[str] = []
        seen_canonical: set[str] = set()
        rank = 0

        for block in data.get("content") or []:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "web_search_tool_result":
                raw_content = block.get("content")
                # Failed Anthropic web search returns {"type": "web_search_tool_result_error", ...}
                if isinstance(raw_content, dict):
                    if raw_content.get("type") == "web_search_tool_result_error":
                        continue
                    items = [raw_content]
                elif isinstance(raw_content, list):
                    items = raw_content
                else:
                    continue
                if any(
                    isinstance(r, dict) and r.get("type") == "web_search_tool_result_error"
                    for r in items
                ):
                    continue
                valid_results = [
                    r
                    for r in items
                    if isinstance(r, dict) and r.get("type") == "web_search_result"
                ]
                if valid_results:
                    search_executed = True
                for result in valid_results:
                    url = result.get("url")
                    if isinstance(url, str):
                        canon = canonicalize_url(url)
                        if canon not in seen_canonical:
                            seen_canonical.add(canon)
                            rank += 1
                            hits.append(
                                SearchHit(
                                    url=url,
                                    title=str(result.get("title") or ""),
                                    snippet=str(result.get("page_age") or ""),
                                    rank=rank,
                                    sub_query=sub_query,
                                    provider=self.name,
                                )
                            )
            elif btype == "text":
                # Anthropic TextBlock permits `citations: null`; guard with `or []`.
                for citation in block.get("citations") or []:
                    if isinstance(citation, dict) and isinstance(citation.get("url"), str):
                        search_executed = True
                        url = citation["url"]
                        canon = canonicalize_url(url)
                        if canon not in seen_canonical:
                            seen_canonical.add(canon)
                            rank += 1
                            hits.append(
                                SearchHit(
                                    url=url,
                                    title=str(citation.get("title") or ""),
                                    snippet=str(citation.get("cited_text") or ""),
                                    rank=rank,
                                    sub_query=sub_query,
                                    provider=self.name,
                                )
                            )
                text_fallback_urls.extend(_extract_urls_from_text(str(block.get("text") or "")))

        if not search_executed:
            raise DiscoverySearchNotExecutedError(
                self.name,
                "Anthropic Messages API returned no successful web_search_tool_result or citations; "
                "refusing ungrounded text-only URLs.",
                http_status=status_code,
            )

        if not hits and text_fallback_urls:
            for url in text_fallback_urls:
                canon = canonicalize_url(url)
                if canon not in seen_canonical:
                    seen_canonical.add(canon)
                    rank += 1
                    hits.append(
                        SearchHit(
                            url=url,
                            title="",
                            snippet="",
                            rank=rank,
                            sub_query=sub_query,
                            provider=self.name,
                        )
                    )

        return hits[:max_results]
