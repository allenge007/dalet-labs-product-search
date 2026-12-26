"""Gemini generateContent API with built-in google_search grounding and redirect resolution."""

from __future__ import annotations

import os
import threading
import time
from urllib.parse import urljoin, urlparse

import httpx

from dalet_search.discovery.query import _strip_host, canonicalize_url, classify_candidate_url
from dalet_search.models import DiscoverySearchNotExecutedError, SearchHit, validate_api_key
from dalet_search.providers.base import DiscoveryProvider, _extract_urls_from_text, _post_json

_GOOGLE_GROUNDING_REDIRECT_HOST = "vertexaisearch.cloud.google.com"
_GOOGLE_GROUNDING_REDIRECT_PREFIX = "/grounding-api-redirect/"


def is_google_grounding_redirect(url: str) -> bool:
    parsed = urlparse(url or "")
    return (
        parsed.scheme in {"http", "https"}
        and parsed.netloc.lower() == _GOOGLE_GROUNDING_REDIRECT_HOST
        and (parsed.path or "").startswith(_GOOGLE_GROUNDING_REDIRECT_PREFIX)
    )


def _resolve_grounding_redirect(
    redirect_url: str,
    *,
    client: httpx.Client | None,
    deadline: float,
) -> str | None:
    """Resolve a Google grounding redirect URL via non-following HEAD/GET Location lookup."""
    remaining = deadline - time.monotonic()
    if remaining <= 0.05:
        return None
    per_hop_timeout = min(remaining, 3.0)
    owned = client is None
    active = client if client is not None else httpx.Client(timeout=per_hop_timeout)
    try:
        current = redirect_url
        for _ in range(3):
            rem = deadline - time.monotonic()
            if rem <= 0.05:
                return None
            try:
                resp = active.head(current, timeout=min(rem, 3.0), follow_redirects=False)
            except httpx.HTTPError:
                return None
            if resp.status_code in {301, 302, 303, 307, 308}:
                loc = resp.headers.get("location")
                if not loc:
                    return None
                nxt = urljoin(current, loc.strip())
                if not is_google_grounding_redirect(nxt):
                    return nxt if nxt.startswith(("http://", "https://")) else None
                current = nxt
                continue
            return None
        return None
    finally:
        if owned:
            active.close()


class GeminiWebSearchProvider(DiscoveryProvider):
    """Gemini `generateContent` API with built-in `google_search` grounding tool."""

    name = "gemini"

    def __init__(
        self,
        api_key: str,
        *,
        model: str | None = None,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = validate_api_key(api_key, provider_name=self.name)
        self.model = model or os.environ.get("GEMINI_SEARCH_MODEL", "gemini-2.5-flash")
        self.base_url = base_url.rstrip("/")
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
        deadline = time.monotonic() + timeout_s
        url = f"{self.base_url}/models/{self.model}:generateContent"
        payload = {
            "contents": [
                {
                    "parts": [
                        {
                            "text": (
                                f"Search for up to {max_results} direct US merchant product detail "
                                f"pages (with USD prices) matching: {sub_query}. List the exact "
                                "HTTPS product URLs."
                            )
                        }
                    ]
                }
            ],
            "tools": [{"google_search": {}}],
        }
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        data, status_code = _post_json(
            url, payload, headers, timeout_s, self._client, cancel_event=cancel_event
        )

        has_grounding_evidence = False
        resolved_hits: list[SearchHit] = []
        seen_canonical: set[str] = set()
        grounding_hosts: set[str] = set()
        grounded_text_urls: list[str] = []
        rank = 0

        def _append_destination(dest_url: str, title: str) -> None:
            nonlocal rank
            if is_google_grounding_redirect(dest_url):
                return
            ok, _ = classify_candidate_url(dest_url)
            if not ok:
                return
            canon = canonicalize_url(dest_url)
            if canon in seen_canonical:
                return
            seen_canonical.add(canon)
            rank += 1
            resolved_hits.append(
                SearchHit(
                    url=dest_url,
                    title=title,
                    snippet="",
                    rank=rank,
                    sub_query=sub_query,
                    provider=self.name,
                )
            )

        for candidate in data.get("candidates") or []:
            if not isinstance(candidate, dict):
                continue
            grounding = candidate.get("groundingMetadata") or {}
            chunks = grounding.get("groundingChunks") or []
            queries = grounding.get("webSearchQueries") or []
            if chunks or queries:
                has_grounding_evidence = True

            for chunk in chunks:
                web = chunk.get("web") if isinstance(chunk, dict) else None
                if not isinstance(web, dict):
                    continue
                uri = web.get("uri")
                title = str(web.get("title") or "")
                if title and "." in title and " " not in title.strip():
                    grounding_hosts.add(_strip_host(title))
                if not isinstance(uri, str) or not uri:
                    continue
                if is_google_grounding_redirect(uri):
                    dest = _resolve_grounding_redirect(
                        uri, client=self._client, deadline=deadline
                    )
                    if dest:
                        _append_destination(dest, title)
                else:
                    _append_destination(uri, title)

            content = candidate.get("content") or {}
            for part in content.get("parts") or []:
                text = part.get("text") if isinstance(part, dict) else None
                if isinstance(text, str):
                    grounded_text_urls.extend(_extract_urls_from_text(text))

        if not has_grounding_evidence:
            raise DiscoverySearchNotExecutedError(
                self.name,
                "Gemini response lacked google_search groundingMetadata (no groundingChunks or "
                "webSearchQueries); refusing ungrounded text-only URLs.",
                http_status=status_code,
            )

        # If redirect links could not be resolved to destination URLs, keep grounded response URLs
        # (preferring hosts corroborated by grounding chunk titles when available).
        for text_url in grounded_text_urls:
            if len(resolved_hits) >= max_results:
                break
            host = _strip_host(urlparse(text_url).netloc)
            if grounding_hosts and host not in grounding_hosts and resolved_hits:
                continue
            _append_destination(text_url, "")

        return resolved_hits[:max_results]
