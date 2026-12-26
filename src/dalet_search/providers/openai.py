"""OpenAI Responses API web_search provider and dual-track semantic/visual intent expansion."""

from __future__ import annotations

import os
import re
import threading
import time
from typing import Any

import httpx

from dalet_search.discovery.query import (
    _extract_hard_constraint_phrase,
    canonicalize_url,
    expand_us_shopping_queries,
)
from dalet_search.models import (
    DiscoverySearchNotExecutedError,
    IntentExpansionResult,
    ReferenceImage,
    SearchHit,
    contains_image_data_blob,
    sanitize_display_text,
    sanitize_error_detail,
    scrub_reference_image_text,
    validate_api_key,
)
from dalet_search.providers.base import (
    DEFAULT_OPENAI_SEARCH_MODEL,
    DiscoveryProvider,
    _extract_response_output_text,
    _extract_urls_from_text,
    _parse_json_object_from_text,
    _post_json,
    _post_json_with_wall_deadline,
)


def expand_semantic_intent_openai(
    *,
    query: str,
    api_key: str,
    model: str = DEFAULT_OPENAI_SEARCH_MODEL,
    base_url: str = "https://api.openai.com/v1/responses",
    reference_image: ReferenceImage | None = None,
    timeout_s: float = 2.5,
    client: httpx.Client | None = None,
    cancel_event: threading.Event | None = None,
) -> IntentExpansionResult:
    """Expand a natural-language query or reference image into complementary US search queries.

    - Text mode: hard monotonic wall-clock deadline 2.5s (no retries) so Track B never stalls Track A.
      Falls back cleanly to deterministic `expand_us_shopping_queries` on timeout/error.
    - Image mode: hard monotonic wall-clock deadline 4.0s multimodal description + 3-4 US retail
      search queries, tagged `query_mode="image_description_search"`. Never echoes raw image data.
    """
    t0 = time.monotonic()
    clean_key = validate_api_key(api_key, provider_name="openai")
    core = _extract_hard_constraint_phrase(query)
    headers = {
        "Authorization": f"Bearer {clean_key}",
        "Content-Type": "application/json",
    }

    if reference_image is not None:
        effective_timeout = max(0.2, float(timeout_s))
        user_note = (
            f" User refinement: {core}." if core else " No extra text refinement provided."
        )
        prompt_text = (
            "Describe the retail product in this reference photo and produce 3 to 4 "
            "complementary US online shopping search queries to find visually similar items from "
            "independent US brand and direct-to-consumer (DTC) stores (cover exact color/shade "
            "synonyms, silhouette/form factor, material/finish, and style; NEVER use site: "
            "operators or target mega-department stores/marketplaces)."
            + user_note
            + ' Return ONLY strict JSON: {"intent_summary": "concise visual description", '
            '"sub_queries": ["query 1", "query 2", "query 3", "query 4"]}.'
        )
        payload: dict[str, Any] = {
            "model": model,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt_text},
                        {
                            "type": "input_image",
                            "image_url": reference_image.to_data_url(),
                            "detail": "low",
                        },
                    ],
                }
            ],
        }
        if model.startswith(("gpt-5", "gpt-6")):
            payload["reasoning"] = {"effort": "none"}
            payload["max_output_tokens"] = 320
        mode_label = "image_description_search"
    else:
        effective_timeout = max(0.2, float(timeout_s))
        prompt_text = (
            f'Decompose the US shopping request "{core}" into 3 complementary open-web US online '
            "retail product search queries that uncover real direct product pages across distinct "
            "independent US brands and direct-to-consumer (DTC) stores.\n"
            "Rules:\n"
            "1. Expand broad color/style/category terms into concrete retail product synonyms and "
            "specific item types (e.g. 'red clothes' -> burgundy sweater, crimson midi dress, "
            "scarlet linen shirt; 'waterproof backpack' -> roll-top commuter pack, weatherproof "
            "laptop backpack; NEVER mechanically repeat the exact raw words in all 3 queries).\n"
            "2. NEVER use `site:` operators and NEVER target mega-department stores or aggregators "
            "(such as Amazon, Nordstrom, Macy's, Walmart, Target); keep queries open-web so "
            "independent US brand /products/ pages rank naturally.\n"
            "3. Preserve explicit material, gender, occasion, technical spec, and price/budget constraints.\n"
            "4. Focus on US online brand product pages with USD prices and selectable options.\n"
            'Return ONLY strict JSON: {"intent_summary": "1 concise sentence summarizing user intent", '
            '"sub_queries": ["query 1", "query 2", "query 3"]}.'
        )
        payload = {
            "model": model,
            "input": prompt_text,
        }
        if model.startswith(("gpt-5", "gpt-6")):
            payload["reasoning"] = {"effort": "none"}
            payload["max_output_tokens"] = 260
        mode_label = "text_semantic"

    deadline = t0 + effective_timeout
    try:
        data = _post_json_with_wall_deadline(
            url=base_url,
            payload=payload,
            headers=headers,
            deadline=deadline,
            client=client,
            cancel_event=cancel_event,
        )
        raw_text = _extract_response_output_text(data)
        parsed = _parse_json_object_from_text(raw_text)
        if not parsed:
            raise ValueError("Intent expansion returned non-JSON output.")

        raw_summary = sanitize_display_text(parsed.get("intent_summary")) or ""
        if not raw_summary or contains_image_data_blob(raw_summary, reference_image=reference_image):
            summary = core or "Visual product match"
        else:
            summary = scrub_reference_image_text(raw_summary, reference_image=reference_image)[:260]

        raw_queries = parsed.get("sub_queries")
        if not isinstance(raw_queries, list):
            raise ValueError("Intent expansion missing sub_queries list.")
        clean_queries: list[str] = []
        seen_q: set[str] = set()
        for q in raw_queries:
            qs = sanitize_display_text(q)
            if not qs or contains_image_data_blob(qs, reference_image=reference_image):
                continue
            # Strip any `site:...` domain operator so Track B stays open-web and unbiased.
            qs = re.sub(r"(?i)\bsite:\S+", "", qs)
            qs = " ".join(qs.split())
            qs = scrub_reference_image_text(qs, reference_image=reference_image)
            if qs and qs.lower() not in seen_q:
                seen_q.add(qs.lower())
                clean_queries.append(qs)
        max_q = 4 if reference_image is not None else 3
        clean_queries = clean_queries[:max_q]
        if not clean_queries:
            raise ValueError("Intent expansion produced zero usable sub-queries.")
        return IntentExpansionResult(
            intent_summary=summary,
            sub_queries=clean_queries,
            query_mode=mode_label,
            used_fallback=False,
            fallback_reason=None,
            elapsed_s=round(time.monotonic() - t0, 3),
        )
    except Exception as exc:  # noqa: BLE001 - soft fallback to deterministic expansion
        elapsed = round(time.monotonic() - t0, 3)
        if reference_image is not None:
            # Never echo exception strings that might contain the input image data URL.
            safe_reason = f"Image analysis error ({type(exc).__name__})"
            if not core:
                raise ValueError(
                    f"Failed to extract visual search queries from reference image ({safe_reason})."
                ) from exc
        else:
            safe_reason = scrub_reference_image_text(
                sanitize_error_detail(exc, secrets=(clean_key,)),
                reference_image=reference_image,
            )
        fallback_qs = expand_us_shopping_queries(core, round_index=0)[1:4]
        return IntentExpansionResult(
            intent_summary=core,
            sub_queries=fallback_qs,
            query_mode="image_description_search" if reference_image is not None else "text_fallback",
            used_fallback=True,
            fallback_reason=safe_reason,
            elapsed_s=elapsed,
        )


class OpenAIWebSearchProvider(DiscoveryProvider):
    """OpenAI Responses API with built-in `web_search` tool (forced tool execution)."""

    name = "openai"
    supports_semantic_intent = True

    def __init__(
        self,
        api_key: str,
        *,
        model: str | None = None,
        base_url: str = "https://api.openai.com/v1/responses",
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = validate_api_key(api_key, provider_name=self.name)
        self.model = (
            model
            or os.environ.get("OPENAI_MODEL")
            or os.environ.get("OPENAI_SEARCH_MODEL")
            or DEFAULT_OPENAI_SEARCH_MODEL
        )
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
        payload: dict[str, object] = {
            "model": self.model,
            "tools": [
                {
                    "type": "web_search",
                    "user_location": {"type": "approximate", "country": "US"},
                }
            ],
            "tool_choice": {"type": "web_search"},
            "input": (
                f"Find up to {max_results} direct US online retailer product detail pages "
                f"(individual product pages with USD prices and selectable sizes/colors, from "
                f"distinct merchant domains; exclude blog posts, category/collection pages, and "
                f"review roundups) for: {sub_query}. Return ONLY a concise list of exact HTTPS "
                f"product page URLs with no long commentary."
            ),
        }
        if self.model.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4")):
            payload["reasoning"] = {"effort": "low"}
        headers = {
            "Authorization": f"Bearer {self.api_key}",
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

        search_tool_executed = False
        cited_hits: list[SearchHit] = []
        text_fallback_urls: list[str] = []
        seen_canonical: set[str] = set()
        rank = 0

        for item in data.get("output") or []:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "web_search_call" and item.get("status") != "failed":
                search_tool_executed = True
            for content in item.get("content") or []:
                if not isinstance(content, dict):
                    continue
                for ann in content.get("annotations") or []:
                    if isinstance(ann, dict) and ann.get("type") == "url_citation":
                        url = ann.get("url")
                        if isinstance(url, str):
                            search_tool_executed = True
                            canon = canonicalize_url(url)
                            if canon not in seen_canonical:
                                seen_canonical.add(canon)
                                rank += 1
                                cited_hits.append(
                                    SearchHit(
                                        url=url,
                                        title=str(ann.get("title") or ""),
                                        snippet="",
                                        rank=rank,
                                        sub_query=sub_query,
                                        provider=self.name,
                                    )
                                )
                text = content.get("text")
                if isinstance(text, str):
                    text_fallback_urls.extend(_extract_urls_from_text(text))

        if not search_tool_executed:
            raise DiscoverySearchNotExecutedError(
                self.name,
                "OpenAI Responses API returned no web_search_call or url_citation; "
                "refusing ungrounded text-only URLs.",
                http_status=status_code,
            )

        # Only extract URLs from text when a real web_search_call was confirmed and no citations were emitted
        if not cited_hits and text_fallback_urls:
            for url in text_fallback_urls:
                canon = canonicalize_url(url)
                if canon not in seen_canonical:
                    seen_canonical.add(canon)
                    rank += 1
                    cited_hits.append(
                        SearchHit(
                            url=url,
                            title="",
                            snippet="",
                            rank=rank,
                            sub_query=sub_query,
                            provider=self.name,
                        )
                    )

        return cited_hits[:max_results]
