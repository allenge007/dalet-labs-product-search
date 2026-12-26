"""Stage 3.5 — Zero-Pollution Multimodal Vision & Semantic Reranker.

Hard invariants:
- Input MUST be V6-verified records (already passed official `validate_response.py`).
- Reranking NEVER adds, removes, or mutates ANY field inside a V6 product record;
  it ONLY reorders/truncates the verified candidate list and emits display-only
  `match_reason` strings for the ledger and Demo UI.
- Candidate hero images are fetched politely via `LiveHttpFetcher.fetch_image_bytes`
  (public IP anti-SSRF, per-origin lock, robots.txt, <= 1.5 MB, <= 1.5s per image).
- Strict latency budgets with automatic degradation:
  vision (4.0s) -> text_fallback (2.5s) -> heuristic_fallback (0s, deterministic).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
import json
import re
import time
from typing import Any

import httpx

from dalet_search.acquisition.http import LiveHttpFetcher
from dalet_search.providers.base import (
    DEFAULT_OPENAI_SEARCH_MODEL,
    _extract_response_output_text,
    _parse_json_object_from_text,
    _post_json_with_wall_deadline,
)
from dalet_search.models import (
    MAX_RERANK_IMAGE_BYTES,
    ReferenceImage,
    RerankResult,
    contains_image_data_blob,
    sanitize_display_text,
    sanitize_error_detail,
    scrub_reference_image_text,
    validate_api_key,
)


_NEGATED_PRICE_RE = re.compile(r"\b(?:(?:no|without|any|unspecified)\s+(?:specified\s+)?(?:price\s+)?budget|not\s+(?:cheap|budget|inexpensive|luxury|high[- ]end))\b", re.I)
_MAX_PRICE_RE = re.compile(r"(?:(?:under|below|less\s+than|up\s+to|<=)\s*(?:\$\s*(\d+(?:\.\d{1,2})?)|(\d+(?:\.\d{1,2})?)\s*(?:usd|dollars?))|\$\s*(\d+(?:\.\d{1,2})?)\s*(?:or\s+less|max|limit))", re.I)
_LOW_PRICE_RE = re.compile(r"\b(?:cheaper|cheapest|cheap|affordable|budget|inexpensive|lowest\s+price|least\s+expensive|less\s+expensive|low\s+price|not\s+expensive|best\s+value)\b", re.I)
_HIGH_PRICE_RE = re.compile(r"\b(?:luxury|high[- ]end|splurge|most\s+expensive)\b", re.I)


def detect_price_preference(query: str, intent_summary: str | None = None) -> tuple[str, float | None]:
    """Detect relative price preference ('low' | 'high' | 'none') and optional max USD cap."""
    cleaned = _NEGATED_PRICE_RE.sub("", f"{query or ''} {intent_summary or ''}").strip()
    if not cleaned:
        return "none", None
    caps = [float(n) for m in _MAX_PRICE_RE.finditer(cleaned) for n in m.groups() if n and float(n) > 0]
    max_price = min(caps) if caps else None
    if max_price is not None or _LOW_PRICE_RE.search(cleaned):
        return "low", max_price
    return ("high", None) if _HIGH_PRICE_RE.search(cleaned) else ("none", None)


def _record_price_bounds(rec: dict[str, Any], *, in_stock_only: bool = False) -> tuple[float | None, float | None]:
    prices = [v["price_minor"] for v in (rec.get("variants") or []) if isinstance(v.get("price_minor"), int) and (not in_stock_only or v.get("availability") == "in_stock")]
    return (round(min(prices) / 100.0, 2), round(max(prices) / 100.0, 2)) if prices else (None, None)


def _record_stock_stats(rec: dict[str, Any]) -> tuple[int, int, str, list[str]]:
    variants = rec.get("variants") or []
    total = len(variants)
    in_stock = sum(1 for v in variants if v.get("availability") == "in_stock")
    lo, hi = _record_price_bounds(rec)
    if lo is not None and hi is not None:
        price_str = f"${lo:.2f}" if lo == hi else f"${lo:.2f}-${hi:.2f}"
    else:
        price_str = "N/A"
    colors: list[str] = []
    for opt in rec.get("options") or []:
        if isinstance(opt, dict) and str(opt.get("kind") or "").lower() == "color":
            for val in opt.get("values") or []:
                if isinstance(val, dict):
                    label = val.get("label") or val.get("value")
                else:
                    label = str(val)
                if label and str(label) not in colors:
                    colors.append(str(label))
    return in_stock, total, price_str, colors[:8]


def _candidate_hero_url(rec: dict[str, Any]) -> str | None:
    images = rec.get("images") or []
    if images and isinstance(images[0], dict):
        url = images[0].get("url")
        if isinstance(url, str) and url.startswith(("http://", "https://")):
            return url
    return None


def _effective_min_price(rec: dict[str, Any]) -> float | None:
    lo_in, _ = _record_price_bounds(rec, in_stock_only=True)
    return lo_in if lo_in is not None else _record_price_bounds(rec)[0]


def _priority_key(rec: dict[str, Any], price_preference: str, max_price_usd: float | None) -> tuple[Any, ...]:
    has_stock = 1 if any(v.get("availability") == "in_stock" for v in (rec.get("variants") or [])) else 0
    if price_preference == "low" or max_price_usd is not None:
        min_p = _effective_min_price(rec)
        in_budget = 1 if (max_price_usd is None or (min_p is not None and min_p <= max_price_usd + 1e-9)) else 0
        return (-has_stock, -in_budget, min_p is None, min_p if min_p is not None else 0.0)
    if price_preference == "high":
        min_p = _effective_min_price(rec)
        return (-has_stock, min_p is None, -(min_p if min_p is not None else 0.0))
    return (-has_stock,)


def _heuristic_order_and_reasons(
    records: list[dict[str, Any]],
    *,
    rrf_scores: dict[str, float] | None = None,
    price_preference: str = "none",
    max_price_usd: float | None = None,
) -> tuple[list[str], dict[str, str]]:
    scores = rrf_scores or {}

    def _sort_key(pair: tuple[int, dict[str, Any]]) -> tuple[Any, ...]:
        idx, rec = pair
        in_stock, total, _, _ = _record_stock_stats(rec)
        ratio, rrf = (in_stock / total if total > 0 else 0.0), float(scores.get(rec["item_code"], 0.0))
        pkey = _priority_key(rec, price_preference, max_price_usd)
        return (*pkey, -rrf, -ratio, idx) if (price_preference in ("low", "high") or max_price_usd is not None) else (*pkey, -ratio, -rrf, idx)

    ordered = [rec for _, rec in sorted(enumerate(records), key=_sort_key)]
    codes: list[str] = []
    reasons: dict[str, str] = {}
    for rec in ordered:
        ic = rec["item_code"]
        codes.append(ic)
        variants = rec.get("variants") or []
        in_stock, total, price_str, _ = _record_stock_stats(rec)
        out_of_stock = sum(1 for v in variants if v.get("availability") == "out_of_stock")
        preorder = sum(1 for v in variants if v.get("availability") == "preorder")
        backorder = sum(1 for v in variants if v.get("availability") == "backorder")
        other = max(0, total - in_stock - out_of_stock - preorder - backorder)
        if in_stock > 0:
            min_p = _effective_min_price(rec)
            if max_price_usd is not None and min_p is not None and min_p <= max_price_usd + 1e-9:
                cap_str = f"${max_price_usd:.2f}".rstrip("0").rstrip(".")
                reasons[ic] = f"Within {cap_str} budget at {price_str} ({in_stock} of {total} variants in stock) from a verified US retailer."
            elif price_preference == "low" and max_price_usd is None:
                reasons[ic] = f"Lower-priced in-stock option at {price_str} ({in_stock} of {total} variants available) from a verified US retailer."
            else:
                reasons[ic] = f"In stock ({in_stock} of {total} variants available, {price_str}) from a verified US retailer."
        elif total > 0 and out_of_stock == total:
            reasons[ic] = (
                f"Verified US listing ({price_str}); currently sold out across all {total} variants."
            )
        else:
            parts: list[str] = []
            if preorder > 0:
                parts.append(f"{preorder} preorder")
            if backorder > 0:
                parts.append(f"{backorder} backorder")
            if out_of_stock > 0:
                parts.append(f"{out_of_stock} sold out")
            if other > 0:
                parts.append(f"{other} other status")
            mix = ", ".join(parts) if parts else f"{total} variants"
            reasons[ic] = f"Verified US listing ({price_str}; {mix} across {total} variants)."
    return codes, reasons


def _parse_ranked_codes(
    raw_text: str,
    valid_codes: set[str],
    id_to_code: dict[int, str],
    fallback_order: list[str],
    fallback_reasons: dict[str, str],
    *,
    reference_image: ReferenceImage | None = None,
) -> tuple[list[str], dict[str, str]] | None:
    parsed = _parse_json_object_from_text(raw_text)
    if not parsed:
        return None
    ranked_items = parsed.get("ranked")
    if not isinstance(ranked_items, list):
        return None

    ordered: list[str] = []
    seen: set[str] = set()
    reasons: dict[str, str] = {}

    for row in ranked_items:
        if not isinstance(row, dict):
            continue
        ic = row.get("item_code")
        if not isinstance(ic, str) or ic not in valid_codes:
            raw_id = row.get("id")
            if isinstance(raw_id, int):
                ic = id_to_code.get(raw_id)
            elif isinstance(raw_id, str) and raw_id.strip().isdigit():
                ic = id_to_code.get(int(raw_id.strip()))
            else:
                ic = None
        if not isinstance(ic, str) or ic not in valid_codes or ic in seen:
            continue
        seen.add(ic)
        ordered.append(ic)
        raw_reason = row.get("why") if row.get("why") is not None else row.get("match_reason")
        clean_reason = sanitize_display_text(raw_reason)
        if clean_reason and not contains_image_data_blob(
            clean_reason, reference_image=reference_image
        ):
            reasons[ic] = scrub_reference_image_text(
                clean_reason, reference_image=reference_image
            )[:220]
        else:
            reasons[ic] = fallback_reasons.get(ic, "Matched search criteria.")

    if not ordered:
        return None

    # Append any omitted valid candidates in deterministic fallback order so truncation never drops needed results.
    for ic in fallback_order:
        if ic not in seen:
            seen.add(ic)
            ordered.append(ic)
            reasons[ic] = fallback_reasons.get(ic, "Matched search criteria.")

    return ordered, reasons


def _build_candidate_briefs(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    briefs: list[dict[str, Any]] = []
    for idx, rec in enumerate(records, start=1):
        in_stock, total, price_str, colors = _record_stock_stats(rec)
        lo, hi = _record_price_bounds(rec, in_stock_only=in_stock > 0)
        briefs.append(
            {
                "id": idx,
                "title": rec.get("title") or "",
                "brand": rec.get("brand") or rec.get("retailer_name") or "",
                "price": price_str,
                "min_price_usd": lo,
                "max_price_usd": hi,
                "colors": colors,
                "in_stock": in_stock,
                "total": total,
            }
        )
    return briefs


def _call_openai_rerank(
    *,
    payload: dict[str, Any],
    api_key: str,
    base_url: str,
    deadline: float,
    client: httpx.Client | None,
) -> str:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    data = _post_json_with_wall_deadline(
        url=base_url,
        payload=payload,
        headers=headers,
        deadline=deadline,
        client=client,
    )
    return _extract_response_output_text(data)


def rerank_verified_products(
    *,
    records: list[dict[str, Any]],
    query: str,
    max_results: int,
    api_key: str | None = None,
    model: str = DEFAULT_OPENAI_SEARCH_MODEL,
    base_url: str = "https://api.openai.com/v1/responses",
    fetcher: LiveHttpFetcher | None = None,
    reference_image: ReferenceImage | None = None,
    intent_summary: str | None = None,
    enable_vision: bool = True,
    vision_timeout_s: float = 4.0,
    text_timeout_s: float = 2.5,
    image_timeout_s: float = 1.5,
    client: httpx.Client | None = None,
    rrf_scores: dict[str, float] | None = None,
) -> tuple[list[dict[str, Any]], RerankResult]:
    """Rerank V6-verified products without mutating a single byte of any V6 record."""
    t0 = time.monotonic()
    if not records:
        return [], RerankResult(
            ordered_item_codes=[],
            match_reasons={},
            rerank_mode="heuristic_fallback",
            rerank_elapsed_s=0.0,
            images_fetched=0,
        )

    # Capture byte-for-byte snapshots before reranking to enforce zero V6 mutation.
    before_canonical = {
        rec["item_code"]: json.dumps(rec, sort_keys=True, separators=(",", ":"))
        for rec in records
    }
    by_code = {rec["item_code"]: rec for rec in records}
    id_to_code = {idx: rec["item_code"] for idx, rec in enumerate(records, start=1)}
    valid_codes = set(by_code.keys())

    price_pref, max_price_usd = detect_price_preference(query, intent_summary)
    fallback_order, fallback_reasons = _heuristic_order_and_reasons(
        records, rrf_scores=rrf_scores, price_preference=price_pref, max_price_usd=max_price_usd
    )
    cap_note = f", max_price_usd={max_price_usd:.2f}" if max_price_usd is not None else ""
    price_rule = (
        f"Price preference: low{cap_note}. Rank relevant in-stock lower-priced candidates (lower min_price_usd) ahead of much pricier matches.\n"
        if price_pref == "low"
        else ("Price preference: high. Prioritize relevant higher-tier in-stock candidates.\n" if price_pref == "high" else "")
    )

    clean_key: str | None = None
    if api_key and api_key.strip():
        try:
            clean_key = validate_api_key(api_key, provider_name="openai")
        except ValueError:
            clean_key = None

    effective_query = (query or "").strip() or (intent_summary or "Visual product match")
    briefs = _build_candidate_briefs(records)

    chosen_order: list[str] | None = None
    chosen_reasons: dict[str, str] | None = None
    rerank_mode = "heuristic_fallback"
    fallback_reason: str | None = None
    images_fetched = 0

    # Single shared monotonic budget covering thumbnail fetch + vision + text fallback.
    total_budget_s = max(0.2, float(vision_timeout_s))
    deadline = t0 + total_budget_s

    # --- Tier 1: Multimodal Vision + Semantic Rerank (default when enabled & key available) ---
    if enable_vision and clean_key is not None:
        rem_for_imgs = deadline - time.monotonic()
        img_cap_s = min(float(image_timeout_s), max(0.05, rem_for_imgs * 0.4))
        img_fetcher = fetcher if fetcher is not None else LiveHttpFetcher(timeout_s=img_cap_s)
        fetched_images: dict[str, ReferenceImage] = {}

        hero_jobs = [
            (rec["item_code"], url)
            for rec in records
            if (url := _candidate_hero_url(rec)) is not None
        ]
        if hero_jobs and img_cap_s > 0.05:
            img_deadline = min(deadline - 0.25, time.monotonic() + img_cap_s)
            if img_deadline > time.monotonic() + 0.05:

                def _fetch_one(job: tuple[str, str]) -> tuple[str, ReferenceImage | None]:
                    ic, u = job
                    left = img_deadline - time.monotonic()
                    if left <= 0.02:
                        return ic, None
                    try:
                        res = img_fetcher.fetch_image_bytes(
                            u,
                            max_bytes=MAX_RERANK_IMAGE_BYTES,
                            timeout_s=min(float(image_timeout_s), max(0.05, left - 0.03)),
                        )
                    except Exception:  # noqa: BLE001 - single bad image must never abort rerank
                        return ic, None
                    if res is None:
                        return ic, None
                    raw_bytes, mime = res
                    return ic, ReferenceImage(data=raw_bytes, mime_type=mime)

                max_img_workers = (
                    min(8, len(hero_jobs))
                    if getattr(img_fetcher, "supports_concurrency", False)
                    else 1
                )
                img_pool = ThreadPoolExecutor(max_workers=max_img_workers)
                try:
                    futs = {img_pool.submit(_fetch_one, job): job for job in hero_jobs}
                    wait_left = min(
                        max(0.02, deadline - time.monotonic() - 0.25),
                        max(0.02, img_deadline - time.monotonic()),
                    )
                    done_futs, _ = wait(futs.keys(), timeout=wait_left)
                    for fut in done_futs:
                        try:
                            ic, img_obj = fut.result()
                            if img_obj is not None:
                                fetched_images[ic] = img_obj
                        except Exception:  # noqa: BLE001
                            continue
                finally:
                    img_pool.shutdown(wait=False, cancel_futures=True)

        images_fetched = len(fetched_images)

        rem_vision = deadline - time.monotonic()
        if (images_fetched > 0 or reference_image is not None) and rem_vision >= 0.25:
            content_blocks: list[dict[str, Any]] = [
                {
                    "type": "input_text",
                    "text": (
                        f'Rank ALL candidates best-to-worst for US shopper query: "{effective_query}".\n'
                        + (f"Intent: {intent_summary}\n" if intent_summary else "")
                        + price_rule
                        + "Rules: (1) Judge real visual color/shade, style, silhouette, and budget fit "
                        "(demote false literal matches like green 'Redwood' for 'red clothes'); "
                        "(2) Strongly rank in_stock > 0 ahead of sold-out items.\n"
                        'Return ONLY compact JSON: {"ranked": [{"id": 1, "why": "short <=12 word reason"}]}.\n'
                        f"Candidates:\n{json.dumps(briefs, ensure_ascii=False, separators=(',', ':'))}"
                    ),
                }
            ]
            if reference_image is not None:
                content_blocks.append(
                    {"type": "input_text", "text": "Reference photo:"}
                )
                content_blocks.append(
                    {
                        "type": "input_image",
                        "image_url": reference_image.to_data_url(),
                        "detail": "low",
                    }
                )
            for idx, rec in enumerate(records, start=1):
                ic = rec["item_code"]
                img_obj = fetched_images.get(ic)
                if img_obj is not None:
                    content_blocks.append(
                        {"type": "input_text", "text": f"Candidate id={idx}:"}
                    )
                    content_blocks.append(
                        {
                            "type": "input_image",
                            "image_url": img_obj.to_data_url(),
                            "detail": "low",
                        }
                    )

            vision_payload: dict[str, Any] = {
                "model": model,
                "input": [{"role": "user", "content": content_blocks}],
            }
            if model.startswith(("gpt-5", "gpt-6")):
                vision_payload["reasoning"] = {"effort": "none"}
                vision_payload["max_output_tokens"] = 320

            # Leave room for text fallback when budget allows, while giving vision up to 3.4s on real calls.
            vision_tier_deadline = min(deadline, time.monotonic() + min(3.4, rem_vision))
            try:
                raw_text = _call_openai_rerank(
                    payload=vision_payload,
                    api_key=clean_key,
                    base_url=base_url,
                    deadline=vision_tier_deadline,
                    client=client,
                )
                parsed = _parse_ranked_codes(
                    raw_text,
                    valid_codes,
                    id_to_code,
                    fallback_order,
                    fallback_reasons,
                    reference_image=reference_image,
                )
                if parsed is not None:
                    chosen_order, chosen_reasons = parsed
                    rerank_mode = "vision"
                else:
                    fallback_reason = "vision_rerank_invalid_json"
            except Exception as exc:  # noqa: BLE001
                fallback_reason = scrub_reference_image_text(
                    sanitize_error_detail(exc, secrets=(clean_key,)),
                    reference_image=reference_image,
                )
        elif rem_vision < 0.25:
            fallback_reason = "rerank_budget_exhausted"
        else:
            fallback_reason = "no_candidate_images_available"

    # --- Tier 2: Text-only Semantic Rerank Fallback (strictly within remaining shared 4.0s budget) ---
    rem_text = deadline - time.monotonic()
    if chosen_order is None and clean_key is not None and rem_text >= 0.2:
        text_prompt = (
            f'Rank ALL candidates best-to-worst for US shopper query: "{effective_query}".\n'
            + (f"Intent: {intent_summary}\n" if intent_summary else "")
            + price_rule
            + "Prefer true color/style/budget fit and rank in_stock > 0 ahead of sold-out items.\n"
            'Return ONLY compact JSON: {"ranked": [{"id": 1, "why": "short <=12 word reason"}]}.\n'
            f"Candidates:\n{json.dumps(briefs, ensure_ascii=False, separators=(',', ':'))}"
        )
        text_payload: dict[str, Any] = {
            "model": model,
            "input": text_prompt,
        }
        if model.startswith(("gpt-5", "gpt-6")):
            text_payload["reasoning"] = {"effort": "none"}
            text_payload["max_output_tokens"] = 300

        text_tier_deadline = min(deadline, time.monotonic() + float(text_timeout_s))
        try:
            raw_text = _call_openai_rerank(
                payload=text_payload,
                api_key=clean_key,
                base_url=base_url,
                deadline=text_tier_deadline,
                client=client,
            )
            parsed = _parse_ranked_codes(
                raw_text,
                valid_codes,
                id_to_code,
                fallback_order,
                fallback_reasons,
                reference_image=reference_image,
            )
            if parsed is not None:
                chosen_order, chosen_reasons = parsed
                rerank_mode = "text_fallback"
            else:
                fallback_reason = (fallback_reason or "text_rerank") + ";text_rerank_invalid_json"
        except Exception as exc:  # noqa: BLE001
            err_txt = scrub_reference_image_text(
                sanitize_error_detail(exc, secrets=(clean_key,)),
                reference_image=reference_image,
            )
            fallback_reason = f"{fallback_reason}; {err_txt}" if fallback_reason else err_txt

    # --- Tier 3: Deterministic Heuristic Fallback ---
    if chosen_order is None or chosen_reasons is None:
        chosen_order = fallback_order
        chosen_reasons = fallback_reasons
        rerank_mode = "heuristic_fallback"
    else:
        chosen_order = [ic for _, ic in sorted(enumerate(chosen_order), key=lambda p: (*_priority_key(by_code[p[1]], price_pref, max_price_usd), p[0]))]

    final_codes = chosen_order[: max(1, int(max_results))]
    final_records = [by_code[ic] for ic in final_codes]
    final_reasons = {ic: chosen_reasons[ic] for ic in final_codes}

    # Hard zero-pollution assertion: EVERY returned V6 record MUST be byte-identical to input.
    for rec in final_records:
        ic = rec["item_code"]
        after_json = json.dumps(rec, sort_keys=True, separators=(",", ":"))
        if after_json != before_canonical[ic]:
            raise RuntimeError(f"Zero-pollution violation: V6 record {ic} was mutated during reranking.")

    elapsed = round(time.monotonic() - t0, 3)
    return final_records, RerankResult(
        ordered_item_codes=final_codes,
        match_reasons=final_reasons,
        rerank_mode=rerank_mode,
        rerank_elapsed_s=elapsed,
        images_fetched=images_fetched,
        fallback_reason=fallback_reason,
    )
