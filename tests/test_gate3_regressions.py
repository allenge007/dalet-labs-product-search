"""Permanent regression tests for all 13 Gate 3 Round 1 Blockers + edge nits."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import re
import time
from typing import Any

import httpx
import pytest

from dalet_search.acquisition import (
    LiveHttpFetcher,
    SnapshotBundle,
    compute_snapshot_sha256,
    parse_snapshot_to_ir,
)
from dalet_search.discovery import (
    DiscoveryProvider,
    get_discovery_provider,
    reciprocal_rank_fusion,
)
from dalet_search.models import (
    BudgetConfig,
    CandidateSkipError,
    DiscoverySearchNotExecutedError,
    SearchHit,
    UngroundedFieldError,
    utc_now_iso,
)
from dalet_search.pipeline import run_acquire_urls, run_live_search
from dalet_search.contract.v6_assembler import assemble_v6_response

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _raw_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def _make_snapshot(raw: dict[str, Any]) -> SnapshotBundle:
    html_text = raw["html"]
    js_obj = raw.get("shopify_js")
    json_obj = raw.get("shopify_json")
    digest = compute_snapshot_sha256(
        html_text.encode("utf-8"),
        json.dumps(js_obj, sort_keys=True).encode("utf-8") if js_obj is not None else None,
        json.dumps(json_obj, sort_keys=True).encode("utf-8") if json_obj is not None else None,
    )
    return SnapshotBundle(
        requested_url=raw["url"],
        final_url=raw.get("final_url") or raw["url"],
        http_status=int(raw.get("http_status", 200)),
        observed_at=utc_now_iso(),
        snapshot_sha256=digest,
        html_text=html_text,
        shopify_js=js_obj,
        shopify_js_url=raw.get("shopify_js_url"),
        shopify_json=json_obj,
        shopify_json_url=raw.get("shopify_json_url"),
    )


def _load_jsonld_group() -> tuple[dict[str, Any], dict[str, Any]]:
    raw = _raw_fixture("04_jsonld_product_group.json")
    ld = json.loads(raw["html"].split('ld+json">')[1].split("</script>")[0])
    return raw, ld


def _embed_jsonld(raw: dict[str, Any], ld: dict[str, Any]) -> dict[str, Any]:
    raw["html"] = re.sub(
        r'ld\+json">.*?</script>',
        'ld+json">' + json.dumps(ld) + "</script>",
        raw["html"],
    )
    return raw


# ---------------------------------------------------------------------------
# Blocker 1: JSON-LD truncated set certified complete
# ---------------------------------------------------------------------------


def test_b01_jsonld_truncated_group_with_group_offer_count_rejected() -> None:
    raw, ld = _load_jsonld_group()
    ld["hasVariant"].pop()  # remove sold-out Tan
    ld["offers"] = {"@type": "AggregateOffer", "offerCount": 2}
    raw["html"] = re.sub(
        r'<select name="color">.*?</select>|<div data-variant-id=".*?</div>',
        "",
        raw["html"],
    )
    with pytest.raises(CandidateSkipError) as exc:
        parse_snapshot_to_ir(_make_snapshot(_embed_jsonld(raw, ld)))
    assert exc.value.reason == "unverified_variant_completeness"


def test_b01_jsonld_same_object_aggregate_offer_count_not_independent() -> None:
    raw, ld = _load_jsonld_group()
    ld.pop("hasVariant")
    ld.pop("variesBy")
    ld["@type"] = "Product"
    ld["offers"] = {
        "@type": "AggregateOffer",
        "offerCount": 2,
        "offers": [
            {
                "@type": "Offer",
                "sku": "sku-a",
                "price": 100,
                "priceCurrency": "USD",
                "availability": "https://schema.org/InStock",
            },
            {
                "@type": "Offer",
                "sku": "sku-b",
                "price": 100,
                "priceCurrency": "USD",
                "availability": "https://schema.org/OutOfStock",
            },
        ],
    }
    raw["html"] = re.sub(r"<form>.*?</form>", "", raw["html"])
    with pytest.raises(CandidateSkipError) as exc:
        parse_snapshot_to_ir(_make_snapshot(_embed_jsonld(raw, ld)))
    assert exc.value.reason == "unverified_variant_completeness"


def test_b01_jsonld_truncated_group_with_disabled_color_button_rejected() -> None:
    raw, ld = _load_jsonld_group()
    ld["hasVariant"].pop()
    raw["html"] = re.sub(
        r'<div data-variant-id=".*?</div>|<select name="color">.*?</select>',
        "",
        raw["html"],
    )
    raw["html"] += '<button name="color" disabled value="Field Tan">Field Tan sold out</button>'
    with pytest.raises(CandidateSkipError) as exc:
        parse_snapshot_to_ir(_make_snapshot(_embed_jsonld(raw, ld)))
    assert exc.value.reason == "unverified_variant_completeness"


# ---------------------------------------------------------------------------
# Blocker 2: Shopify conflicting variant evidence ignored
# ---------------------------------------------------------------------------


def test_b02_shopify_extra_dom_variant_id_rejected() -> None:
    raw = _raw_fixture("01_shopify_multi_variant.json")
    raw["html"] += '<button data-variant-id="401007" disabled>XL sold out</button>'
    with pytest.raises(CandidateSkipError) as exc:
        parse_snapshot_to_ir(_make_snapshot(raw))
    assert exc.value.reason == "unverified_variant_completeness"


def test_b02_shopify_disabled_dom_size_option_xl_rejected() -> None:
    raw = _raw_fixture("01_shopify_multi_variant.json")
    raw["html"] += '<select name="Size"><option>S</option><option>M</option><option>L</option><option disabled>XL</option></select>'
    with pytest.raises(CandidateSkipError) as exc:
        parse_snapshot_to_ir(_make_snapshot(raw))
    assert exc.value.reason == "unverified_variant_completeness"


def test_b02_shopify_swapped_options_vs_option12_rejected() -> None:
    raw = _raw_fixture("01_shopify_multi_variant.json")
    raw["shopify_js"]["variants"][0]["options"], raw["shopify_js"]["variants"][1]["options"] = (
        raw["shopify_js"]["variants"][1]["options"],
        raw["shopify_js"]["variants"][0]["options"],
    )
    with pytest.raises(CandidateSkipError) as exc:
        parse_snapshot_to_ir(_make_snapshot(raw))
    assert exc.value.reason == "unverified_variant_completeness"


# ---------------------------------------------------------------------------
# Blocker 3: Anthropic default model retired + citations: null TypeError
# ---------------------------------------------------------------------------


def test_b03_anthropic_active_default_model_and_null_citations(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_SEARCH_MODEL", raising=False)
    captured_body: dict[str, Any] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(req.content))
        return httpx.Response(
            200,
            json={
                "content": [
                    {
                        "type": "web_search_tool_result",
                        "content": [
                            {
                                "type": "web_search_result",
                                "url": "https://merchant.example/products/boot",
                                "title": "Boot",
                            }
                        ],
                    },
                    {"type": "text", "text": "Boots", "citations": None},
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as c:
        provider = get_discovery_provider("anthropic", env={"ANTHROPIC_API_KEY": "dummy"}, client=c)
        hits = provider.search("boots")
    assert captured_body["model"] != "claude-sonnet-4-20250514"
    assert captured_body["tool_choice"] == {"type": "tool", "name": "web_search"}
    assert [h.url for h in hits] == ["https://merchant.example/products/boot"]


# ---------------------------------------------------------------------------
# Blocker 4: Gemini grounding redirect URLs resolved & not discarded
# ---------------------------------------------------------------------------


def test_b04_gemini_resolves_grounding_redirects_and_preserves_destinations() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "HEAD" and "grounding-api-redirect" in str(req.url):
            idx = str(req.url).rsplit("/", 1)[-1]
            return httpx.Response(
                302, headers={"Location": f"https://merchant{idx}.example/products/boot-{idx}"}
            )
        chunks = [
            {
                "web": {
                    "uri": f"https://vertexaisearch.cloud.google.com/grounding-api-redirect/{i}",
                    "title": f"merchant{i}.example",
                }
            }
            for i in range(5)
        ]
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "groundingMetadata": {
                            "groundingChunks": chunks,
                            "webSearchQueries": ["boots"],
                        }
                    }
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as c:
        provider = get_discovery_provider("gemini", env={"GEMINI_API_KEY": "dummy"}, client=c)
        hits = provider.search("boots", max_results=5)
        ranked, filtered = reciprocal_rank_fusion(hits)

    assert len(hits) == 5
    assert len(ranked) == 5
    assert len(filtered) == 0
    assert all("vertexaisearch.cloud.google.com" not in r.canonical_url for r in ranked)


def test_b04_gemini_unresolved_redirects_do_not_consume_cap_over_grounded_text() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "HEAD":
            return httpx.Response(200)
        chunks = [
            {
                "web": {
                    "uri": f"https://vertexaisearch.cloud.google.com/grounding-api-redirect/{i}",
                    "title": "merchant.example",
                }
            }
            for i in range(10)
        ]
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "groundingMetadata": {
                            "groundingChunks": chunks,
                            "webSearchQueries": ["boots"],
                        },
                        "content": {
                            "parts": [{"text": "https://merchant.example/products/boots"}]
                        },
                    }
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as c:
        provider = get_discovery_provider("gemini", env={"GEMINI_API_KEY": "dummy"}, client=c)
        hits = provider.search("boots", max_results=10)
        ranked, filtered = reciprocal_rank_fusion(hits)

    assert [r.canonical_url for r in ranked] == ["https://merchant.example/products/boots"]
    assert len(filtered) == 0


# ---------------------------------------------------------------------------
# Blocker 5: Live search cannot succeed without search tool execution / grounding
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "provider_name,payload",
    [
        ("openai", {"output": [{"type": "message", "content": [{"type": "output_text", "text": "https://merchant.example/products/boot"}]}]}),
        ("gemini", {"candidates": [{"content": {"parts": [{"text": "https://merchant.example/products/boot"}]}}]}),
        ("anthropic", {"content": [{"type": "text", "text": "https://merchant.example/products/boot"}]}),
    ],
)
def test_b05_text_only_response_without_search_tool_is_rejected_and_logged(
    provider_name: str, payload: dict[str, Any]
) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    with httpx.Client(transport=httpx.MockTransport(handler)) as c:
        prov = get_discovery_provider(
            provider_name, env={provider_name.upper() + "_API_KEY": "dummy"}, client=c
        )
        with pytest.raises(DiscoverySearchNotExecutedError):
            prov.search("boots")

        # Pipeline must record a structured discovery_search_not_executed skip
        out = run_live_search(
            query="boots",
            provider_name=provider_name,
            provider=prov,
            fetcher=LiveHttpFetcher(client=c),
            budget=BudgetConfig(max_discovery_rounds=1),
        )
        summary = out.ledger.to_dict()["summary"]
        assert summary["accepted_count"] == 0
        assert summary["discovery_errors"] > 0
        assert "discovery_search_not_executed" in summary["skip_reasons"]


# ---------------------------------------------------------------------------
# Blocker 6: Redirects must enforce robots.txt on every target hop BEFORE GET
# ---------------------------------------------------------------------------


def test_b06_redirect_target_checked_against_robots_before_get() -> None:
    raw = _raw_fixture("04_jsonld_product_group.json")
    seen_paths: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_paths.append(req.url.path)
        if req.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /private\n")
        if req.url.path.startswith("/item/"):
            return httpx.Response(302, headers={"Location": "/private"})
        return httpx.Response(200, text=raw["html"])

    # Even if caller passes a client with follow_redirects=True, fetcher forces manual hops!
    with httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True) as c:
        fetcher = LiveHttpFetcher(client=c, timeout_s=5.0)
        out = run_acquire_urls(urls=[raw["url"]], fetcher=fetcher)

    assert len(out.records) == 0
    assert "/private" not in seen_paths
    assert out.ledger.candidates[0].skip_reason == "robots_disallowed"


# ---------------------------------------------------------------------------
# Blocker 7: Single monotonic per-site timeout & auxiliary 429/timeout propagation
# ---------------------------------------------------------------------------


def test_b07_single_monotonic_deadline_prevents_reset_across_requests() -> None:
    raw = _raw_fixture("01_shopify_multi_variant.json")
    read_timeouts: list[float] = []

    def handler(req: httpx.Request) -> httpx.Response:
        read_timeouts.append(req.extensions["timeout"]["read"])
        time.sleep(0.03)
        if req.url.path.endswith("/robots.txt"):
            return httpx.Response(404)
        if req.url.path.endswith(".js"):
            return httpx.Response(200, json=raw["shopify_js"])
        if req.url.path.endswith(".json"):
            return httpx.Response(200, json=raw["shopify_json"])
        return httpx.Response(200, text=raw["html"])

    with httpx.Client(transport=httpx.MockTransport(handler)) as c:
        fetcher = LiveHttpFetcher(client=c, timeout_s=0.05)
        out = run_acquire_urls(
            urls=[raw["url"]], budget=BudgetConfig(per_site_timeout_s=0.05), fetcher=fetcher
        )

    assert len(out.records) == 0
    assert out.ledger.candidates[0].skip_reason == "http_timeout"
    assert len(read_timeouts) >= 2 and read_timeouts[1] < read_timeouts[0]


def test_b07_auxiliary_429_and_read_timeout_propagate_to_skip_ledger() -> None:
    raw = _raw_fixture("01_shopify_multi_variant.json")

    def handler_429(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/robots.txt"):
            return httpx.Response(404)
        if req.url.path.endswith(".js"):
            return httpx.Response(200, json=raw["shopify_js"])
        if req.url.path.endswith(".json"):
            return httpx.Response(429)
        return httpx.Response(200, text=raw["html"])

    with httpx.Client(transport=httpx.MockTransport(handler_429)) as c:
        out_429 = run_acquire_urls(urls=[raw["url"]], fetcher=LiveHttpFetcher(client=c))
    assert out_429.ledger.candidates[0].skip_reason == "http_429_rate_limited"
    assert out_429.ledger.candidates[0].http_status == 429

    def handler_timeout(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/robots.txt"):
            return httpx.Response(404)
        if req.url.path.endswith(".js"):
            return httpx.Response(200, json=raw["shopify_js"])
        if req.url.path.endswith(".json"):
            raise httpx.ReadTimeout("auxiliary timeout")
        return httpx.Response(200, text=raw["html"])

    with httpx.Client(transport=httpx.MockTransport(handler_timeout)) as c:
        out_to = run_acquire_urls(urls=[raw["url"]], fetcher=LiveHttpFetcher(client=c))
    assert out_to.ledger.candidates[0].skip_reason == "http_timeout"


# ---------------------------------------------------------------------------
# Blocker 8: US eligibility verified independently of USD currency
# ---------------------------------------------------------------------------


def test_b08_explicit_ca_eligible_region_or_shopify_country_rejected_even_with_usd() -> None:
    raw, ld = _load_jsonld_group()
    for v in ld["hasVariant"]:
        v["offers"]["eligibleRegion"] = "CA"
    with pytest.raises(CandidateSkipError) as exc1:
        parse_snapshot_to_ir(_make_snapshot(_embed_jsonld(raw, ld)))
    assert exc1.value.reason == "non_us_eligibility"

    raw_shop = _raw_fixture("01_shopify_multi_variant.json")
    raw_shop["html"] = raw_shop["html"].replace("en-US", "en-CA").replace(
        "Shopify.shop", 'Shopify.country = "CA"; Shopify.shop'
    )
    with pytest.raises(CandidateSkipError) as exc2:
        parse_snapshot_to_ir(_make_snapshot(raw_shop))
    assert exc2.value.reason == "non_us_eligibility"

    # Unresolved US eligibility (USD present, but zero country/locale signal) -> rejected!
    raw_unres = _raw_fixture("01_shopify_multi_variant.json")
    raw_unres["html"] = raw_unres["html"].replace(' lang="en-US"', "")
    with pytest.raises(CandidateSkipError) as exc3:
        parse_snapshot_to_ir(_make_snapshot(raw_unres))
    assert exc3.value.reason == "unverified_us_eligibility"


# ---------------------------------------------------------------------------
# Blocker 9: OnlineOnly sales channel must NOT be mapped to in_stock
# ---------------------------------------------------------------------------


def test_b09_schema_online_only_is_not_explicit_stock() -> None:
    raw, ld = _load_jsonld_group()
    ld["hasVariant"][0]["offers"]["availability"] = "https://schema.org/OnlineOnly"
    with pytest.raises(CandidateSkipError) as exc:
        parse_snapshot_to_ir(_make_snapshot(_embed_jsonld(raw, ld)))
    assert exc.value.reason == "missing_explicit_stock"


# ---------------------------------------------------------------------------
# Blocker 10: Grounding rejects ungrounded values & accurately tracks fallback locators
# ---------------------------------------------------------------------------


def test_b10_secondary_description_pointer_and_value_mutation_rejection() -> None:
    raw = _raw_fixture("01_shopify_multi_variant.json")
    raw["shopify_js"].pop("description")
    raw["shopify_json"]["product"]["body_html"] = "<p>Soft wool</p>"
    ir = parse_snapshot_to_ir(_make_snapshot(raw))

    assert ir.description_paragraphs[0].value == "Soft wool"
    assert ir.description_paragraphs[0].evidence.source_url == raw["shopify_json_url"]
    assert ir.description_paragraphs[0].evidence.locator.startswith("shopify_json:/product/body_html")

    # Mutating brand to an ungrounded string while keeping the old Northridge pointer MUST fail!
    assert ir.brand is not None
    tampered = replace(ir, brand=replace(ir.brand, value="Made Up"))
    with pytest.raises(UngroundedFieldError) as exc:
        assemble_v6_response(tampered)
    assert exc.value.field_path == "brand"

    # JSON-LD currency pointer must point to real `/hasVariant/0/offers/priceCurrency`, not `/variants`
    ir_ld = parse_snapshot_to_ir(_make_snapshot(_raw_fixture("04_jsonld_product_group.json")))
    assert ir_ld.currency.evidence.locator == "jsonld:/hasVariant/0/offers/priceCurrency"


# ---------------------------------------------------------------------------
# Blocker 11: Scoped measurements never leak into common or wrong selected variant
# ---------------------------------------------------------------------------


def test_b11_size_scoped_measurement_isolated_from_common_and_other_sizes() -> None:
    raw = _raw_fixture("01_shopify_multi_variant.json")
    raw["shopify_js"]["description"] = "<p>Size L only: Chest: 44 in.</p>"
    ir = parse_snapshot_to_ir(_make_snapshot(raw))
    assert len(ir.measurements) == 1
    assert ir.measurements[0].applies_to_options == {"Size": "L"}

    rec = assemble_v6_response(ir)
    page = rec["product_page_v6"]
    assert page["selected_options"] == {"Color": "Charcoal", "Size": "S"}

    # Neither `common_sections` nor selected `Size: S` sections may contain the Size L chest!
    for section_list in (page["sections"], page["common_sections"]):
        meas = [
            b["source_measurement"]
            for s in section_list
            for g in s.get("groups", [])
            for b in g.get("blocks", [])
            if b.get("source_measurement")
        ]
        assert meas == []

    # Uncertain scope cue (e.g. "Model wears sample: Chest: 44 in.") -> omitted completely!
    raw_uncertain = _raw_fixture("01_shopify_multi_variant.json")
    raw_uncertain["shopify_js"]["description"] = "<p>Model is wearing sample: Chest: 44 in.</p>"
    ir_unc = parse_snapshot_to_ir(_make_snapshot(raw_uncertain))
    assert ir_unc.measurements == []


# ---------------------------------------------------------------------------
# Blocker 12: Missing variant image never copies another color into common media
# ---------------------------------------------------------------------------


def test_b12_missing_variant_image_does_not_leak_other_color_into_common_gallery() -> None:
    raw, ld = _load_jsonld_group()
    del ld["hasVariant"][1]["image"]  # Remove Tan's image; keep Olive's and root shared image
    rec = assemble_v6_response(parse_snapshot_to_ir(_make_snapshot(_embed_jsonld(raw, ld))))
    page = rec["product_page_v6"]
    common_urls = [
        b["image"]["url"]
        for s in page["common_sections"]
        if s["id"] == "media"
        for g in s["groups"]
        for b in g["blocks"]
    ]
    assert common_urls == ["https://cdn.fieldcanvas.example/wk-shared.jpg"]
    assert all("wk-olive.jpg" not in u for u in common_urls)


# ---------------------------------------------------------------------------
# Blocker 13: Accurate ledger evaluation counts, honest attempted_at, stale cleanup
# ---------------------------------------------------------------------------


class _MultiRoundProvider(DiscoveryProvider):
    name = "test_multi"

    def __init__(self) -> None:
        self.calls = 0

    def search(
        self, sub_query: str, *, max_results: int = 10, timeout_s: float = 15.0
    ) -> list[SearchHit]:
        self.calls += 1
        return [
            SearchHit(
                url=f"https://merchant-{self.calls}.example/products/item-{self.calls}",
                title=f"Item {self.calls}",
                snippet="",
                rank=1,
                sub_query=sub_query,
                provider=self.name,
            )
        ]


def test_b13_ledger_counts_actual_evaluations_and_records_attempted_at(tmp_path: Path) -> None:
    prov = _MultiRoundProvider()
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(404 if req.url.path == "/robots.txt" else 403)
        )
    ) as c:
        out = run_live_search(
            query="boots",
            provider_name="test_multi",
            provider=prov,
            fetcher=LiveHttpFetcher(client=c),
            budget=BudgetConfig(max_candidates=5, max_discovery_rounds=2),
            out_dir=tmp_path,
        )

    ledger = out.ledger.to_dict()
    summary = ledger["summary"]
    assert summary["candidates_evaluated"] == 5
    assert summary["total_candidates_evaluated"] == 5
    assert summary["candidates_skipped_budget"] == 2
    assert summary["total_ledger_entries"] == 7

    first_403 = out.ledger.candidates[0]
    assert first_403.http_status == 403
    assert first_403.attempted_at is not None and first_403.attempted_at.endswith("Z")
    assert first_403.observed_at is None


# ---------------------------------------------------------------------------
# Edge Nits: malformed secondary variant missing id, NaN price, stale products cleanup
# ---------------------------------------------------------------------------


def test_nit_malformed_secondary_id_and_nan_price_skip_cleanly(tmp_path: Path) -> None:
    raw_shop = _raw_fixture("01_shopify_multi_variant.json")
    raw_shop["shopify_json"]["product"]["variants"].append({"option1": "Olive", "option2": "XL"})
    with pytest.raises(CandidateSkipError) as exc1:
        parse_snapshot_to_ir(_make_snapshot(raw_shop))
    assert exc1.value.reason == "unverified_variant_completeness"

    raw_ld = _raw_fixture("04_jsonld_product_group.json")
    raw_ld["html"] = raw_ld["html"].replace("185.00", "NaN")
    with pytest.raises(CandidateSkipError) as exc2:
        parse_snapshot_to_ir(_make_snapshot(raw_ld))
    assert exc2.value.reason == "missing_price"

    # Reusing out_dir removes ONLY previously generated product files (not manual user files!)
    products_dir = tmp_path / "products"
    products_dir.mkdir(parents=True)
    tracked_stale = products_dir / "01_itm_oldgenerated.json"
    tracked_stale.write_text("{}", encoding="utf-8")
    manual_user_file = products_dir / "manual.json"
    manual_user_file.write_text('{"note": "keep me"}', encoding="utf-8")
    (tmp_path / "results.json").write_text(
        json.dumps({"product_files": ["products/01_itm_oldgenerated.json"], "products": []}),
        encoding="utf-8",
    )

    with httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(404 if req.url.path == "/robots.txt" else 403)
        )
    ) as c:
        run_acquire_urls(
            urls=["https://merchant.example/products/blocked"],
            out_dir=tmp_path,
            fetcher=LiveHttpFetcher(client=c),
        )
    assert not tracked_stale.exists()
    assert manual_user_file.exists()


# ---------------------------------------------------------------------------
# Gate 3 Round 2 Surgical Regressions (10 remaining blockers + tiny nit)
# ---------------------------------------------------------------------------


def test_r2_b01_product_form_nav_wrapped_variant_select_not_stripped() -> None:
    raw, ld = _load_jsonld_group()
    ld["hasVariant"].pop()  # remove sold-out Tan
    raw["html"] = re.sub(
        r"<form>.*?</form>",
        (
            '<form><nav aria-label="Options"><select name="color">'
            '<option value="Olive">Olive</option>'
            '<option value="Field Tan" disabled>Field Tan</option>'
            "</select></nav></form>"
        ),
        raw["html"],
    )
    with pytest.raises(CandidateSkipError) as exc:
        parse_snapshot_to_ir(_make_snapshot(_embed_jsonld(raw, ld)))
    assert exc.value.reason == "unverified_variant_completeness"


def test_r2_b02_shopify_dom_option_alias_colour_vs_color_conflicts() -> None:
    raw = _raw_fixture("01_shopify_multi_variant.json")
    raw["html"] += (
        '<select name="Colour"><option>Charcoal</option><option>Forest</option>'
        '<option disabled>Blue</option></select>'
    )
    with pytest.raises(CandidateSkipError) as exc:
        parse_snapshot_to_ir(_make_snapshot(raw))
    assert exc.value.reason == "unverified_variant_completeness"


def test_r2_b05_anthropic_errored_search_tool_result_rejected_with_http_status() -> None:
    payload = {
        "content": [
            {"type": "server_tool_use", "name": "web_search", "input": {"query": "boots"}},
            {
                "type": "web_search_tool_result",
                "content": {"type": "web_search_tool_result_error", "error_code": "unavailable"},
            },
            {"type": "text", "text": "Try https://merchant.example/products/boot", "citations": None},
        ]
    }
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, json=payload))) as c:
        prov = get_discovery_provider("anthropic", env={"ANTHROPIC_API_KEY": "dummy"}, client=c)
        with pytest.raises(DiscoverySearchNotExecutedError) as exc:
            prov.search("boots")
        assert exc.value.http_status == 200

        out = run_live_search(
            query="boots",
            provider_name="anthropic",
            provider=prov,
            fetcher=LiveHttpFetcher(client=c),
            budget=BudgetConfig(max_discovery_rounds=1),
        )
        err_entries = [
            e for e in out.ledger.candidates if e.skip_reason == "discovery_search_not_executed"
        ]
        assert err_entries and err_entries[0].http_status == 200


def test_r2_b06_robots_txt_redirect_followed_and_enforced() -> None:
    raw = _raw_fixture("04_jsonld_product_group.json")
    seen_paths: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_paths.append(req.url.path)
        if req.url.path == "/robots.txt":
            return httpx.Response(301, headers={"Location": "/robots-us.txt"})
        if req.url.path == "/robots-us.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /item/\n")
        return httpx.Response(200, text=raw["html"])

    with httpx.Client(transport=httpx.MockTransport(handler)) as c:
        out = run_acquire_urls(urls=[raw["url"]], fetcher=LiveHttpFetcher(client=c))

    assert len(out.records) == 0
    assert "/item/everyday-weekender" not in seen_paths
    assert out.ledger.candidates[0].skip_reason == "robots_disallowed"


def test_r2_b08_ineligible_region_us_overrides_en_us_locale() -> None:
    raw, ld = _load_jsonld_group()
    for v in ld["hasVariant"]:
        v["offers"]["ineligibleRegion"] = "US"
    with pytest.raises(CandidateSkipError) as exc:
        parse_snapshot_to_ir(_make_snapshot(_embed_jsonld(raw, ld)))
    assert exc.value.reason == "non_us_eligibility"


def test_r2_b10_tampered_price_stock_and_measurement_rejected_by_grounding() -> None:
    ir = parse_snapshot_to_ir(_make_snapshot(_raw_fixture("01_shopify_multi_variant.json")))

    # 1) Tampered variant price (12800 -> 1)
    bad_price = replace(ir, variants=[replace(ir.variants[0], price_minor=1), *ir.variants[1:]])
    with pytest.raises(UngroundedFieldError) as exc_p:
        assemble_v6_response(bad_price)
    assert exc_p.value.field_path == "variants[0].price_minor"

    # 2) Tampered variant stock (in_stock -> out_of_stock)
    bad_stock = replace(
        ir, variants=[replace(ir.variants[0], availability="out_of_stock"), *ir.variants[1:]]
    )
    with pytest.raises(UngroundedFieldError) as exc_s:
        assemble_v6_response(bad_stock)
    assert exc_s.value.field_path == "variants[0].availability"

    # 3) Tampered measurement numeric value (28 -> 99)
    assert ir.measurements and ir.measurements[0].value == 28.0
    bad_meas = replace(ir, measurements=[replace(ir.measurements[0], value=99.0)])
    with pytest.raises(UngroundedFieldError) as exc_m:
        assemble_v6_response(bad_meas)
    assert exc_m.value.field_path == "measurements[0].value"


def test_r2_b11_colon_comma_size_scoped_measurement_isolated() -> None:
    raw = _raw_fixture("01_shopify_multi_variant.json")
    raw["shopify_js"]["description"] = "<p>Size: L, Chest: 44 in.</p>"
    ir = parse_snapshot_to_ir(_make_snapshot(raw))
    assert len(ir.measurements) == 1
    assert ir.measurements[0].applies_to_options == {"Size": "L"}

    rec = assemble_v6_response(ir)
    page = rec["product_page_v6"]
    assert page["selected_options"] == {"Color": "Charcoal", "Size": "S"}
    for section_list in (page["sections"], page["common_sections"]):
        meas = [
            b["source_measurement"]
            for s in section_list
            for g in s.get("groups", [])
            for b in g.get("blocks", [])
            if b.get("source_measurement")
        ]
        assert meas == []


def test_r2_b12_shopify_variant_ids_and_scoped_alt_excluded_from_common_media() -> None:
    raw = _raw_fixture("01_shopify_multi_variant.json")
    # Add two extra product images: one with partial variant_ids, one with variant-scoped alt
    raw["shopify_json"]["product"]["images"].extend(
        [
            {
                "id": 8003,
                "src": "https://cdn.shopify.com/s/files/1/0001/forest-detail.jpg",
                "alt": "Close-up stitch",
                "width": 1200,
                "height": 1500,
                "variant_ids": [401004, 401005],
            },
            {
                "id": 8004,
                "src": "https://cdn.shopify.com/s/files/1/0001/forest-only-banner.jpg",
                "alt": "Forest only detail",
                "width": 1200,
                "height": 1500,
            },
        ]
    )
    rec = assemble_v6_response(parse_snapshot_to_ir(_make_snapshot(raw)))
    com_urls = [
        b["image"]["url"]
        for s in rec["product_page_v6"]["common_sections"]
        if s["id"] == "media"
        for g in s["groups"]
        for b in g["blocks"]
    ]
    assert com_urls == ["https://cdn.shopify.com/s/files/1/0001/shared-hero.jpg"]
    assert all("forest-detail.jpg" not in u and "forest-only-banner.jpg" not in u for u in com_urls)


def test_r2_09_jsonld_list_offers_and_standalone_root_sku_pointers_pass_grounding() -> None:
    # Case A: ProductGroup where each hasVariant[].offers is a list `[offer]`
    raw, ld = _load_jsonld_group()
    for v in ld["hasVariant"]:
        v["offers"] = [v["offers"]]
    ir_list = parse_snapshot_to_ir(_make_snapshot(_embed_jsonld(raw, ld)))
    assert ir_list.currency.evidence.locator == "jsonld:/hasVariant/0/offers/0/priceCurrency"
    rec_list = assemble_v6_response(ir_list)
    assert len(rec_list["variants"]) == 2

    # Case B: Standalone Product with root-level `sku` (not inside `offers`)
    standalone_html = (
        '<!doctype html><html lang="en-US"><head>'
        '<meta property="og:site_name" content="Studio Goods" />'
        '<script type="application/ld+json">'
        '{"@context":"https://schema.org","@type":"Product","name":"Brass Key Ring",'
        '"sku":"SG-KEY-01","brand":{"@type":"Brand","name":"Studio Goods"},'
        '"image":["https://cdn.studiogoods.example/key.jpg"],'
        '"offers":{"@type":"Offer","price":"35.00","priceCurrency":"USD",'
        '"availability":"https://schema.org/InStock"}}'
        "</script></head><body><h1>Brass Key Ring</h1></body></html>"
    )
    snap_solo = _make_snapshot(
        {
            "url": "https://www.studiogoods.example/item/brass-key-ring",
            "final_url": "https://www.studiogoods.example/item/brass-key-ring",
            "http_status": 200,
            "html": standalone_html,
        }
    )
    ir_solo = parse_snapshot_to_ir(snap_solo)
    assert ir_solo.variants[0].variant_facts["SKU"].evidence.locator == "jsonld:/sku"
    rec_solo = assemble_v6_response(ir_solo)
    assert rec_solo["variants"][0]["variant_id"] == "SG-KEY-01"


def test_r2_10_out_dir_preserves_manual_files_and_cleans_only_manifest_tracked(
    tmp_path: Path,
) -> None:
    products_dir = tmp_path / "products"
    products_dir.mkdir(parents=True)
    manual = products_dir / "manual.json"
    manual.write_text('{"owner": "user"}', encoding="utf-8")
    old_gen = products_dir / "01_itm_previous.json"
    old_gen.write_text("{}", encoding="utf-8")
    (tmp_path / "results.json").write_text(
        json.dumps({"product_files": ["products/01_itm_previous.json"], "products": []}),
        encoding="utf-8",
    )

    with httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(404 if req.url.path == "/robots.txt" else 403)
        )
    ) as c:
        run_acquire_urls(
            urls=["https://merchant.example/products/blocked"],
            out_dir=tmp_path,
            fetcher=LiveHttpFetcher(client=c),
        )

    assert not old_gen.exists()
    assert manual.exists()
    assert json.loads(manual.read_text(encoding="utf-8")) == {"owner": "user"}


# ---------------------------------------------------------------------------
# Gate 3 Round 3 Surgical Regressions (4 mini-blockers)
# ---------------------------------------------------------------------------


def test_r3_b01_measurement_joint_grounding_rejects_cross_measurement_tampering() -> None:
    raw = _raw_fixture("01_shopify_multi_variant.json")
    raw["shopify_js"]["description"] = "<p>Back length: 28 in, Chest: 99 cm.</p>"
    ir = parse_snapshot_to_ir(_make_snapshot(raw))
    assert len(ir.measurements) == 2
    back_len = next(m for m in ir.measurements if m.label == "Back Length")
    assert back_len.value == 28.0 and back_len.unit == "in"

    # Tamper Back Length to borrow 99 from Chest while keeping unit='in' and same excerpt!
    tampered_meas = replace(back_len, value=99.0)
    tampered_ir = replace(ir, measurements=[tampered_meas])
    with pytest.raises(UngroundedFieldError) as exc:
        assemble_v6_response(tampered_ir)
    assert exc.value.field_path == "measurements[0].value"


def test_r3_b04_measurement_attached_unit_and_trailing_decimals_pass_grounding() -> None:
    for desc in ("<p>Back length: 28in.</p>", "<p>Back length: 28.00 in.</p>"):
        raw = _raw_fixture("01_shopify_multi_variant.json")
        raw["shopify_js"]["description"] = desc
        ir = parse_snapshot_to_ir(_make_snapshot(raw))
        assert len(ir.measurements) == 1
        assert ir.measurements[0].label == "Back Length"
        assert ir.measurements[0].value == 28.0
        assert ir.measurements[0].unit == "in"
        rec = assemble_v6_response(ir)
        assert rec["schema_version"] == "scene-product-v6"


def test_r3_b02_unrelated_recommended_jsonld_does_not_override_shopify_country_ca() -> None:
    unrelated_jsonld = (
        '<script type="application/ld+json">'
        '{"@context":"https://schema.org","@type":"Product",'
        '"name":"Recommended Baseball Cap",'
        '"url":"https://www.northridgegoods.example/products/baseball-cap",'
        '"offers":{"@type":"Offer","price":"30.00","priceCurrency":"USD",'
        '"eligibleRegion":"US","availability":"https://schema.org/InStock"}}'
        "</script>"
    )

    # Case A: explicit Shopify.country="CA" / en-CA must NOT be overridden by unrelated US JSON-LD
    raw_ca = _raw_fixture("01_shopify_multi_variant.json")
    raw_ca["html"] = raw_ca["html"].replace("en-US", "en-CA").replace(
        "Shopify.shop", 'Shopify.country = "CA"; Shopify.shop'
    )
    raw_ca["html"] = raw_ca["html"].replace("</head>", unrelated_jsonld + "</head>")
    with pytest.raises(CandidateSkipError) as exc_ca:
        parse_snapshot_to_ir(_make_snapshot(raw_ca))
    assert exc_ca.value.reason == "non_us_eligibility"

    # Case B: unresolved storefront country with ONLY unrelated US JSON-LD must remain unverified
    raw_none = _raw_fixture("01_shopify_multi_variant.json")
    raw_none["html"] = raw_none["html"].replace(' lang="en-US"', "").replace(
        "</head>", unrelated_jsonld + "</head>"
    )
    with pytest.raises(CandidateSkipError) as exc_none:
        parse_snapshot_to_ir(_make_snapshot(raw_none))
    assert exc_none.value.reason == "unverified_us_eligibility"


def test_r3_b03_shopify_json_variant_image_id_without_featured_image_or_alt_excluded_from_common() -> None:
    raw = _raw_fixture("01_shopify_multi_variant.json")
    # Remove JS featured_image on Forest variants and clear alt on image 8002,
    # leaving ONLY JSON variants[].image_id=8002 (and also give Forest a variant_ids photo 8003).
    for v in raw["shopify_js"]["variants"]:
        if v["option1"] == "Forest":
            v.pop("featured_image", None)
    for img in raw["shopify_json"]["product"]["images"]:
        if img["id"] == 8002:
            img["alt"] = None
    raw["shopify_json"]["product"]["images"].append(
        {
            "id": 8003,
            "src": "https://cdn.shopify.com/s/files/1/0001/forest-alt.jpg",
            "alt": None,
            "width": 1200,
            "height": 1500,
            "variant_ids": [401004, 401005, 401006],
        }
    )

    rec = assemble_v6_response(parse_snapshot_to_ir(_make_snapshot(raw)))
    com_urls = [
        b["image"]["url"]
        for s in rec["product_page_v6"]["common_sections"]
        if s["id"] == "media"
        for g in s["groups"]
        for b in g["blocks"]
    ]
    assert com_urls == ["https://cdn.shopify.com/s/files/1/0001/shared-hero.jpg"]
    assert all("forest.jpg" not in u and "forest-alt.jpg" not in u for u in com_urls)


# ---------------------------------------------------------------------------
# Gate 3 Round 4 Surgical Regressions (3 narrow fixes)
# ---------------------------------------------------------------------------


def test_r4_01_variant_bound_jsonld_ineligible_region_us_rejected() -> None:
    variant_jsonld = (
        '<script type="application/ld+json">'
        '{"@context":"https://schema.org","@type":"Product",'
        '"name":"Merino Everyday Crewneck - Charcoal / S",'
        '"productID":"401001","sku":"NR-MC-CHR-S",'
        '"url":"https://www.northridgegoods.example/products/merino-everyday-crewneck?variant=401001",'
        '"offers":{"@type":"Offer","price":"128.00","priceCurrency":"USD",'
        '"ineligibleRegion":"US","availability":"https://schema.org/InStock"}}'
        "</script>"
    )
    raw = _raw_fixture("01_shopify_multi_variant.json")
    raw["html"] = raw["html"].replace("</head>", variant_jsonld + "</head>")
    with pytest.raises(CandidateSkipError) as exc:
        parse_snapshot_to_ir(_make_snapshot(raw))
    assert exc.value.reason == "non_us_eligibility"


def test_r4_02_shopify_available_countries_ca_us_with_selected_us_not_misrejected() -> None:
    raw = _raw_fixture("01_shopify_multi_variant.json")
    localization_script = (
        '<script>window.__LOC__ = {"availableCountries":[{"countryCode":"CA"},'
        '{"countryCode":"US"}],"selectedCountry":{"countryCode":"US"}};</script>'
    )
    raw["html"] = raw["html"].replace(' lang="en-US"', "").replace(
        "</head>", localization_script + "</head>"
    )
    ir = parse_snapshot_to_ir(_make_snapshot(raw))
    assert ir.country.value == "US"
    rec = assemble_v6_response(ir)
    assert rec["country"] == "US"


def test_r4_03_html_tag_and_nbsp_measurements_pass_grounding_while_tampering_rejected() -> None:
    for desc in (
        "<p><strong>Back length:</strong> 28 in</p>",
        "<p>Back length: 28&nbsp;in</p>",
    ):
        raw = _raw_fixture("01_shopify_multi_variant.json")
        raw["shopify_js"]["description"] = desc
        ir = parse_snapshot_to_ir(_make_snapshot(raw))
        assert len(ir.measurements) == 1
        assert ir.measurements[0].label == "Back Length"
        assert ir.measurements[0].value == 28.0
        assert ir.measurements[0].unit == "in"
        rec = assemble_v6_response(ir)
        assert rec["schema_version"] == "scene-product-v6"

        # Tampering 28 -> 99 must STILL be rejected!
        tampered = replace(ir, measurements=[replace(ir.measurements[0], value=99.0)])
        with pytest.raises(UngroundedFieldError) as exc:
            assemble_v6_response(tampered)
        assert exc.value.field_path == "measurements[0].value"


# ---------------------------------------------------------------------------
# Gate 3 Round 5 Final Regression Tests (nested selectedCountry JSON decoding)
# ---------------------------------------------------------------------------


def test_r5_selected_country_nested_currency_before_country_code_ca_rejected() -> None:
    raw = _raw_fixture("01_shopify_multi_variant.json")
    payload = {"selectedCountry": {"name": "Canada", "currency": {"isoCode": "CAD"}, "countryCode": "CA"}}
    raw["html"] = raw["html"].replace(
        "</head>",
        '<script type="application/json" id="country-selector">' + json.dumps(payload) + "</script></head>",
    )
    with pytest.raises(CandidateSkipError) as exc:
        parse_snapshot_to_ir(_make_snapshot(raw))
    assert exc.value.reason == "non_us_eligibility"


def test_r5_selected_country_nested_currency_after_country_code_ca_rejected() -> None:
    raw = _raw_fixture("01_shopify_multi_variant.json")
    payload = {"selectedCountry": {"countryCode": "CA", "currency": {"isoCode": "CAD"}}}
    raw["html"] = raw["html"].replace(
        "</head>",
        '<script type="application/json" id="country-selector">' + json.dumps(payload) + "</script></head>",
    )
    with pytest.raises(CandidateSkipError) as exc:
        parse_snapshot_to_ir(_make_snapshot(raw))
    assert exc.value.reason == "non_us_eligibility"


def test_r5_selected_country_nested_currency_before_country_code_us_accepted_without_locale() -> None:
    raw = _raw_fixture("01_shopify_multi_variant.json")
    payload = {"selectedCountry": {"name": "United States", "currency": {"isoCode": "USD"}, "countryCode": "US"}}
    raw["html"] = raw["html"].replace(' lang="en-US"', "").replace(
        "</head>",
        '<script type="application/json" id="country-selector">' + json.dumps(payload) + "</script></head>",
    )
    ir = parse_snapshot_to_ir(_make_snapshot(raw))
    assert ir.country.value == "US"
    assert ir.country.evidence.locator == "html:selectedCountry"
    rec = assemble_v6_response(ir)
    assert rec["country"] == "US"


def test_r5_selected_country_nested_currency_only_does_not_infer_us_and_available_list_ignored() -> None:
    # Nested currency.isoCode=USD without direct countryCode must NOT infer US
    raw_nested_only = _raw_fixture("01_shopify_multi_variant.json")
    raw_nested_only["html"] = raw_nested_only["html"].replace(' lang="en-US"', "").replace(
        "</head>",
        '<script type="application/json">{"selectedCountry":{"currency":{"isoCode":"USD"}}}</script></head>',
    )
    with pytest.raises(CandidateSkipError) as exc1:
        parse_snapshot_to_ir(_make_snapshot(raw_nested_only))
    assert exc1.value.reason == "unverified_us_eligibility"

    # availableCountries list alone must still be ignored
    raw_list_only = _raw_fixture("01_shopify_multi_variant.json")
    raw_list_only["html"] = raw_list_only["html"].replace(' lang="en-US"', "").replace(
        "</head>",
        '<script type="application/json">{"availableCountries":[{"countryCode":"US"},{"countryCode":"CA"}]}</script></head>',
    )
    with pytest.raises(CandidateSkipError) as exc2:
        parse_snapshot_to_ir(_make_snapshot(raw_list_only))
    assert exc2.value.reason == "unverified_us_eligibility"
