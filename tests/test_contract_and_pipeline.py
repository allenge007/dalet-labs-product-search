"""Deterministic unit & integration tests for Dalet Labs v2.1 product search system."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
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
    canonicalize_url,
    expand_us_shopping_queries,
    get_discovery_provider,
    reciprocal_rank_fusion,
)
from dalet_search.contract.ir import AttributeIR, EvidencePointer, GroundedValue, MeasurementIR
from dalet_search.models import (
    BudgetConfig,
    CandidateSkipError,
    ProviderNotConfiguredError,
    SearchHit,
    UngroundedFieldError,
    utc_now_iso,
)
from dalet_search.pipeline import run_acquire_urls, run_eval_offline, run_live_search
from dalet_search.contract.v6_assembler import assemble_v6_response
from dalet_search.contract.validation import run_official_validator_cli, validate_v6_record

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _load_snapshot_fixture(filename: str) -> SnapshotBundle:
    raw = json.loads((FIXTURES_DIR / filename).read_text(encoding="utf-8"))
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


# ---------------------------------------------------------------------------
# 1. Official validate_response.py (in-process + subprocess CLI) & sold-out preservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fixture_file,expected_total,expected_sold_out",
    [
        ("01_shopify_multi_variant.json", 6, 2),
        ("04_jsonld_product_group.json", 2, 1),
    ],
)
def test_official_validator_passes_in_process_and_cli_with_sold_out_preserved(
    tmp_path: Path,
    fixture_file: str,
    expected_total: int,
    expected_sold_out: int,
) -> None:
    snapshot = _load_snapshot_fixture(fixture_file)
    ir = parse_snapshot_to_ir(snapshot)
    record = assemble_v6_response(ir)

    # Assert sold-out variants are preserved and explicitly marked out_of_stock
    variants = record["variants"]
    assert len(variants) == expected_total
    sold_out = [v for v in variants if v["availability"] == "out_of_stock"]
    in_stock = [v for v in variants if v["availability"] == "in_stock"]
    assert len(sold_out) == expected_sold_out
    assert len(in_stock) == expected_total - expected_sold_out
    assert record["variant_count_total"] == expected_total

    # 1) In-process official validator (Draft 2020-12 + catalog_native_v6)
    in_proc = validate_v6_record(record)
    assert in_proc.passed, f"In-process official validation failed: {in_proc.all_errors}"
    assert all(v == "pass" for v in in_proc.module_attribution.values())

    # 2) Subprocess official CLI validator (`vendor/alabaster-v6-complete-contract/validate_response.py`)
    out_file = tmp_path / f"{fixture_file}.v6.json"
    out_file.write_text(json.dumps(record, indent=2), encoding="utf-8")
    cli_res = run_official_validator_cli([out_file])
    assert cli_res.returncode == 0, f"Official CLI rejected: {cli_res.stdout}\n{cli_res.stderr}"
    assert cli_res.passed
    assert cli_res.results and cli_res.results[0]["status"] == "passed"


# ---------------------------------------------------------------------------
# 2. Anti-self-verification variant completeness gate
# ---------------------------------------------------------------------------


def test_anti_self_verification_rejects_shopify_8_vs_10_mismatch_in_skip_ledger(
    tmp_path: Path,
) -> None:
    raw = json.loads((FIXTURES_DIR / "02_shopify_incomplete_mismatch.json").read_text())

    def handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if u.endswith("/robots.txt"):
            return httpx.Response(404)
        if u.endswith(".js"):
            return httpx.Response(200, json=raw["shopify_js"])
        if u.endswith(".json"):
            return httpx.Response(200, json=raw["shopify_json"])
        return httpx.Response(200, text=raw["html"])

    client = httpx.Client(transport=httpx.MockTransport(handler))
    fetcher = LiveHttpFetcher(timeout_s=5.0, client=client)
    output = run_acquire_urls(urls=[raw["url"]], out_dir=tmp_path, fetcher=fetcher)

    assert len(output.records) == 0
    ledger = json.loads((tmp_path / "run_ledger.json").read_text())
    assert ledger["summary"]["accepted_count"] == 0
    assert ledger["summary"]["skipped_count"] == 1
    assert ledger["summary"]["skip_reasons"] == {"unverified_variant_completeness": 1}
    assert ledger["candidates"][0]["skip_reason"] == "unverified_variant_completeness"
    assert "8 variants" in ledger["candidates"][0]["skip_detail"]
    assert "10 variants" in ledger["candidates"][0]["skip_detail"]


def test_anti_self_verification_rejects_shopify_with_no_independent_source() -> None:
    snap = _load_snapshot_fixture("01_shopify_multi_variant.json")
    # Remove .json AND remove ShopifyAnalytics/JSON-LD from HTML -> no independent cross-check!
    stripped = replace(
        snap,
        shopify_json=None,
        shopify_json_url=None,
        html_text=(
            '<html lang="en-US"><head><script>Shopify.country="US"; '
            'Shopify.currency={"active":"USD"};</script></head>'
            '<body class="shopify-section"></body></html>'
        ),
    )
    with pytest.raises(CandidateSkipError) as exc_info:
        parse_snapshot_to_ir(stripped)
    assert exc_info.value.reason == "unverified_variant_completeness"


def test_anti_self_verification_rejects_jsonld_singleton_with_html_variant_picker() -> None:
    snap = _load_snapshot_fixture("06_jsonld_unverified_dom_picker.json")
    with pytest.raises(CandidateSkipError) as exc_info:
        parse_snapshot_to_ir(snap)
    assert exc_info.value.reason == "unverified_variant_completeness"


# ---------------------------------------------------------------------------
# 3. Hard US/USD gate (zero currency conversion)
# ---------------------------------------------------------------------------


def test_non_usd_currency_is_skipped_with_zero_conversion() -> None:
    snap = _load_snapshot_fixture("03_shopify_non_usd.json")
    with pytest.raises(CandidateSkipError) as exc_info:
        parse_snapshot_to_ir(snap)
    assert exc_info.value.reason == "non_usd_currency"


# ---------------------------------------------------------------------------
# 4. Hard Explicit Stock gate (zero inference)
# ---------------------------------------------------------------------------


def test_missing_explicit_stock_jsonld_is_skipped() -> None:
    snap = _load_snapshot_fixture("05_jsonld_missing_stock.json")
    with pytest.raises(CandidateSkipError) as exc_info:
        parse_snapshot_to_ir(snap)
    assert exc_info.value.reason == "missing_explicit_stock"


def test_missing_explicit_stock_shopify_is_skipped() -> None:
    snap = _load_snapshot_fixture("01_shopify_multi_variant.json")
    js_copy = json.loads(json.dumps(snap.shopify_js))
    del js_copy["variants"][1]["available"]
    broken = replace(snap, shopify_js=js_copy)
    with pytest.raises(CandidateSkipError) as exc_info:
        parse_snapshot_to_ir(broken)
    assert exc_info.value.reason == "missing_explicit_stock"


# ---------------------------------------------------------------------------
# 5. Ungrounded IR field programmatically rejected
# ---------------------------------------------------------------------------


def test_ungrounded_ir_field_missing_or_mismatched_pointer_is_rejected() -> None:
    snap = _load_snapshot_fixture("01_shopify_multi_variant.json")
    ir = parse_snapshot_to_ir(snap)

    # Case A: missing EvidencePointer (raw string instead of GroundedValue)
    bad_ir_missing = replace(ir, brand="Injected Brand")  # type: ignore[arg-type]
    with pytest.raises(UngroundedFieldError) as exc_a:
        assemble_v6_response(bad_ir_missing)
    assert exc_a.value.field_path == "brand"

    # Case B: mismatched snapshot_sha256 in EvidencePointer
    wrong_sha = "0" * 64
    bad_pointer = EvidencePointer(
        snapshot_sha256=wrong_sha,
        source_url="https://www.northridgegoods.example/products/merino-everyday-crewneck",
        locator="shopify_js:/title",
        excerpt="Merino Everyday Crewneck",
    )
    bad_ir_sha = replace(ir, title=GroundedValue(value=ir.title.value, evidence=bad_pointer))
    with pytest.raises(UngroundedFieldError) as exc_b:
        assemble_v6_response(bad_ir_sha)
    assert exc_b.value.field_path == "title"
    assert "does not match" in str(exc_b.value)

    # Case C: empty locator
    empty_loc_pointer = EvidencePointer(
        snapshot_sha256=ir.snapshot_sha256,
        source_url="https://www.northridgegoods.example/products/merino-everyday-crewneck",
        locator="   ",
        excerpt="excerpt",
    )
    bad_ir_loc = replace(
        ir,
        highlights=[GroundedValue(value="Fabricated highlight", evidence=empty_loc_pointer)],
    )
    with pytest.raises(UngroundedFieldError) as exc_c:
        assemble_v6_response(bad_ir_loc)
    assert exc_c.value.field_path == "highlights[0]"


# ---------------------------------------------------------------------------
# 6. Disputed V6 fields & formatting rules
# ---------------------------------------------------------------------------


def test_disputed_v6_fields_strict_contract() -> None:
    # Unmappable option role -> SKIPPED, never silently defaulted to "other"
    snap_bad = _load_snapshot_fixture("07_shopify_unmappable_option.json")
    with pytest.raises(CandidateSkipError) as exc_info:
        parse_snapshot_to_ir(snap_bad)
    assert exc_info.value.reason == "unmappable_option_kind"

    # Accepted product: purchasable omitted (never null), customer_option is bool, label key present
    snap_ok = _load_snapshot_fixture("01_shopify_multi_variant.json")
    record = assemble_v6_response(parse_snapshot_to_ir(snap_ok))
    for opt in record["options"]:
        assert isinstance(opt["customer_option"], bool)
        assert "label" in opt
        assert opt["kind"] in {"color", "size"}
    for var in record["variants"]:
        assert "purchasable" not in var
        assert "catalog_format" not in var

    # Markdown table rows in description must NEVER be serialized into fit_notes
    js_with_table = json.loads(json.dumps(snap_ok.shopify_js))
    js_with_table["description"] = (
        "<p>| Garment measurements (in / cm) | S | M | L |</p>"
        "<p>Relaxed fit, true to size.</p>"
    )
    snap_table = replace(snap_ok, shopify_js=js_with_table)
    rec_table = assemble_v6_response(parse_snapshot_to_ir(snap_table))
    size_fit = next(
        s for s in rec_table["product_page_v6"]["sections"] if s["id"] == "size_and_fit"
    )
    fit_group = next(g for g in size_fit["groups"] if g["id"] == "fit_notes")
    for block in fit_group["blocks"]:
        assert "|" not in block["text"]
    assert validate_v6_record(rec_table).passed


# ---------------------------------------------------------------------------
# 7. Strict `common` vs `selected` isolation
# ---------------------------------------------------------------------------


def test_strict_common_vs_selected_isolation() -> None:
    snap = _load_snapshot_fixture("01_shopify_multi_variant.json")
    ir = parse_snapshot_to_ir(snap)
    ev = EvidencePointer(
        snapshot_sha256=ir.snapshot_sha256,
        source_url=ir.product_url.value,
        locator="test:scoped_fact",
        excerpt="Charcoal: Heathered charcoal yarn; Size S: Chest 40 in laid flat",
    )
    # Add a variant-scoped attribute and a variant-scoped measurement
    ir.attributes.append(
        AttributeIR(
            name="Finish Note",
            value="Heathered charcoal yarn",
            kind="finish",
            applies_to_options={"Color": "Charcoal"},
            evidence=ev,
        )
    )
    ir.measurements.append(
        MeasurementIR(
            label="Chest",
            subject="garment",
            value=40.0,
            min_value=None,
            max_value=None,
            unit="in",
            method="laid flat",
            applies_to_options={"Size": "S"},
            evidence=ev,
        )
    )

    record = assemble_v6_response(ir)
    assert validate_v6_record(record).passed
    page = record["product_page_v6"]
    assert page["selected_options"] == {"Color": "Charcoal", "Size": "S"}

    # Check specifications: selected has Color=Charcoal, UPC, SKU, Finish Note, Chest=40 in
    sel_specs = next(s for s in page["sections"] if s["id"] == "specifications")
    com_specs = next(s for s in page["common_sections"] if s["id"] == "specifications")

    def _rows_by_key(spec_section: dict[str, Any], tab_id: str) -> dict[str, dict[str, Any]]:
        tab = next(g for g in spec_section["groups"] if g["id"] == tab_id)
        return {b["key"]: b for b in tab["blocks"]}

    # 1) Multi-color product: Color is known in selected, unknown in common!
    assert _rows_by_key(sel_specs, "style")["color"]["status"] == "known"
    assert _rows_by_key(sel_specs, "style")["color"]["value"] == "Charcoal"
    assert _rows_by_key(com_specs, "style")["color"]["status"] == "unknown"

    # 2) Scoped attribute Finish Note stays in selected, NEVER leaks into common!
    assert "extra_finish_note" in _rows_by_key(sel_specs, "style")
    assert "extra_finish_note" not in _rows_by_key(com_specs, "style")

    # 3) Per-variant SKU and UPC stay in selected, NEVER leak into common!
    assert _rows_by_key(sel_specs, "item_details")["upc"]["status"] == "known"
    assert _rows_by_key(sel_specs, "item_details")["upc"]["value"] == "019000100001"
    assert _rows_by_key(com_specs, "item_details")["upc"]["status"] == "unknown"
    assert "extra_sku" in _rows_by_key(sel_specs, "item_details")
    assert "extra_sku" not in _rows_by_key(com_specs, "item_details")

    # 4) Product-wide Brand Name is known in BOTH selected and common!
    assert _rows_by_key(sel_specs, "item_details")["brand_name"]["value"] == "Northridge"
    assert _rows_by_key(com_specs, "item_details")["brand_name"]["value"] == "Northridge"

    # 5) Size-scoped Chest measurement stays in selected Size & Fit, NEVER leaks into common!
    sel_sf = next(s for s in page["sections"] if s["id"] == "size_and_fit")
    com_sf = next(s for s in page["common_sections"] if s["id"] == "size_and_fit")
    sel_meas_labels = {
        b["label"] for g in sel_sf["groups"] if g["id"] == "measurements" for b in g["blocks"]
    }
    com_meas_labels = {
        b["label"] for g in com_sf["groups"] if g["id"] == "measurements" for b in g["blocks"]
    }
    assert "Chest" in sel_meas_labels
    assert "Chest" not in com_meas_labels
    assert "Back Length" in sel_meas_labels and "Back Length" in com_meas_labels

    # 6) Color-specific image (charcoal.jpg) is in selected media, NOT in common media!
    # Only the independently shared product-level hero image appears in common media.
    sel_media = next(s for s in page["sections"] if s["id"] == "media")
    com_media = next(s for s in page["common_sections"] if s["id"] == "media")
    sel_urls = [b["image"]["url"] for g in sel_media["groups"] for b in g["blocks"]]
    com_urls = [b["image"]["url"] for g in com_media["groups"] for b in g["blocks"]]
    assert sel_media["content_status"]["images"] == "provided"
    assert any("charcoal.jpg" in u for u in sel_urls)
    assert all("charcoal.jpg" not in u and "forest.jpg" not in u for u in com_urls)
    assert com_urls == ["https://cdn.shopify.com/s/files/1/0001/shared-hero.jpg"]


# ---------------------------------------------------------------------------
# 8. Budget guards, timeout, Skip Ledger, ProviderNotConfiguredError & eval-offline
# ---------------------------------------------------------------------------


def test_provider_not_configured_raises_never_falls_back_to_fixtures() -> None:
    empty_env: dict[str, str] = {}
    for name in ("openai", "gemini", "anthropic"):
        with pytest.raises(ProviderNotConfiguredError) as exc_info:
            get_discovery_provider(name, env=empty_env)
        assert "API_KEY" in str(exc_info.value)


def test_query_expansion_canonicalization_and_rrf() -> None:
    sub_qs = expand_us_shopping_queries("Allbirds Wool Runner", round_index=0)
    assert 3 <= len(sub_qs) <= 5
    assert all("Allbirds Wool Runner" in q for q in sub_qs)

    u1 = canonicalize_url("http://www.Shop.com/products/shoe/?utm_source=x&variant=123#top")
    u2 = canonicalize_url("https://www.shop.com/products/shoe")
    assert u1 == u2

    hits = [
        SearchHit("https://reddit.com/r/shoes/1", "Reddit", "", 1, sub_qs[0], "mock"),
        SearchHit("https://shop.example/products/a?utm_medium=cpc", "A", "", 1, sub_qs[0], "mock"),
        SearchHit("https://shop.example/products/b", "B", "", 2, sub_qs[0], "mock"),
        SearchHit("https://shop.example/products/a?variant=99", "A", "", 2, sub_qs[1], "mock"),
    ]
    ranked, filtered = reciprocal_rank_fusion(hits)
    assert len(filtered) == 1 and filtered[0]["reason"] == "non_merchant_domain"
    assert [c.canonical_url for c in ranked] == [
        "https://shop.example/products/a",
        "https://shop.example/products/b",
    ]
    assert ranked[0].rrf_score > ranked[1].rrf_score


class _FakeProvider(DiscoveryProvider):
    name = "fake_live"

    def __init__(self, urls: list[str]) -> None:
        self._urls = urls

    def search(self, sub_query: str, *, max_results: int = 10, timeout_s: float = 15.0) -> list[SearchHit]:
        return [
            SearchHit(url=u, title=f"Hit {i}", snippet="", rank=i, sub_query=sub_query, provider=self.name)
            for i, u in enumerate(self._urls[:max_results], start=1)
        ]


def test_budget_guards_timeout_and_skip_ledger_transparency(tmp_path: Path) -> None:
    urls = [
        "https://store1.example/products/timeout-item",
        "https://store2.example/products/blocked-item",
        "https://store3.example/products/over-budget-item",
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if u.endswith("/robots.txt"):
            return httpx.Response(404)
        if "timeout-item" in u:
            raise httpx.ReadTimeout("simulated per-site timeout")
        if "blocked-item" in u:
            return httpx.Response(403, text="Forbidden")
        return httpx.Response(200, text="<html></html>")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    fetcher = LiveHttpFetcher(timeout_s=0.5, client=client)
    budget = BudgetConfig(
        max_results=5, max_candidates=2, max_discovery_rounds=1, per_site_timeout_s=0.5
    )

    output = run_live_search(
        query="merino crewneck",
        provider_name="openai",
        budget=budget,
        out_dir=tmp_path,
        provider=_FakeProvider(urls),
        fetcher=fetcher,
    )
    assert len(output.records) == 0
    ledger = json.loads((tmp_path / "run_ledger.json").read_text())
    reasons = [c["skip_reason"] for c in ledger["candidates"]]
    assert reasons == ["http_timeout", "http_403_blocked", "budget_exhausted"]
    assert (tmp_path / "summary.md").exists()
    assert (tmp_path / "results.json").exists()


def test_eval_offline_ci_passes_all_frozen_fixtures(tmp_path: Path) -> None:
    report = run_eval_offline(FIXTURES_DIR, out_dir=tmp_path)
    assert report["total_cases"] == 8
    assert report["all_passed"], json.dumps(report, indent=2)
    assert (tmp_path / "eval_offline_report.json").exists()
