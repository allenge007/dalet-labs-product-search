"""Tests for the local loopback-only stdlib web demo server."""

from __future__ import annotations

import json
from pathlib import Path
import re
import threading
import urllib.request

import pytest

from dalet_search.web import create_demo_server


def test_demo_server_refuses_non_loopback_host() -> None:
    with pytest.raises(ValueError, match="loopback"):
        create_demo_server(host="0.0.0.0", port=0)


def test_demo_server_endpoints_english_ui_and_zero_secret_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_secret = "demo-dummy-api-token-do-not-leak-9999"
    monkeypatch.setenv("OPENAI_API_KEY", fake_secret)

    server = create_demo_server(
        host="127.0.0.1",
        port=0,
        use_magpie_oai=False,
        sample_dir=tmp_path,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base = f"http://127.0.0.1:{port}"

        # 1. GET / returns 200 English-only HTML, no CJK mixing, no No Image placeholder, zero secrets
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "Dalet Product Search" in html
            assert "Live Search" in html
            assert "Offline Fixtures" in html
            assert "Passes official schema" in html
            assert "Technical details &amp; official V6 JSON" in html
            assert fake_secret not in html
            assert "No Image" not in html
            assert "validate_response.py" not in html
            assert re.search(r"[\u4e00-\u9fff]", html) is None

        # 2. GET /api/status returns non-secret readiness metadata only
        with urllib.request.urlopen(f"{base}/api/status", timeout=5) as resp:
            assert resp.status == 200
            raw_status = resp.read().decode("utf-8")
            assert fake_secret not in raw_status
            status = json.loads(raw_status)
            assert status["ok"] is True
            assert status["live_search_ready"] is True
            assert status["key_source"] == "env"
            assert status["model"] == "gpt-6-luna"
            assert "api_key" not in status

        # 3. GET /api/fixtures returns all 8 fixtures with human-readable labels & official CLI pass
        with urllib.request.urlopen(f"{base}/api/fixtures", timeout=15) as resp:
            assert resp.status == 200
            raw_fix = resp.read().decode("utf-8")
            assert fake_secret not in raw_fix
            fix = json.loads(raw_fix)
            assert fix["total_fixtures"] == 8
            assert fix["matched_count"] == 8
            assert fix["accepted_count"] == 2
            assert fix["skipped_count"] == 6
            assert fix["official_cli_passed"] is True
            assert fix["official_cli_returncode"] == 0
            assert all(f.get("display_label") for f in fix["fixtures"])
            # Offline .example fixture images should be omitted cleanly (no broken thumbs)
            for f in fix["fixtures"]:
                if f["product"]:
                    assert f["product"]["hero_image_url"] is None
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_demo_server_separates_search_errors_from_skipped_stores(tmp_path: Path) -> None:
    sample_payload = {
        "mode": "live",
        "query": "men's organic cotton t-shirt",
        "provider": "openai",
        "model": "gpt-4o-mini",
        "elapsed_s": 41.3,
        "budget": {"max_results": 5, "max_candidates": 20, "max_discovery_rounds": 2},
        "discovered_urls_count": 18,
        "official_cli_passed": True,
        "official_cli_returncode": 0,
        "summary": {"candidates_evaluated": 18, "accepted_count": 2, "skipped_count": 21},
        "products": [],
        "skip_ledger": [
            {
                "url": "subquery://men's organic cotton t-shirt buy online US store",
                "http_status": 500,
                "skip_reason": "discovery_subquery_error",
                "detail": "Server error 500",
            },
            {
                "url": "https://www.gap.com/browse/product.do?pid=1194945012",
                "http_status": 200,
                "skip_reason": "unverified_variant_completeness",
                "detail": "Missing DOM IDs",
            },
            {
                "url": "https://www.everlane.com/products/mens-classic-tee-white",
                "http_status": 429,
                "skip_reason": "http_429_rate_limited",
                "detail": "HTTP 429",
            },
        ],
    }
    (tmp_path / "latest_live.json").write_text(json.dumps(sample_payload), encoding="utf-8")

    server = create_demo_server(host="127.0.0.1", port=0, sample_dir=tmp_path)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/latest-live", timeout=5) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["available"] is True
            live = data["data"]
            assert live["summary"]["search_errors_count"] == 1
            assert live["summary"]["skipped_stores_count"] == 2
            assert live["search_errors"][0]["sub_query"] == "men's organic cotton t-shirt buy online US store"
            assert live["skipped_stores"][0]["display_name"] == "gap.com · Product #1194945012"
            assert live["skipped_stores"][1]["display_name"] == "everlane.com · Mens Classic Tee White"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_demo_server_csrf_origin_content_type_and_malformed_key_protection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from http.client import HTTPConnection

    bad_marker = "canary-secret-token-xyz987"
    monkeypatch.setenv("OPENAI_API_KEY", f"{bad_marker}\ninvalid")

    server = create_demo_server(host="127.0.0.1", port=0, sample_dir=tmp_path)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def post(headers: dict[str, str], payload: str) -> tuple[int, str]:
        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("POST", "/api/search", payload, headers=headers)
            resp = conn.getresponse()
            return resp.status, resp.read().decode("utf-8")
        finally:
            conn.close()

    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        m = re.search(r'const DEMO_CSRF_TOKEN = "([^"]+)";', html)
        assert m is not None
        token = m.group(1)
        body = json.dumps({"query": "boots"})

        # 1. Cross-origin text/plain POST without token -> 403
        st1, _ = post(
            {"Host": f"127.0.0.1:{port}", "Content-Type": "text/plain", "Origin": "https://evil.example"},
            body,
        )
        assert st1 == 403

        # 2. Missing CSRF token even with application/json -> 403
        st2, _ = post({"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"}, body)
        assert st2 == 403

        # 3. Cross-origin Origin header even with valid token -> 403
        st3, _ = post(
            {
                "Host": f"127.0.0.1:{port}",
                "Content-Type": "application/json",
                "Origin": "https://evil.example",
                "X-Demo-Token": token,
            },
            body,
        )
        assert st3 == 403

        # 4. Non-loopback Host header -> 403
        st4, _ = post(
            {
                "Host": "evil.example:8765",
                "Content-Type": "application/json",
                "X-Demo-Token": token,
            },
            body,
        )
        assert st4 == 403

        # 5. Valid same-origin POST with malformed key -> 400 with ZERO key leakage
        st5, raw5 = post(
            {
                "Host": f"127.0.0.1:{port}",
                "Content-Type": "application/json",
                "Origin": f"http://127.0.0.1:{port}",
                "X-Demo-Token": token,
            },
            body,
        )
        assert st5 == 400
        assert bad_marker not in raw5
        assert not (tmp_path / "latest_live.json").exists()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_demo_duplicate_provenance_preorder_counts_and_url_scheme_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dalet_search.web import jobs as demo
    from dalet_search.acquisition import LiveHttpFetcher, compute_snapshot_sha256, parse_snapshot_to_ir, SnapshotBundle
    from dalet_search.discovery import DiscoveryProvider
    from dalet_search.models import BudgetConfig, SearchHit, utc_now_iso
    from dalet_search.pipeline import run_live_search
    from dalet_search.contract.v6_assembler import assemble_v6_response
    import httpx

    fixtures = Path(__file__).resolve().parent / "fixtures"
    raw01 = json.loads((fixtures / "01_shopify_multi_variant.json").read_text(encoding="utf-8"))

    class _DupProv(DiscoveryProvider):
        name = "dup"

        def search(self, sub_query: str, *, max_results: int = 10, timeout_s: float = 15.0) -> list[SearchHit]:
            return [
                SearchHit("https://shop.example/products/tee", "A", "", 1, sub_query, self.name),
                SearchHit("https://shop.example/collections/tees/products/tee", "B", "", 2, sub_query, self.name),
            ]

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/robots.txt":
            return httpx.Response(404)
        if req.url.path.endswith(".js"):
            return httpx.Response(200, json=raw01["shopify_js"])
        if req.url.path.endswith(".json"):
            return httpx.Response(200, json=raw01["shopify_json"])
        html = raw01["html"] + ("<!-- dup -->" if "/collections/" in req.url.path else "")
        return httpx.Response(200, text=html)

    with httpx.Client(transport=httpx.MockTransport(handler)) as c:
        out = run_live_search(
            query="tee",
            provider_name="openai",
            provider=_DupProv(),
            fetcher=LiveHttpFetcher(client=c),
            budget=BudgetConfig(max_results=5, max_candidates=5, max_discovery_rounds=1),
        )

    monkeypatch.setattr(demo, "run_live_search", lambda **kw: out)
    payload = demo.execute_live_demo_search(query="tee", api_key="dummy-valid-token")
    card = payload["products"][0]
    accepted_entry = next(e for e in out.ledger.candidates if e.outcome == "accepted")
    assert card["snapshot_sha256"] == accepted_entry.snapshot_sha256
    assert card["snapshot_sha256"] == card["source_modules"]["variants"]["asset_set_id"]

    # Blocker 7: preorder variant must NOT be collapsed into "all in stock"
    raw04 = json.loads((fixtures / "04_jsonld_product_group.json").read_text(encoding="utf-8"))
    html_pre = raw04["html"].replace("OutOfStock", "PreOrder")
    snap = SnapshotBundle(
        requested_url=raw04["url"],
        final_url=raw04["url"],
        http_status=200,
        observed_at=utc_now_iso(),
        snapshot_sha256=compute_snapshot_sha256(html_pre.encode("utf-8")),
        html_text=html_pre,
    )
    rec04 = assemble_v6_response(parse_snapshot_to_ir(snap))
    card04 = demo._summarize_product_card(
        rec04, completeness_source="html_dom_variant_ids", snapshot_sha256=snap.snapshot_sha256, cli_status="passed"
    )
    assert card04["variant_count"] == 2
    assert card04["in_stock_count"] == 1
    assert card04["preorder_count"] == 1
    assert card04["sold_out_count"] == 0

    # Nit: cached non-HTTP(S) URLs stripped cleanly
    norm = demo._normalize_live_payload(
        {
            "products": [{"product_url": "javascript:alert(1)", "variants": []}],
            "skipped_stores": [{"url": "javascript:alert(2)", "skip_reason": "http_403_blocked"}],
            "search_errors": [],
        }
    )
    assert norm["products"][0]["product_url"] == ""
    assert norm["skipped_stores"][0]["url"] == ""


def test_r2_b1_legacy_cache_sanitized_on_load_and_magpie_500_never_leaks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from http.client import HTTPConnection
    from dalet_search.web import jobs as demo

    marker = "synthetic-canary-token-r2b1"
    cache_file = tmp_path / "latest_live.json"
    cache_file.write_text(
        json.dumps(
            {
                "mode": "live",
                "query": "boots",
                "products": [],
                "skipped_stores": [],
                "search_errors": [
                    {"detail": f"Illegal header value b'Bearer {marker}\\ninvalid'"}
                ],
            }
        ),
        encoding="utf-8",
    )

    server = create_demo_server(host="127.0.0.1", port=0, sample_dir=tmp_path)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. Legacy cache with raw header leak is sanitized in response AND overwritten on disk
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/latest-live", timeout=5) as resp:
            body = resp.read().decode("utf-8")
        assert resp.status == 200
        assert marker not in body
        assert marker not in cache_file.read_text(encoding="utf-8")

        # 2. Outer HTTP 500 with mocked magpie_memory key never echoes exception text
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        token = re.search(r'const DEMO_CSRF_TOKEN = "([^"]+)";', html).group(1)

        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setattr(demo, "resolve_openai_key_in_memory", lambda **kw: (marker, "magpie_memory"))

        def _boom(**kw):
            raise RuntimeError(f"unexpected upstream failure with {marker}")

        monkeypatch.setattr(demo, "execute_live_demo_search", _boom)

        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request(
                "POST",
                "/api/search",
                json.dumps({"query": "boots"}),
                headers={
                    "Host": f"127.0.0.1:{port}",
                    "Content-Type": "application/json",
                    "Origin": f"http://127.0.0.1:{port}",
                    "X-Demo-Token": token,
                },
            )
            r = conn.getresponse()
            err_body = r.read().decode("utf-8")
        finally:
            conn.close()
        assert r.status == 500
        assert marker not in err_body
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_r2_b3_same_origin_rejects_loopback_hostname_alias_with_valid_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from http.client import HTTPConnection
    from dalet_search.web import jobs as demo

    server = create_demo_server(host="127.0.0.1", port=0, sample_dir=tmp_path)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    called = {"n": 0}

    def _fake_run_live(self, **kw):
        called["n"] += 1
        return {"ok": True}

    monkeypatch.setattr(demo.DemoState, "run_live", _fake_run_live)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        token = re.search(r'const DEMO_CSRF_TOKEN = "([^"]+)";', html).group(1)

        for hdr_name, hdr_val in [
            ("Origin", f"http://localhost:{port}"),
            ("Referer", f"http://localhost:{port}/"),
        ]:
            conn = HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                conn.request(
                    "POST",
                    "/api/search",
                    json.dumps({"query": "boots"}),
                    headers={
                        "Host": f"127.0.0.1:{port}",
                        "Content-Type": "application/json",
                        "X-Demo-Token": token,
                        hdr_name: hdr_val,
                    },
                )
                r = conn.getresponse()
                r.read()
            finally:
                conn.close()
            assert r.status == 403
        assert called["n"] == 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
