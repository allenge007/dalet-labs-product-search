"""Offline unit tests for v3.0: dual-track semantic intent, streaming Stage 2,
zero-pollution multimodal rerank, SSRF-safe image download, and Demo UI v3 async jobs.

Zero live network calls and zero real API keys.
"""

from __future__ import annotations

import base64
from http.client import HTTPConnection
import json
from pathlib import Path
import re
import struct
import threading
import time
from typing import Any
import urllib.request
import zlib

import httpx
import pytest

from dalet_search.web import jobs as web_jobs, server as web_server
from dalet_search.acquisition import LiveHttpFetcher
from dalet_search.cli import build_parser
from dalet_search.discovery import (
    DiscoveryProvider,
    OpenAIWebSearchProvider,
    expand_semantic_intent_openai,
)
from dalet_search.models import (
    BudgetConfig,
    ReferenceImage,
    SearchHit,
    decode_reference_image_base64,
    validate_reference_image,
)
from dalet_search.pipeline import run_live_search
from dalet_search.rerank import rerank_verified_products
from dalet_search.contract.v6_assembler import assemble_v6_response

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"

def _build_tiny_png() -> bytes:
    """Build a valid 1x1 red PNG dynamically in memory (zero committed base64 image literals)."""
    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00\xff\x00\x00")
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


# Dynamically generated minimal 1x1 PNG and minimal JPEG/WEBP magic headers for offline tests
_TINY_PNG = _build_tiny_png()
_TINY_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"
_TINY_WEBP = b"RIFF\x1a\x00\x00\x00WEBPVP8 \x0e\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"


def _load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def _make_verified_record(
    fixture_name: str,
    *,
    title_override: str | None = None,
    item_code_override: str | None = None,
    all_sold_out: bool = False,
    hero_url: str | None = None,
) -> dict[str, Any]:
    from dalet_search.acquisition import SnapshotBundle, compute_snapshot_sha256, parse_snapshot_to_ir
    from dalet_search.models import utc_now_iso

    raw = _load_fixture(fixture_name)
    html_text = raw["html"]
    js_obj = raw.get("shopify_js")
    json_obj = raw.get("shopify_json")
    snap = SnapshotBundle(
        requested_url=raw["url"],
        final_url=raw.get("final_url") or raw["url"],
        http_status=200,
        observed_at=utc_now_iso(),
        snapshot_sha256=compute_snapshot_sha256(html_text.encode("utf-8")),
        html_text=html_text,
        shopify_js=js_obj,
        shopify_js_url=raw.get("shopify_js_url"),
        shopify_json=json_obj,
        shopify_json_url=raw.get("shopify_json_url"),
    )
    rec = assemble_v6_response(parse_snapshot_to_ir(snap))
    if title_override:
        rec["title"] = title_override
    if item_code_override:
        rec["item_code"] = item_code_override
    if all_sold_out:
        for v in rec["variants"]:
            v["availability"] = "out_of_stock"
    if hero_url is not None:
        rec["images"] = [{"url": hero_url, "alt": rec["title"]}]
    return rec


# ---------------------------------------------------------------------------
# 1. Image Magic-Byte & Size Validation (In-Memory Only)
# ---------------------------------------------------------------------------


def test_v3_reference_image_validation_magic_bytes_and_4mb_limit() -> None:
    assert validate_reference_image(_TINY_PNG).mime_type == "image/png"
    assert validate_reference_image(_TINY_JPEG).mime_type == "image/jpeg"
    assert validate_reference_image(_TINY_WEBP).mime_type == "image/webp"

    data_url = f"data:image/png;base64,{base64.b64encode(_TINY_PNG).decode('ascii')}"
    decoded = decode_reference_image_base64(data_url)
    assert decoded.mime_type == "image/png" and decoded.data == _TINY_PNG

    # Fake image extension / SVG / HTML payload must be rejected
    with pytest.raises(ValueError, match="Unsupported image format"):
        validate_reference_image(b"<svg xmlns='http://www.w3.org/2000/svg'></svg>")

    # Oversize > 4 MB rejected cleanly
    oversized = _TINY_PNG + (b"\x00" * (4 * 1024 * 1024 + 10))
    with pytest.raises(ValueError, match="4 MB"):
        validate_reference_image(oversized)


# ---------------------------------------------------------------------------
# 2. Semantic Intent Expansion + 2.5s Timeout Fallback + Image Query Mode
# ---------------------------------------------------------------------------


def test_v3_semantic_intent_expansion_and_timeout_fallback() -> None:
    def ok_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": json.dumps(
                                    {
                                        "intent_summary": "Red-toned US apparel across knitwear, dresses, and tops.",
                                        "sub_queries": [
                                            "burgundy merino wool sweater US brand store",
                                            "crimson midi dress US online retailer USD",
                                            "scarlet linen button down shirt US boutique",
                                        ],
                                    }
                                ),
                            }
                        ],
                    }
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(ok_handler)) as c:
        res = expand_semantic_intent_openai(
            query="red clothes", api_key="dummy-valid-key", client=c
        )
    assert res.query_mode == "text_semantic"
    assert not res.used_fallback
    assert len(res.sub_queries) == 3
    assert any("burgundy" in q for q in res.sub_queries)
    assert any("crimson" in q for q in res.sub_queries)

    # Timeout fallback seamlessly returns deterministic queries and records fallback_reason
    def timeout_handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("intent timed out at 2.5s")

    with httpx.Client(transport=httpx.MockTransport(timeout_handler)) as c:
        fb = expand_semantic_intent_openai(
            query="red clothes", api_key="dummy-valid-key", timeout_s=0.2, client=c
        )
    assert fb.query_mode == "text_fallback"
    assert fb.used_fallback is True
    assert fb.fallback_reason and "ReadTimeout" in fb.fallback_reason
    assert len(fb.sub_queries) == 3

    # Image-to-query description mode tags query_mode="image_description_search"
    def img_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        # Confirm input_image was actually sent
        contents = body["input"][0]["content"]
        assert any(part.get("type") == "input_image" for part in contents)
        return httpx.Response(
            200,
            json={
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": json.dumps(
                                    {
                                        "intent_summary": "Deep garnet ribbed crewneck cashmere sweater.",
                                        "sub_queries": [
                                            "garnet ribbed cashmere crewneck sweater US store",
                                            "burgundy knit crewneck sweater US brand USD",
                                            "wine red wool pullover sweater US boutique",
                                        ],
                                    }
                                ),
                            }
                        ],
                    }
                ]
            },
        )

    ref_img = ReferenceImage(data=_TINY_PNG, mime_type="image/png")
    with httpx.Client(transport=httpx.MockTransport(img_handler)) as c:
        img_res = expand_semantic_intent_openai(
            query="under $200",
            api_key="dummy-valid-key",
            reference_image=ref_img,
            timeout_s=4.0,
            client=c,
        )
    assert img_res.query_mode == "image_description_search"
    assert not img_res.used_fallback
    assert len(img_res.sub_queries) == 3


# ---------------------------------------------------------------------------
# 3. SSRF-Safe, Robots-Compliant, Size-Capped Image Fetcher
# ---------------------------------------------------------------------------


def test_v3_fetch_image_bytes_enforces_ssrf_robots_mime_and_size_cap() -> None:
    seen_gets: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        u = str(req.url)
        if req.url.path == "/robots.txt":
            if req.url.host == "disallowed.example":
                return httpx.Response(200, text="User-agent: *\nDisallow: /img/\n")
            return httpx.Response(404)
        seen_gets.append(u)
        if req.url.path == "/img/ok.png":
            return httpx.Response(200, content=_TINY_PNG, headers={"Content-Type": "image/png"})
        if req.url.path == "/img/huge.png":
            big = _TINY_PNG + (b"\x00" * 2048)
            return httpx.Response(200, content=big, headers={"Content-Type": "image/png"})
        if req.url.path == "/img/fake.png":
            return httpx.Response(
                200, content=b"<html>not an image</html>", headers={"Content-Type": "image/png"}
            )
        if req.url.path == "/img/redir-private":
            return httpx.Response(302, headers={"Location": "http://127.0.0.1/secret.png"})
        return httpx.Response(404)

    class _TestImageFetcher(LiveHttpFetcher):
        def _resolve_host_ips(self, hostname: str, port: int) -> list[str]:
            if hostname == "private-dns.example":
                return ["169.254.169.254"]
            return ["93.184.216.34"]  # public IP

    with httpx.Client(transport=httpx.MockTransport(handler)) as c:
        fetcher = _TestImageFetcher(client=c)

        # 1. Public allowed PNG passes
        res = fetcher.fetch_image_bytes("https://cdn.example/img/ok.png", max_bytes=1024)
        assert res is not None and res[1] == "image/png" and res[0] == _TINY_PNG

        # 2. Literal private / loopback / metadata IPs rejected (SSRF)
        assert fetcher.fetch_image_bytes("http://127.0.0.1/img/ok.png") is None
        assert fetcher.fetch_image_bytes("http://169.254.169.254/latest/meta-data") is None
        assert fetcher.fetch_image_bytes("http://10.0.0.5/img/ok.png") is None
        assert fetcher.fetch_image_bytes("http://[::1]/img/ok.png") is None

        # 3. DNS resolving to link-local/private IP rejected (SSRF)
        assert fetcher.fetch_image_bytes("https://private-dns.example/img/ok.png") is None

        # 4. Redirect to loopback IP rejected BEFORE fetching target
        assert fetcher.fetch_image_bytes("https://cdn.example/img/redir-private") is None
        assert not any("127.0.0.1" in u for u in seen_gets)

        # 5. Disallowed by robots.txt rejected BEFORE fetching image
        assert fetcher.fetch_image_bytes("https://disallowed.example/img/ok.png") is None
        assert not any("disallowed.example/img/ok.png" in u for u in seen_gets)

        # 6. Oversize stream (> max_bytes) rejected cleanly
        assert fetcher.fetch_image_bytes("https://cdn.example/img/huge.png", max_bytes=512) is None

        # 7. Spoofed Content-Type with HTML body rejected by magic bytes
        assert fetcher.fetch_image_bytes("https://cdn.example/img/fake.png") is None


# ---------------------------------------------------------------------------
# 4. Zero-Pollution Multimodal Vision Reranker & Automatic Degradation
# ---------------------------------------------------------------------------


def test_v3_rerank_zero_pollution_vision_and_auto_fallback() -> None:
    rec_soldout = _make_verified_record(
        "01_shopify_multi_variant.json",
        title_override="Redwood Green Pine Tee",
        item_code_override="itm_redwood_soldout",
        all_sold_out=True,
        hero_url="https://cdn.example/redwood.png",
    )
    rec_burgundy = _make_verified_record(
        "04_jsonld_product_group.json",
        title_override="Burgundy Merino Sweater",
        item_code_override="itm_burgundy_instock",
        all_sold_out=False,
        hero_url="https://cdn.example/burgundy.png",
    )
    snap_before = {
        rec["item_code"]: json.dumps(rec, sort_keys=True) for rec in (rec_soldout, rec_burgundy)
    }

    class _MockImgFetcher(LiveHttpFetcher):
        def _resolve_host_ips(self, hostname: str, port: int) -> list[str]:
            return ["93.184.216.34"]

    def img_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(200, content=_TINY_PNG, headers={"Content-Type": "image/png"})

    def vision_ok_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        # Vision call must include input_image blocks
        assert any(p.get("type") == "input_image" for p in body["input"][0]["content"])
        return httpx.Response(
            200,
            json={
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": json.dumps(
                                    {
                                        "ranked": [
                                            {
                                                "item_code": "itm_burgundy_instock",
                                                "match_reason": "Deep burgundy shade in stock matching red apparel.",
                                            },
                                            {
                                                "item_code": "itm_redwood_soldout",
                                                "match_reason": "False literal name match (green) and sold out.",
                                            },
                                        ]
                                    }
                                ),
                            }
                        ],
                    }
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(img_handler)) as img_c, httpx.Client(
        transport=httpx.MockTransport(vision_ok_handler)
    ) as llm_c:
        ranked, rr = rerank_verified_products(
            records=[rec_soldout, rec_burgundy],
            query="red clothes",
            max_results=1,
            api_key="dummy-valid-key",
            fetcher=_MockImgFetcher(client=img_c),
            client=llm_c,
        )

    assert rr.rerank_mode == "vision"
    assert rr.images_fetched == 2
    assert [r["item_code"] for r in ranked] == ["itm_burgundy_instock"]
    assert "burgundy" in rr.match_reasons["itm_burgundy_instock"].lower()
    # Hard zero-pollution check: returned record is byte-identical to input V6 JSON
    assert json.dumps(ranked[0], sort_keys=True) == snap_before["itm_burgundy_instock"]

    # Vision timeout -> automatic degradation to text_fallback
    calls = {"n": 0}

    def vision_timeout_then_text_ok(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ReadTimeout("vision timed out")
        return httpx.Response(
            200,
            json={
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": json.dumps(
                                    {
                                        "ranked": [
                                            {
                                                "item_code": "itm_burgundy_instock",
                                                "match_reason": "In-stock burgundy knit.",
                                            }
                                        ]
                                    }
                                ),
                            }
                        ],
                    }
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(img_handler)) as img_c, httpx.Client(
        transport=httpx.MockTransport(vision_timeout_then_text_ok)
    ) as llm_c:
        ranked2, rr2 = rerank_verified_products(
            records=[rec_soldout, rec_burgundy],
            query="red clothes",
            max_results=2,
            api_key="dummy-valid-key",
            fetcher=_MockImgFetcher(client=img_c),
            client=llm_c,
        )
    assert rr2.rerank_mode == "text_fallback"
    assert rr2.fallback_reason and "ReadTimeout" in rr2.fallback_reason
    assert ranked2[0]["item_code"] == "itm_burgundy_instock"

    # Both fail -> heuristic_fallback still puts in-stock ahead of sold-out
    def always_timeout(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("all llm timed out")

    with httpx.Client(transport=httpx.MockTransport(img_handler)) as img_c, httpx.Client(
        transport=httpx.MockTransport(always_timeout)
    ) as llm_c:
        ranked3, rr3 = rerank_verified_products(
            records=[rec_soldout, rec_burgundy],
            query="red clothes",
            max_results=2,
            api_key="dummy-valid-key",
            fetcher=_MockImgFetcher(client=img_c),
            client=llm_c,
        )
    assert rr3.rerank_mode == "heuristic_fallback"
    assert ranked3[0]["item_code"] == "itm_burgundy_instock"


# ---------------------------------------------------------------------------
# 5. Streaming Rolling Stage 2 + Grace Window + CLI Flags
# ---------------------------------------------------------------------------


def test_v3_streaming_stage2_grace_window_and_cli_flags() -> None:
    good_raw = _load_fixture("01_shopify_multi_variant.json")

    class _StreamingProvider(DiscoveryProvider):
        name = "stream_mock"
        supports_concurrency = True
        supports_semantic_intent = False

        def search(
            self, sub_query: str, *, max_results: int = 10, timeout_s: float = 15.0
        ) -> list[SearchHit]:
            return [
                SearchHit(
                    url=f"https://shop{i}.example/products/merino-everyday-crewneck",
                    title=f"Shop {i}",
                    snippet="",
                    rank=i,
                    sub_query=sub_query,
                    provider=self.name,
                )
                for i in range(1, 9)
            ]

    def handler(req: httpx.Request) -> httpx.Response:
        host = (req.url.host or "").removeprefix("www.")
        if req.url.path == "/robots.txt":
            return httpx.Response(404)
        idx = int(host.replace("shop", "").replace(".example", ""))
        time.sleep(0.02 if idx <= 4 else 0.05)
        if req.url.path.endswith(".js"):
            js = json.loads(json.dumps(good_raw["shopify_js"]))
            js["id"] = 8800100 + idx
            return httpx.Response(200, json=js)
        if req.url.path.endswith(".json"):
            jsn = json.loads(json.dumps(good_raw["shopify_json"]))
            jsn["product"]["id"] = 8800100 + idx
            return httpx.Response(200, json=jsn)
        html = good_raw["html"].replace("www.northridgegoods.example", host).replace(
            "northridgegoods.example", host
        )
        return httpx.Response(200, text=html)

    class _ParallelFetcher(LiveHttpFetcher):
        def _get_client(self) -> httpx.Client:
            return httpx.Client(transport=httpx.MockTransport(handler), trust_env=False)

    events: list[str] = []
    out = run_live_search(
        query="merino crewneck",
        provider_name="openai",
        provider=_StreamingProvider(),
        fetcher=_ParallelFetcher(timeout_s=5.0),
        budget=BudgetConfig(max_results=2, max_candidates=10, max_discovery_rounds=1),
        progress_callback=lambda ev: events.append(ev["stage"]),
        grace_window_s=0.15,
    )
    assert len(out.records) == 2
    assert out.ledger.to_dict()["summary"]["accepted_count"] == 2
    assert "total_s" in out.ledger.stage_timings
    assert "verifying" in events

    # CLI flags parse cleanly
    args = build_parser().parse_args(
        ["search", "--query", "red clothes", "--no-vision-rerank", "--max-results", "6"]
    )
    assert args.no_vision_rerank is True
    assert args.max_results == 6
    assert args.timeout == 9.0


# ---------------------------------------------------------------------------
# 6. Demo UI v3 Async /api/search-jobs CSRF + Memory-Only Photo Upload
# ---------------------------------------------------------------------------


def test_v3_demo_async_search_jobs_csrf_image_upload_and_english_ui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "valid-dummy-openai-token-v3")
    server = web_server.create_demo_server(host="127.0.0.1", port=0, sample_dir=tmp_path)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def post_json(path: str, payload: dict[str, Any], headers: dict[str, str]) -> tuple[int, str]:
        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("POST", path, json.dumps(payload), headers=headers)
            r = conn.getresponse()
            return r.status, r.read().decode("utf-8")
        finally:
            conn.close()

    try:
        # 1. Verify Demo UI v3 HTML copy (100% English, honest photo note, Why it matches, visual toggle)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        assert re.search(r"[\u4e00-\u9fff]", html) is None
        assert "Search by image description &amp; visual match (not reverse image search)" in html
        assert "Why it matches:" in html
        assert "Visual image rerank" in html
        token = re.search(r'const DEMO_CSRF_TOKEN = "([^"]+)";', html).group(1)

        # 2. /api/search-jobs enforces identical CSRF + exact same-origin rules
        bad_headers = [
            {"Host": f"127.0.0.1:{port}", "Content-Type": "text/plain", "X-Demo-Token": token},
            {"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"},
            {
                "Host": f"127.0.0.1:{port}",
                "Content-Type": "application/json",
                "Origin": f"http://localhost:{port}",
                "X-Demo-Token": token,
            },
        ]
        for hdrs in bad_headers:
            st, _ = post_json("/api/search-jobs", {"query": "red clothes"}, hdrs)
            assert st == 403

        good_hdrs = {
            "Host": f"127.0.0.1:{port}",
            "Content-Type": "application/json",
            "Origin": f"http://127.0.0.1:{port}",
            "X-Demo-Token": token,
        }

        # 3. Invalid fake image payload rejected with 400
        st_bad_img, _ = post_json(
            "/api/search-jobs",
            {"query": "", "image_base64": base64.b64encode(b"<html>fake</html>").decode("ascii")},
            good_hdrs,
        )
        assert st_bad_img == 400

        # 4. Valid in-memory PNG upload runs async job, reports progress, and NEVER persists image bytes
        seen_ref: dict[str, Any] = {}

        def _mock_exec(**kw: Any) -> dict[str, Any]:
            seen_ref["ref"] = kw.get("reference_image")
            cb = kw.get("progress_callback")
            if cb:
                cb({"stage": "verifying", "message": "Verifying variants (1 of 5 ready)…", "accepted": 1})
            return {
                "mode": "live",
                "query": "Deep burgundy knit sweater",
                "query_mode": "image_description_search",
                "rerank_mode": "vision",
                "stage_timings": {"intent_s": 1.1, "search_and_verify_s": 4.2, "rerank_s": 1.4, "total_s": 6.7},
                "model": "gpt-6-luna",
                "elapsed_s": 6.7,
                "budget": {"max_results": 5, "max_candidates": 30, "max_discovery_rounds": 3},
                "discovered_urls_count": 6,
                "official_cli_passed": True,
                "official_cli_returncode": 0,
                "summary": {"accepted_count": 0, "skipped_stores_count": 0, "search_errors_count": 0},
                "products": [],
                "skipped_stores": [],
                "search_errors": [],
                "rounds": [],
            }

        monkeypatch.setattr(web_jobs, "execute_live_demo_search", _mock_exec)
        png_b64 = base64.b64encode(_TINY_PNG).decode("ascii")
        st_ok, raw_start = post_json(
            "/api/search-jobs",
            {"query": "", "image_base64": f"data:image/png;base64,{png_b64}"},
            good_hdrs,
        )
        assert st_ok == 202
        job_id = json.loads(raw_start)["job_id"]

        # Unauthenticated GET /api/search-jobs/<id> must be rejected with 403
        conn_noauth = HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn_noauth.request("GET", f"/api/search-jobs/{job_id}")
            assert conn_noauth.getresponse().status == 403
        finally:
            conn_noauth.close()

        final_job = None
        for _ in range(30):
            req_poll = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/search-jobs/{job_id}",
                headers={
                    "Content-Type": "application/json",
                    "X-Demo-Token": token,
                    "Origin": f"http://127.0.0.1:{port}",
                },
            )
            with urllib.request.urlopen(req_poll, timeout=5) as resp:
                job_raw = resp.read().decode("utf-8")
                assert png_b64 not in job_raw
                job_obj = json.loads(job_raw)
                if job_obj["status"] == "done":
                    final_job = job_obj
                    break
            time.sleep(0.05)

        assert final_job is not None
        assert isinstance(seen_ref.get("ref"), ReferenceImage)
        assert seen_ref["ref"].mime_type == "image/png"
        cache_txt = (tmp_path / "latest_live.json").read_text(encoding="utf-8")
        assert png_b64 not in cache_txt
        assert "valid-dummy-openai-token-v3" not in cache_txt
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_v3_dual_track_round0_fallback_recorded_in_ledger() -> None:
    good_raw = _load_fixture("01_shopify_multi_variant.json")
    api_calls: list[str] = []

    def openai_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        # Non-search intent call has no "tools" -> simulate 2.5s timeout fallback
        if "tools" not in body:
            api_calls.append("intent")
            raise httpx.ReadTimeout("simulated 2.5s intent timeout")
        api_calls.append("search")
        return httpx.Response(
            200,
            json={
                "output": [
                    {"type": "web_search_call", "status": "completed"},
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": "Found product",
                                "annotations": [
                                    {
                                        "type": "url_citation",
                                        "url": good_raw["url"],
                                        "title": "Merino Crewneck",
                                    }
                                ],
                            }
                        ],
                    },
                ]
            },
        )

    def site_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/robots.txt":
            return httpx.Response(404)
        if req.url.path.endswith(".js"):
            return httpx.Response(200, json=good_raw["shopify_js"])
        if req.url.path.endswith(".json"):
            return httpx.Response(200, json=good_raw["shopify_json"])
        return httpx.Response(200, text=good_raw["html"])

    with httpx.Client(transport=httpx.MockTransport(openai_handler)) as oai_c, httpx.Client(
        transport=httpx.MockTransport(site_handler)
    ) as site_c:
        prov = OpenAIWebSearchProvider("dummy-valid-key", client=oai_c)
        out = run_live_search(
            query="red clothes",
            provider_name="openai",
            provider=prov,
            fetcher=LiveHttpFetcher(client=site_c),
            budget=BudgetConfig(max_results=1, max_candidates=5, max_discovery_rounds=1),
            enable_vision_rerank=False,
        )

    assert "intent" in api_calls and "search" in api_calls
    assert len(out.records) == 1
    ledger_dict = out.ledger.to_dict()
    assert ledger_dict["query_mode"] == "text_fallback"
    assert ledger_dict["intent_expansion_fallback"] and "ReadTimeout" in ledger_dict["intent_expansion_fallback"]


def test_v3_rerank_prunes_surplus_pool_items_cleanly_in_ledger() -> None:
    good_raw = _load_fixture("01_shopify_multi_variant.json")

    class _PoolProvider(DiscoveryProvider):
        name = "pool_mock"
        supports_concurrency = True
        supports_semantic_intent = True
        api_key = "dummy-valid-key"
        model = "gpt-6-luna"
        base_url = "https://api.openai.com/v1/responses"

        def __init__(self, client: httpx.Client) -> None:
            self._client = client

        def search(
            self, sub_query: str, *, max_results: int = 10, timeout_s: float = 15.0
        ) -> list[SearchHit]:
            return [
                SearchHit(
                    url=f"https://store{i}.example/products/merino-everyday-crewneck",
                    title=f"Store {i}",
                    snippet="",
                    rank=i,
                    sub_query=sub_query,
                    provider=self.name,
                )
                for i in range(1, 6)
            ]

    def llm_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        text_in = str(body.get("input", ""))
        if "Decompose" in text_in:
            return httpx.Response(
                200,
                json={
                    "output": [
                        {
                            "type": "message",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": json.dumps(
                                        {"intent_summary": "Sweaters", "sub_queries": ["q1", "q2", "q3"]}
                                    ),
                                }
                            ],
                        }
                    ]
                },
            )
        # Force heuristic fallback on rerank so deterministic top-2 selection runs
        raise httpx.ReadTimeout("rerank timeout")

    def site_handler(req: httpx.Request) -> httpx.Response:
        host = (req.url.host or "").removeprefix("www.")
        if req.url.path == "/robots.txt":
            return httpx.Response(404)
        idx = int(host.replace("store", "").replace(".example", ""))
        if req.url.path.endswith(".js"):
            js = json.loads(json.dumps(good_raw["shopify_js"]))
            js["id"] = 9900100 + idx
            return httpx.Response(200, json=js)
        if req.url.path.endswith(".json"):
            jsn = json.loads(json.dumps(good_raw["shopify_json"]))
            jsn["product"]["id"] = 9900100 + idx
            return httpx.Response(200, json=jsn)
        html = good_raw["html"].replace("www.northridgegoods.example", host).replace(
            "northridgegoods.example", host
        )
        return httpx.Response(200, text=html)

    class _ParallelFetcher(LiveHttpFetcher):
        def _get_client(self) -> httpx.Client:
            return httpx.Client(transport=httpx.MockTransport(site_handler), trust_env=False)

    with httpx.Client(transport=httpx.MockTransport(llm_handler)) as llm_c:
        out = run_live_search(
            query="burgundy sweater",
            provider_name="openai",
            provider=_PoolProvider(llm_c),
            fetcher=_ParallelFetcher(timeout_s=5.0),
            budget=BudgetConfig(max_results=2, max_candidates=10, max_discovery_rounds=1),
            enable_vision_rerank=False,
            grace_window_s=0.3,
        )

    assert len(out.records) == 2
    ledger_dict = out.ledger.to_dict()
    assert ledger_dict["summary"]["accepted_count"] == 2
    assert ledger_dict["rerank_mode"] == "heuristic_fallback"
    assert len(ledger_dict["match_reasons"]) == 2
    # Any surplus verified items above max_results=2 must be cleanly marked rerank_pruned
    pruned = [c for c in out.ledger.candidates if c.skip_reason == "rerank_pruned"]
    assert all(c.outcome == "skipped" and c.item_code is None for c in pruned)


def test_v3_demo_async_job_internal_error_hides_secret_and_returns_generic_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_canary = "canary-async-job-secret-8888"
    monkeypatch.setenv("OPENAI_API_KEY", secret_canary)
    server = web_server.create_demo_server(host="127.0.0.1", port=0, sample_dir=tmp_path)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        token = re.search(r'const DEMO_CSRF_TOKEN = "([^"]+)";', html).group(1)

        def _boom(**kw: Any) -> dict[str, Any]:
            raise RuntimeError(f"boom with {secret_canary}")

        monkeypatch.setattr(web_jobs, "execute_live_demo_search", _boom)

        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request(
                "POST",
                "/api/search-jobs",
                json.dumps({"query": "red clothes"}),
                headers={
                    "Host": f"127.0.0.1:{port}",
                    "Content-Type": "application/json",
                    "Origin": f"http://127.0.0.1:{port}",
                    "X-Demo-Token": token,
                },
            )
            r = conn.getresponse()
            job_id = json.loads(r.read().decode("utf-8"))["job_id"]
        finally:
            conn.close()

        failed_job = None
        for _ in range(30):
            req_poll = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/search-jobs/{job_id}",
                headers={
                    "Content-Type": "application/json",
                    "X-Demo-Token": token,
                    "Origin": f"http://127.0.0.1:{port}",
                },
            )
            with urllib.request.urlopen(req_poll, timeout=5) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
                if obj["status"] == "failed":
                    failed_job = obj
                    break
            time.sleep(0.05)

        assert failed_job is not None
        assert secret_canary not in json.dumps(failed_job)
        assert failed_job["error"] == "Live search failed due to an internal server error."
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_v3_demo_sync_post_accepts_max_results_up_to_10_and_no_vision_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "valid-dummy-sync-key")
    server = web_server.create_demo_server(host="127.0.0.1", port=0, sample_dir=tmp_path)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    captured: dict[str, Any] = {}

    def _capture(**kw: Any) -> dict[str, Any]:
        captured.update(kw)
        return {"mode": "live", "products": [], "skipped_stores": [], "search_errors": []}

    monkeypatch.setattr(web_jobs, "execute_live_demo_search", _capture)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        token = re.search(r'const DEMO_CSRF_TOKEN = "([^"]+)";', html).group(1)

        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request(
                "POST",
                "/api/search",
                json.dumps({"query": "linen shirt", "max_results": 8, "enable_vision_rerank": False}),
                headers={
                    "Host": f"127.0.0.1:{port}",
                    "Content-Type": "application/json",
                    "Origin": f"http://127.0.0.1:{port}",
                    "X-Demo-Token": token,
                },
            )
            r = conn.getresponse()
            r.read()
        finally:
            conn.close()
        assert r.status == 200
        assert captured["max_results"] == 8
        assert captured["enable_vision_rerank"] is False
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_v3_budget_default_timeout_is_9s_and_cli_image_validation(tmp_path: Path) -> None:
    assert BudgetConfig().per_site_timeout_s == 9.0
    bad_file = tmp_path / "not_img.jpg"
    bad_file.write_text("fake jpeg content", encoding="utf-8")
    from dalet_search.cli import main

    rc = main(["search", "--image-file", str(bad_file)])
    assert rc == 2


def test_v3_demo_js_renders_match_reason_and_stage_timings() -> None:
    import subprocess

    card = {
        "item_code": "itm_demo_v3_test",
        "title": "Burgundy Merino Crewneck",
        "brand": "Northridge",
        "retailer_id": "northridge.example",
        "retailer_name": "Northridge",
        "product_url": "https://northridge.example/products/burgundy",
        "country": "US",
        "currency": "USD",
        "observed_at": "2026-12-25T10:00:00.000Z",
        "hero_image_url": None,
        "options": [{"name": "Size", "values": [{"label": "M"}]}],
        "variants": [{"options": {"Size": "M"}, "price_minor": 9800, "availability": "in_stock"}],
        "variant_count": 1,
        "in_stock_count": 1,
        "sold_out_count": 0,
        "min_price_usd": 98.0,
        "max_price_usd": 98.0,
        "has_price_spread": False,
        "source_label": "Store data",
        "official_validator_status": "passed",
        "match_reason": "Rich burgundy merino knit in stock for a winter dinner.",
        "source_modules": {},
        "v6_record": {},
    }
    js = web_server.load_frontend_html().split("<script>")[-1].rsplit("init();", 1)[0]
    js += f"\nconst rendered = renderProductCard({json.dumps(card)});\n"
    js += 'console.log(rendered.includes("Why it matches:") && rendered.includes("Rich burgundy merino knit"));\n'
    out = subprocess.run(["node", "-"], input=js, text=True, capture_output=True, check=True).stdout.strip()
    assert out == "true"


# ---------------------------------------------------------------------------
# 7. Gate 3 Round 1 Regression Tests (B1-B12 + Nits)
# ---------------------------------------------------------------------------


def test_r1_b1_b2_thumbnail_robots_redirect_ssrf_deadline_and_idna_resilience() -> None:
    seen: list[tuple[str, str]] = []

    class _MockDNS(LiveHttpFetcher):
        def _resolve_host_ips(self, hostname: str, port: int) -> list[str]:
            if hostname == "slow.example":
                time.sleep(0.8)
                return ["93.184.216.34"]
            if hostname == "cdn.example":
                return ["93.184.216.34"]
            return ["192.0.2.1"]  # TEST-NET-1 reserved (non-global)

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((req.url.host, req.url.path))
        if req.url.path == "/robots.txt":
            return httpx.Response(302, headers={"Location": "https://restricted.example/robots.txt"})
        return httpx.Response(200, content=_TINY_PNG, headers={"Content-Type": "image/png"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as c:
        fetcher = _MockDNS(client=c)
        # B1: robots.txt redirect to restricted/reserved IP MUST be blocked BEFORE GET
        assert fetcher.fetch_image_bytes("https://cdn.example/photo.png") is None
        assert not any(h == "restricted.example" for h, _ in seen)

        # B2: slow DNS must return None promptly at absolute deadline (not block full 0.8s)
        t0 = time.monotonic()
        assert fetcher.fetch_image_bytes("https://slow.example/photo.png", timeout_s=0.15) is None
        assert (time.monotonic() - t0) < 0.4

        # B2: malformed port & >63-char IDNA label return None cleanly without raising
        assert fetcher.fetch_image_bytes("https://cdn.example:invalid/photo.png") is None
        assert fetcher.fetch_image_bytes(f"https://{'x' * 64}.example/photo.png") is None


def test_r1_b3_echoed_reference_image_scrubbed_from_persistence_and_responses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref = validate_reference_image(_TINY_PNG)
    data_url = ref.to_data_url()

    def echo_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if "tools" in body:
            return httpx.Response(200, json={"output": [{"type": "web_search_call", "status": "completed"}]})
        return httpx.Response(
            200,
            json={
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": json.dumps(
                                    {"intent_summary": data_url, "sub_queries": ["burgundy sweater", data_url]}
                                ),
                            }
                        ],
                    }
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(echo_handler)) as c:
        prov = OpenAIWebSearchProvider("synthetic-valid", client=c)
        out = run_live_search(
            query="",
            reference_image=ref,
            provider_name="openai",
            provider=prov,
            budget=BudgetConfig(max_discovery_rounds=1),
            out_dir=tmp_path,
        )
        assert data_url not in (tmp_path / "run_ledger.json").read_text(encoding="utf-8")
        assert data_url not in (tmp_path / "results.json").read_text(encoding="utf-8")
        assert data_url not in (tmp_path / "summary.md").read_text(encoding="utf-8")
        assert data_url not in json.dumps(out.ledger.to_dict())

    # Nit: non-OpenAI provider rejects reference_image locally before transmitting photo
    from dalet_search.discovery import get_discovery_provider

    called = {"n": 0}
    with httpx.Client(transport=httpx.MockTransport(lambda req: (called.__setitem__("n", called["n"] + 1), httpx.Response(400))[1])) as c:
        gem = get_discovery_provider("gemini", env={"GEMINI_API_KEY": "synthetic-valid"}, client=c)
        with pytest.raises(ValueError, match="openai"):
            run_live_search(query="", reference_image=ref, provider_name="gemini", provider=gem)
    assert called["n"] == 0


def test_r1_b5_b7_wall_clock_deadlines_for_track_b_and_shared_rerank() -> None:
    # B5: slow chunked Track B cut off cleanly at hard monotonic deadline
    def slow_intent(req: httpx.Request) -> httpx.Response:
        time.sleep(0.5)
        return httpx.Response(
            200,
            json={
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": json.dumps({"intent_summary": "late", "sub_queries": ["q"]}),
                            }
                        ],
                    }
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(slow_intent)) as c:
        t0 = time.monotonic()
        res = expand_semantic_intent_openai(
            query="boots", api_key="synthetic-valid", timeout_s=0.2, client=c
        )
        assert res.used_fallback is True
        assert (time.monotonic() - t0) < 0.45

    # B7: combined vision + text fallback stays within single shared budget
    rs = [_make_verified_record("01_shopify_multi_variant.json"), _make_verified_record("04_jsonld_product_group.json")]

    class _FastImgs:
        supports_concurrency = True

        def fetch_image_bytes(self, *a: Any, **kw: Any) -> tuple[bytes, str]:
            return _TINY_PNG, "image/png"

    def slow_tiers(req: httpx.Request) -> httpx.Response:
        time.sleep(0.35)
        return httpx.Response(200, json={"output": [{"type": "message", "content": [{"type": "output_text", "text": "invalid"}]}]})

    with httpx.Client(transport=httpx.MockTransport(slow_tiers)) as c:
        t0 = time.monotonic()
        ranked, rr = rerank_verified_products(
            records=rs,
            query="boots",
            max_results=2,
            api_key="synthetic-valid",
            fetcher=_FastImgs(),  # type: ignore[arg-type]
            vision_timeout_s=0.5,
            text_timeout_s=0.5,
            client=c,
        )
        elapsed = time.monotonic() - t0
    assert len(ranked) == 2
    assert rr.rerank_mode == "heuristic_fallback"
    assert elapsed < 0.75


def test_r1_b6_grace_expiry_records_explicit_outcomes_for_all_started_fetches() -> None:
    good_raw = _load_fixture("01_shopify_multi_variant.json")
    release = threading.Event()
    ready = threading.Event()
    started: list[str] = []
    lock = threading.Lock()

    class _Prov(DiscoveryProvider):
        name = "mock_b6"
        supports_concurrency = True

        def search(self, sub_query: str, *, max_results: int = 10, timeout_s: float = 15.0) -> list[SearchHit]:
            return [
                SearchHit(f"https://s{i}.example/products/merino-everyday-crewneck", "", "", i + 1, sub_query, self.name)
                for i in range(4)
            ]

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/robots.txt":
            return httpx.Response(404)
        if req.url.path.endswith(".js"):
            return httpx.Response(200, json=good_raw["shopify_js"])
        if req.url.path.endswith(".json"):
            return httpx.Response(200, json=good_raw["shopify_json"])
        with lock:
            started.append(req.url.host)
            if len(started) == 4:
                ready.set()
        if req.url.host == "s0.example":
            ready.wait(1.0)
            return httpx.Response(200, text=good_raw["html"])
        release.wait(2.0)
        return httpx.Response(404)

    class _Fetcher(LiveHttpFetcher):
        def _get_client(self) -> httpx.Client:
            return httpx.Client(transport=httpx.MockTransport(handler), trust_env=False)

    try:
        out = run_live_search(
            query="merino crewneck",
            provider_name="openai",
            provider=_Prov(),
            fetcher=_Fetcher(timeout_s=5.0),
            budget=BudgetConfig(max_results=1, max_candidates=4, max_discovery_rounds=1),
            enable_vision_rerank=False,
            grace_window_s=0.1,
        )
        reasons = [c.skip_reason for c in out.ledger.candidates]
        assert len(out.records) == 1
        assert len(out.ledger.candidates) == 4
        assert reasons.count("cancelled_grace_expired") == 3
    finally:
        release.set()


def test_r1_b8_b9_b10_demo_job_auth_admission_cap_and_stale_reader_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io
    import subprocess
    from unittest.mock import Mock

    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-valid-b8-b9")
    state = web_jobs.DemoState()

    def _req(method: str, path: str, headers: dict[str, str]) -> tuple[int, Any]:
        h = object.__new__(web_server._DemoHandler)
        h.state = state
        h.path = path
        h.server = Mock(server_address=("127.0.0.1", 8765))
        body = json.dumps({"query": "boots"}).encode("utf-8")
        h.rfile = io.BytesIO(body)
        h.headers = {"Content-Length": str(len(body)), **headers}
        ans: list[tuple[int, Any]] = []
        h._send_json = lambda payload, status=200: ans.append((int(status), payload))
        getattr(h, "do_" + method)()
        return ans[0]

    good = {
        "Host": "127.0.0.1:8765",
        "Content-Type": "application/json",
        "Origin": "http://127.0.0.1:8765",
        "X-Demo-Token": state.csrf_token,
    }
    release = threading.Event()
    started_workers: list[threading.Thread] = []
    wlock = threading.Lock()

    def _slow(**kw: Any) -> dict[str, Any]:
        with wlock:
            started_workers.append(threading.current_thread())
        release.wait(3.0)
        return {"products": [], "query": "boots"}

    monkeypatch.setattr(state, "run_live", _slow)
    try:
        # B9: max 2 active concurrent searches admitted; 3rd gets 429 busy (never evicts running jobs)
        st1, j1 = _req("POST", "/api/search-jobs", good)
        st2, j2 = _req("POST", "/api/search-jobs", good)
        st3, _ = _req("POST", "/api/search-jobs", good)
        assert st1 == 202 and st2 == 202 and st3 == 429
        assert len(state._jobs) == 2

        # B8: GET /api/search-jobs/<id> requires valid token + exact Host/Origin
        assert _req("GET", f"/api/search-jobs/{j1['job_id']}", good)[0] == 200
        assert _req("GET", f"/api/search-jobs/{j1['job_id']}", {"Host": "127.0.0.1:8765"})[0] == 403
        assert _req(
            "GET",
            f"/api/search-jobs/{j1['job_id']}",
            {**good, "Origin": "http://localhost:8765"},
        )[0] == 403
    finally:
        release.set()
        for th in started_workers:
            th.join(timeout=2)

    # B10: stale FileReader onload after Remove must NOT reattach removed photo
    js = web_server.load_frontend_html().split("<script>")[-1].rsplit("init();", 1)[0]
    js += """
const els = {};
const document = { getElementById(id) { return els[id] ??= { classList: { add(){}, remove(){} } }; } };
const readers = [];
class FileReader { readAsDataURL(f){ readers.push(this); } abort(){ this.aborted = true; } }
readPhotoFile({ type: 'image/png', size: 100, name: 'A.png' });
readers[0].result = 'photoA'; readers[0].onload();
readPhotoFile({ type: 'image/png', size: 100, name: 'B.png' });
clearPhoto();
readers[1].result = 'photoB'; readers[1].onload();
console.log(JSON.stringify({ attached: attachedImageDataUrl, pending: photoReadPending, aborted: Boolean(readers[1].aborted) }));
"""
    res_js = json.loads(
        subprocess.run(["node", "-"], input=js, text=True, capture_output=True, check=True).stdout
    )
    assert res_js == {"attached": None, "pending": False, "aborted": True}


def test_r1_b11_b12_surrogate_sanitization_and_preorder_backorder_heuristic() -> None:
    import io

    # B11: unpaired surrogate in LLM match_reason falls back to valid UTF-8 reason and _send_json succeeds
    rs = [_make_verified_record("01_shopify_multi_variant.json"), _make_verified_record("04_jsonld_product_group.json")]
    bad_why_payload = {
        "output": [
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "text": json.dumps({"ranked": [{"id": 2, "why": "broken" + chr(0xD800)}]}),
                    }
                ],
            }
        ]
    }
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, json=bad_why_payload))) as c:
        ranked, rr = rerank_verified_products(
            records=rs, query="boots", max_results=2, api_key="synthetic-valid", enable_vision=False, client=c
        )
    encoded = json.dumps(rr.match_reasons, ensure_ascii=False).encode("utf-8")
    assert b"broken" not in encoded
    h = object.__new__(web_server._DemoHandler)
    h.wfile = io.BytesIO()
    h.send_response = lambda *a: None
    h.send_header = lambda *a: None
    h.end_headers = lambda: None
    h._send_json({"status": "done", "bad": "x" + chr(0xD800)})
    assert len(h.wfile.getvalue()) > 0

    # B12: preorder + backorder product must NOT say "sold out across all" in heuristic why
    rec_pb = _make_verified_record("04_jsonld_product_group.json")
    rec_pb["variants"][0]["availability"] = "preorder"
    rec_pb["variants"][1]["availability"] = "backorder"
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(500))) as c:
        _, rr_pb = rerank_verified_products(
            records=[rec_pb], query="boots", max_results=1, api_key="synthetic-valid", enable_vision=False, client=c
        )
    why = rr_pb.match_reasons[rec_pb["item_code"]]
    assert "sold out across all" not in why
    assert "1 preorder" in why and "1 backorder" in why


# ---------------------------------------------------------------------------
# 8. Gate 3 Round 2 Regression Tests (Blockers #1-#8 + IDNA Nit)
# ---------------------------------------------------------------------------


def test_r2_1_7_idna_injected_pinning_and_same_ip_sni_isolation() -> None:
    """#1 + #7 + IDNA: injected HTTPTransport pins IP, canonicalizes IDNA Host/SNI, and isolates same-IP TLS."""

    class _SimStream:
        def __init__(self, net: Any, sni: str | None) -> None:
            self.net = net
            self.sni = sni
            self.buf = b""

        def start_tls(self, ssl_context: Any, server_hostname: str | None = None, timeout: Any = None) -> "_SimStream":
            self.net.tls_hosts.append(server_hostname)
            self.sni = server_hostname
            return self

        def get_extra_info(self, name: str) -> Any:
            return None

        def close(self) -> None:
            return None

        def write(self, buffer: bytes, timeout: Any = None) -> None:
            if not buffer.startswith(b"GET"):
                return
            host = buffer.split(b"Host: ")[1].split(b"\r\n")[0].decode("ascii")
            path = buffer.split()[1].decode("ascii")
            self.net.requests.append((self.sni, host, path))
            if path == "/robots.txt" and self.sni == "first.example":
                self.buf = (
                    b"HTTP/1.1 302 Found\r\n"
                    b"Location: https://rules.example:8443/robots.txt\r\n"
                    b"Content-Length: 0\r\n\r\n"
                )
            elif path == "/robots.txt" and self.sni == "rules.example":
                body = b"User-agent: *\nDisallow: /\n"
                self.buf = (
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: "
                    + str(len(body)).encode()
                    + b"\r\n\r\n"
                    + body
                )
            elif path == "/robots.txt":
                self.buf = b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n"
            elif path == "/one":
                self.buf = (
                    b"HTTP/1.1 302 Found\r\n"
                    b"Location: https://second.example:8443/two\r\n"
                    b"Content-Length: 0\r\n\r\n"
                )
            else:
                self.buf = (
                    b"HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: "
                    + str(len(_TINY_PNG)).encode()
                    + b"\r\n\r\n"
                    + _TINY_PNG
                )

        def read(self, max_bytes: int, timeout: Any = None) -> bytes:
            out = self.buf
            self.buf = b""
            if not out:
                raise RuntimeError("empty")
            return out

    class _SimNet:
        def __init__(self) -> None:
            self.tcp_peers: list[tuple[str, int]] = []
            self.tls_hosts: list[str | None] = []
            self.requests: list[tuple[str | None, str, str]] = []

        def connect_tcp(self, host: str, port: int, **kw: Any) -> _SimStream:
            self.tcp_peers.append((host, port))
            return _SimStream(self, None)

    class _DNS(LiveHttpFetcher):
        def _resolve_host_ips(self, hostname: str, port: int) -> list[str]:
            return ["93.184.216.34"]

    # (a) #7: same-IP multi-host robots redirect MUST NOT reuse TLS connection from first.example
    net_sni = _SimNet()
    tr_sni = httpx.HTTPTransport(trust_env=False)
    tr_sni._pool._network_backend = net_sni
    with httpx.Client(transport=tr_sni, trust_env=False) as c_sni:
        res_sni = _DNS(client=c_sni, allow_nonstandard_ports=True).fetch_image_bytes("https://first.example:8443/photo")
    assert res_sni is None
    assert net_sni.tcp_peers == [("93.184.216.34", 8443), ("93.184.216.34", 8443)]
    assert net_sni.tls_hosts == ["first.example", "rules.example"]
    assert all(path != "/photo" for _, _, path in net_sni.requests)

    # (b) #1 + IDNA: injected HTTPTransport pins IP and converts café.example -> xn--caf-dma.example
    net_idna = _SimNet()
    tr_idna = httpx.HTTPTransport(trust_env=False)
    tr_idna._pool._network_backend = net_idna
    with httpx.Client(transport=tr_idna, trust_env=False) as c_idna:
        res_idna = _DNS(client=c_idna, allow_nonstandard_ports=True).fetch_image_bytes("https://caf\u00e9.example:8443/one")
    assert res_idna is not None
    assert all(peer == ("93.184.216.34", 8443) for peer in net_idna.tcp_peers)
    assert "xn--caf-dma.example" in net_idna.tls_hosts
    assert ("xn--caf-dma.example", "xn--caf-dma.example:8443", "/one") in net_idna.requests
    assert ("second.example", "second.example:8443", "/two") in net_idna.requests


def test_r2_2_slow_chunked_robots_and_image_reads_bounded_by_deadline() -> None:
    """#2: slow chunked drip on /robots.txt or image body aborts promptly at timeout_s."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class _DripHandler(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            return None

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/robots.txt":
                if self.headers.get("Host", "").startswith("slow-rules"):
                    self.send_response(200)
                    self.send_header("Content-Length", "6")
                    self.end_headers()
                    for i in range(6):
                        if i:
                            time.sleep(0.35)
                        try:
                            self.wfile.write(b" ")
                            self.wfile.flush()
                        except OSError:
                            break
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(_TINY_PNG)))
            self.end_headers()
            part = len(_TINY_PNG) // 3
            for idx, chunk in enumerate((_TINY_PNG[:part], _TINY_PNG[part : 2 * part], _TINY_PNG[2 * part :])):
                if idx:
                    time.sleep(0.45)
                try:
                    self.wfile.write(chunk)
                    self.wfile.flush()
                except OSError:
                    break

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _DripHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    class _LocalOnly(httpx.HTTPTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            request.url = httpx.URL(f"http://127.0.0.1:{srv.server_port}{request.url.path}")
            return super().handle_request(request)

    class _DNS(LiveHttpFetcher):
        def _resolve_host_ips(self, hostname: str, port: int) -> list[str]:
            return ["93.184.216.34"]

    try:
        with httpx.Client(transport=_LocalOnly(trust_env=False), trust_env=False) as c:
            f = _DNS(client=c)
            t0 = time.monotonic()
            assert f.fetch_image_bytes("https://slow-rules.example/photo", timeout_s=0.5) is None
            assert (time.monotonic() - t0) < 0.85

            t1 = time.monotonic()
            assert f.fetch_image_bytes("https://slow-img.example/chunks", timeout_s=0.5) is None
            assert (time.monotonic() - t1) < 0.85
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3)


def test_r2_3_wrapped_base64_echo_rejected_everywhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#3: line-wrapped base64 echo is scrubbed/dropped before search, disk persistence, and demo response."""
    import textwrap

    ref = validate_reference_image(_TINY_PNG)
    raw64 = base64.b64encode(_TINY_PNG).decode("ascii")
    wrapped = textwrap.fill(raw64, 24)

    def echo_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if "tools" in body:
            return httpx.Response(200, json={"output": [{"type": "web_search_call", "status": "completed"}]})
        return httpx.Response(
            200,
            json={
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": json.dumps(
                                    {"intent_summary": wrapped, "sub_queries": ["burgundy boots", wrapped]}
                                ),
                            }
                        ],
                    }
                ]
            },
        )

    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-valid-r2-b3")
    with httpx.Client(transport=httpx.MockTransport(echo_handler)) as c:
        prov = OpenAIWebSearchProvider("synthetic-valid-r2-b3", client=c)
        out_dir = tmp_path / "cli_out"
        run_live_search(
            query="",
            reference_image=ref,
            provider_name="openai",
            provider=prov,
            budget=BudgetConfig(max_discovery_rounds=1),
            out_dir=out_dir,
        )
        for fname in ("run_ledger.json", "results.json", "summary.md"):
            content = (out_dir / fname).read_text(encoding="utf-8")
            assert raw64 not in "".join(content.split()), f"Wrapped base64 leaked in {fname}"

        monkeypatch.setattr(web_jobs, "OpenAIWebSearchProvider", lambda *a, **kw: prov)
        st = web_jobs.DemoState(sample_dir=tmp_path / "demo_out")
        resp_payload = st.run_live(query="", reference_image=ref, max_rounds=1)
        assert raw64 not in "".join(json.dumps(resp_payload).split())
        cached_txt = (tmp_path / "demo_out" / "latest_live.json").read_text(encoding="utf-8")
        assert raw64 not in "".join(cached_txt.split())


def test_r2_4_5_6_8_post_cancel_retries_single_img_rerank_get_ctype_and_legacy_fetcher(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#4 zero post-cancel retries, #5 single-image rerank cap, #6 GET JSON Content-Type, #8 legacy fetch_snapshot(url)."""
    import io
    from unittest.mock import Mock

    good_raw = _load_fixture("01_shopify_multi_variant.json")

    def _make_snap() -> Any:
        from dalet_search.acquisition import SnapshotBundle, compute_snapshot_sha256
        from dalet_search.models import utc_now_iso

        js_bytes = json.dumps(good_raw["shopify_js"], sort_keys=True).encode("utf-8")
        json_bytes = json.dumps(good_raw["shopify_json"], sort_keys=True).encode("utf-8")
        return SnapshotBundle(
            requested_url=good_raw["url"],
            final_url=good_raw["url"],
            http_status=200,
            observed_at=utc_now_iso(),
            snapshot_sha256=compute_snapshot_sha256(
                good_raw["html"].encode("utf-8"), js_bytes, json_bytes
            ),
            html_text=good_raw["html"],
            shopify_js=good_raw["shopify_js"],
            shopify_js_url=good_raw["shopify_js_url"],
            shopify_json=good_raw["shopify_json"],
            shopify_json_url=good_raw["shopify_json_url"],
        )

    # #4: cancelled sub-queries returning 503 after run_live_search returns must NOT fire retries
    release = threading.Event()
    started = threading.Event()
    calls_after_return: list[bool] = []

    def search_handler(req: httpx.Request) -> httpx.Response:
        data = json.loads(req.content.decode("utf-8"))
        if "tools" not in data:
            return httpx.Response(
                200,
                json={
                    "output": [
                        {
                            "type": "message",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": json.dumps(
                                        {"intent_summary": "boots", "sub_queries": ["q1", "q2", "q3"]}
                                    ),
                                }
                            ],
                        }
                    ]
                },
            )
        if "buy online" in str(data.get("input", "")):
            started.wait(1.0)
            return httpx.Response(
                200,
                json={
                    "output": [
                        {"type": "web_search_call", "status": "completed"},
                        {
                            "type": "message",
                            "content": [
                                {
                                    "type": "output_text",
                                    "annotations": [{"type": "url_citation", "url": good_raw["url"]}],
                                }
                            ],
                        },
                    ]
                },
            )
        calls_after_return.append(release.is_set())
        started.set()
        if not release.is_set():
            release.wait(3.0)
            return httpx.Response(503)
        return httpx.Response(200, json={"output": [{"type": "web_search_call", "status": "completed"}]})

    # #8: Legacy subclass overriding fetch_snapshot(self, url) without cancel_event must NOT raise TypeError
    class _LegacyFetcher(LiveHttpFetcher):
        def fetch_snapshot(self, url: str) -> Any:  # type: ignore[override]
            return _make_snap()

    with httpx.Client(transport=httpx.MockTransport(search_handler)) as c:
        prov = OpenAIWebSearchProvider("synthetic-valid-r2-b4", client=c)
        prov.supports_concurrency = True
        try:
            out = run_live_search(
                query="merino crewneck",
                provider_name="openai",
                provider=prov,
                fetcher=_LegacyFetcher(),
                budget=BudgetConfig(max_results=1, max_discovery_rounds=1),
                enable_vision_rerank=False,
                grace_window_s=0.1,
            )
        finally:
            release.set()
        time.sleep(0.95)
    assert len(out.records) == 1
    assert calls_after_return.count(True) == 0

    # #5: single slow thumbnail must stay inside vision_timeout_s=0.8s budget
    class _SlowImages:
        supports_concurrency = True

        def fetch_image_bytes(self, *a: Any, **kw: Any) -> None:
            time.sleep(1.1)
            return None

    one_rec = [_make_verified_record("01_shopify_multi_variant.json")]
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(500))) as c:
        t0 = time.monotonic()
        ranked, _rr = rerank_verified_products(
            records=one_rec,
            query="sweater",
            max_results=1,
            api_key="synthetic-valid-r2-b5",
            fetcher=_SlowImages(),  # type: ignore[arg-type]
            vision_timeout_s=0.8,
            client=c,
        )
        elapsed_single = time.monotonic() - t0
    assert len(ranked) == 1
    assert elapsed_single < 0.75

    # #6: GET /api/search-jobs/<id> requires Content-Type: application/json (rejects missing & text/plain with 403)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-valid-r2-b6")
    state = web_jobs.DemoState()
    state._jobs["job123"] = {"job_id": "job123", "status": "done", "_started_mono": time.monotonic()}

    def _get_job(headers: dict[str, str]) -> int:
        h = object.__new__(web_server._DemoHandler)
        h.state = state
        h.path = "/api/search-jobs/job123"
        h.server = Mock(server_address=("127.0.0.1", 8765))
        h.rfile = io.BytesIO(b"")
        h.headers = headers
        ans: list[int] = []
        h._send_json = lambda payload, status=200: ans.append(int(status))
        h.do_GET()
        return ans[0]

    base_hdrs = {
        "Host": "127.0.0.1:8765",
        "Origin": "http://127.0.0.1:8765",
        "X-Demo-Token": state.csrf_token,
    }
    assert _get_job({**base_hdrs, "Content-Type": "application/json"}) == 200
    assert _get_job(base_hdrs) == 403
    assert _get_job({**base_hdrs, "Content-Type": "text/plain"}) == 403


# ---------------------------------------------------------------------------
# 9. Gate 3 Round 3 Regression Tests (Final 5 Blockers)
# ---------------------------------------------------------------------------


def test_r3_1_4_5_mounted_https_pinning_warm_tls_isolation_and_truncated_robots_fail_closed() -> None:
    """R3 #1 mounted https pinning, #4 warm pooled TLS isolation, #5 >512KiB robots.txt fails closed."""

    class _SimStream:
        def __init__(self, net: Any, sni: str | None) -> None:
            self.net = net
            self.sni = sni
            self.buf = b""

        def start_tls(self, ssl_context: Any, server_hostname: str | None = None, timeout: Any = None) -> "_SimStream":
            self.net.events.append(("TLS", server_hostname))
            self.sni = server_hostname
            return self

        def get_extra_info(self, name: str) -> Any:
            return None

        def close(self) -> None:
            return None

        def write(self, buffer: bytes, timeout: Any = None) -> None:
            if not buffer.startswith(b"GET"):
                return
            host = buffer.split(b"Host: ")[1].split(b"\r\n")[0].decode("ascii")
            path = buffer.split()[1].decode("ascii")
            self.net.events.append((self.sni, host, path))
            if path == "/control":
                self.buf = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok"
            elif path == "/robots.txt" and self.sni == "rules.example":
                body = b"User-agent: *\nDisallow: /\n"
                self.buf = (
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: "
                    + str(len(body)).encode()
                    + b"\r\n\r\n"
                    + body
                )
            elif path == "/robots.txt":
                self.buf = b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n"
            else:
                self.buf = (
                    b"HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: "
                    + str(len(_TINY_PNG)).encode()
                    + b"\r\n\r\n"
                    + _TINY_PNG
                )

        def read(self, max_bytes: int, timeout: Any = None) -> bytes:
            out = self.buf
            self.buf = b""
            if not out:
                raise RuntimeError("empty")
            return out

    class _SimNet:
        def __init__(self) -> None:
            self.events: list[tuple[Any, ...]] = []

        def connect_tcp(self, host: str, port: int, **kw: Any) -> _SimStream:
            self.events.append(("peer", host, port))
            return _SimStream(self, None)

    class _DNS(LiveHttpFetcher):
        def _resolve_host_ips(self, hostname: str, port: int) -> list[str]:
            return ["93.184.216.34"]

    # R3 #1: Client with MockTransport default + mounted https:// HTTPTransport MUST pin to numeric IP
    net_m = _SimNet()
    tr_m = httpx.HTTPTransport(trust_env=False)
    tr_m._pool._network_backend = net_m
    with httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(500)),
        mounts={"https://": tr_m},
        trust_env=False,
    ) as c_m:
        res_m = _DNS(client=c_m).fetch_image_bytes("https://store.example/a.png")
    assert res_m is not None
    peers_m = [ev for ev in net_m.events if ev[0] == "peer"]
    assert peers_m == [("peer", "93.184.216.34", 443), ("peer", "93.184.216.34", 443)]
    assert ("TLS", "store.example") in net_m.events

    # R3 #4: Pre-existing warm idle TLS connection to 93.184.216.34:8443 MUST NOT be reused for rules.example
    net_w = _SimNet()
    tr_w = httpx.HTTPTransport(trust_env=False)
    tr_w._pool._network_backend = net_w
    with httpx.Client(transport=tr_w, trust_env=False) as c_w:
        c_w.get("https://93.184.216.34:8443/control")
        res_w = _DNS(client=c_w, allow_nonstandard_ports=True).fetch_image_bytes("https://rules.example:8443/photo")
    assert res_w is None
    assert ("TLS", "rules.example") in net_w.events
    assert all(ev[-1] != "/photo" for ev in net_w.events if len(ev) == 3 and ev[0] != "peer")

    # R3 #5: >512 KiB robots.txt with Disallow past 512 KiB fails closed and is NEVER cached as permission
    seen_paths: list[str] = []
    giant_robots = b"User-agent: *\n" + (b"# note\n" * ((512 * 1024) // 7 + 2)) + b"Disallow: /photo\n"

    def _giant_handler(req: httpx.Request) -> httpx.Response:
        seen_paths.append(req.url.path)
        if req.url.path == "/robots.txt":
            return httpx.Response(200, content=giant_robots)
        return httpx.Response(200, content=_TINY_PNG, headers={"Content-Type": "image/png"})

    with httpx.Client(transport=httpx.MockTransport(_giant_handler)) as c_r:
        f_r = _DNS(client=c_r)
        assert f_r.fetch_image_bytes("https://giant.example/photo") is None
        # Second attempt must also fail closed (truncated robots was NOT cached as permissive None)
        assert f_r.fetch_image_bytes("https://giant.example/photo") is None
    assert seen_paths == ["/robots.txt", "/robots.txt"]


def test_r3_2_3_pre_header_slow_headers_deadline_and_worker_teardown() -> None:
    """R3 #2 slow response headers abort at deadline + release locks; #3 Track B workers die inside budget."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class _SlowHeaderStub(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            return None

        def do_POST(self) -> None:  # noqa: N802
            clen = int(self.headers.get("Content-Length") or "0")
            if clen > 0:
                self.rfile.read(clen)
            try:
                self.wfile.write(b"HTTP/1.1 200 OK\r\n")
                self.wfile.flush()
                for _ in range(6):
                    time.sleep(0.30)
                    self.wfile.write(b"X-Delay: wait\r\n")
                    self.wfile.flush()
                self.wfile.write(b"Content-Length: 2\r\n\r\n{}")
            except OSError:
                pass

        def do_GET(self) -> None:  # noqa: N802
            try:
                host = (self.headers.get("Host") or "").split(".")[0]
                if self.path == "/robots.txt" and not host.startswith("rules"):
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.wfile.write(b"HTTP/1.1 200 OK\r\n")
                self.wfile.flush()
                for _ in range(5):
                    time.sleep(0.25)
                    self.wfile.write(b"X-Delay: wait\r\n")
                    self.wfile.flush()
                self.wfile.write(b"Content-Type: image/png\r\nContent-Length: 0\r\n\r\n")
            except OSError:
                pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _SlowHeaderStub)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base_url = f"http://127.0.0.1:{srv.server_port}"

    class _Local(httpx.HTTPTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            request.url = httpx.URL(f"{base_url}{request.url.path}")
            return super().handle_request(request)

    try:
        # R3 #2: slow headers on both /robots.txt and /photo abort at <= 0.55s and release origin lock
        for mode in ("rulesheaders", "imageheaders"):
            with httpx.Client(transport=_Local(trust_env=False), trust_env=False) as cl:
                f = LiveHttpFetcher(client=cl)
                f._resolve_host_ips = lambda h, p: ["93.184.216.34"]  # type: ignore[method-assign]
                t0 = time.monotonic()
                res = f.fetch_image_bytes(f"https://{mode}.example/photo", timeout_s=0.45)
                elapsed = time.monotonic() - t0
                assert res is None
                assert elapsed < 0.70
                assert all(not lk.locked() for lk in f._origin_locks.values())

        # R3 #3a: explicit cancellation terminates pre-header injected-client Track B worker before return
        helpers_cancel: list[threading.Thread] = []
        with httpx.Client(
            trust_env=False,
            event_hooks={"request": [lambda r: helpers_cancel.append(threading.current_thread())]},
        ) as cl:
            cancel_ev = threading.Event()
            timer = threading.Timer(0.18, cancel_ev.set)
            timer.daemon = True
            timer.start()
            t0 = time.monotonic()
            out_c = expand_semantic_intent_openai(
                query="boots",
                api_key="synthetic-r3",
                base_url=f"{base_url}/req",
                timeout_s=1.5,
                client=cl,
                cancel_event=cancel_ev,
            )
            elapsed_c = time.monotonic() - t0
            timer.cancel()
        assert out_c.used_fallback is True
        assert elapsed_c < 0.45
        assert helpers_cancel and not helpers_cancel[0].is_alive()

        # R3 #3b: owned-client (client=None) deadline terminates pre-header Track B worker before return
        helpers_owned: list[threading.Thread] = []
        orig_send = httpx.Client.send

        def _rec_send(self_c: httpx.Client, *args: Any, **kwargs: Any) -> httpx.Response:
            helpers_owned.append(threading.current_thread())
            return orig_send(self_c, *args, **kwargs)

        t0 = time.monotonic()
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(httpx.Client, "send", _rec_send)
            out_o = expand_semantic_intent_openai(
                query="boots",
                api_key="synthetic-r3",
                base_url=f"{base_url}/req",
                timeout_s=0.50,
            )
        elapsed_o = time.monotonic() - t0
        assert out_o.used_fallback is True
        assert elapsed_o < 0.65
        assert helpers_owned and not helpers_owned[0].is_alive()
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3)


# ---------------------------------------------------------------------------
# 10. Gate 3 Round 4 Regression Tests (Final 3 Blockers)
# ---------------------------------------------------------------------------


def test_r4_1_2_3_shared_client_concurrent_get_mounted_redirect_and_subclass_warm_tls() -> None:
    """R4 #1 concurrent GET survives cancel, #2 mounted 307 stops in budget, #3 HTTPTransport subclass warm TLS."""
    from concurrent.futures import ThreadPoolExecutor
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from dalet_search.models import CandidateSkipError

    # --- R4 #3: Transparent HTTPTransport subclass with warm pooled TLS isolates rules.example ---
    class _SimStream:
        def __init__(self, net: Any, sni: str | None) -> None:
            self.net = net
            self.sni = sni
            self.buf = b""

        def start_tls(self, ssl_context: Any, server_hostname: str | None = None, timeout: Any = None) -> "_SimStream":
            self.net.events.append(("TLS", server_hostname))
            self.sni = server_hostname
            return self

        def get_extra_info(self, name: str) -> Any:
            return None

        def close(self) -> None:
            return None

        def write(self, buffer: bytes, timeout: Any = None) -> None:
            if not buffer.startswith(b"GET"):
                return
            host = buffer.split(b"Host: ")[1].split(b"\r\n")[0].decode("ascii")
            path = buffer.split()[1].decode("ascii")
            self.net.events.append((self.sni, host, path))
            if path == "/control":
                self.buf = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok"
            elif path == "/robots.txt" and self.sni == "rules.example":
                body = b"User-agent: *\nDisallow: /\n"
                self.buf = (
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: "
                    + str(len(body)).encode()
                    + b"\r\n\r\n"
                    + body
                )
            else:
                self.buf = (
                    b"HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: "
                    + str(len(_TINY_PNG)).encode()
                    + b"\r\n\r\n"
                    + _TINY_PNG
                )

        def read(self, max_bytes: int, timeout: Any = None) -> bytes:
            out = self.buf
            self.buf = b""
            if not out:
                raise RuntimeError("empty")
            return out

    class _SimNet:
        def __init__(self) -> None:
            self.events: list[tuple[Any, ...]] = []

        def connect_tcp(self, host: str, port: int, **kw: Any) -> _SimStream:
            self.events.append(("peer", host, port))
            return _SimStream(self, None)

    class _Recorded(httpx.HTTPTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            return super().handle_request(request)

    class _DNS(LiveHttpFetcher):
        def _resolve_host_ips(self, hostname: str, port: int) -> list[str]:
            return ["93.184.216.34"]

    net = _SimNet()
    tr = _Recorded(trust_env=False)
    tr._pool._network_backend = net
    with httpx.Client(transport=tr, trust_env=False) as c:
        c.get("https://93.184.216.34:8443/control")
        assert _DNS(client=c, allow_nonstandard_ports=True).fetch_image_bytes("https://rules.example:8443/photo") is None
    assert ("TLS", "rules.example") in net.events
    assert all(ev[-1] != "/photo" for ev in net.events if len(ev) == 3 and ev[0] != "peer")

    # --- R4 #1 & #2: Concurrent independent GET on shared client + mounted 307 Track B & rerank ---
    active = threading.Event()
    url_box: list[str] = ["", ""]

    class _Stub(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            return None

        def do_POST(self) -> None:  # noqa: N802
            clen = int(self.headers.get("Content-Length") or "0")
            if clen > 0:
                self.rfile.read(clen)
            if self.path == "/redirect":
                self.send_response(307)
                self.send_header("Location", url_box[1] + "/track")
                self.end_headers()
                return
            self._wait_reply()

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/robots.txt":
                self.send_response(404)
                self.end_headers()
            elif self.path == "/independent":
                time.sleep(0.30)
                try:
                    self.send_response(200)
                    self.send_header("Content-Length", "2")
                    self.end_headers()
                    self.wfile.write(b"ok")
                except OSError:
                    pass
            else:
                self._wait_reply()

        def _wait_reply(self) -> None:
            try:
                self.wfile.write(b"HTTP/1.1 200 OK\r\n")
                self.wfile.flush()
                active.set()
                for _ in range(6):
                    time.sleep(0.15)
                    self.wfile.write(b"X-Wait: wait\r\n")
                    self.wfile.flush()
                self.wfile.write(b"Content-Length: 2\r\n\r\n{}")
            except OSError:
                pass

    srvs = [ThreadingHTTPServer(("127.0.0.1", 0), _Stub) for _ in range(2)]
    url_box[0] = f"http://127.0.0.1:{srvs[0].server_port}"
    url_box[1] = f"http://127.0.0.1:{srvs[1].server_port}"
    ths = [threading.Thread(target=s.serve_forever, daemon=True) for s in srvs]
    for th in ths:
        th.start()

    try:
        # #1a & #1b: cancelling Track B or Stage 2 on a shared client leaves concurrent GET returning 200 ok
        for mode in ("track", "stage"):
            active.clear()
            flag = threading.Event()
            with httpx.Client(trust_env=False) as c, ThreadPoolExecutor(max_workers=2) as pool:
                if mode == "track":
                    fut1 = pool.submit(
                        expand_semantic_intent_openai,
                        query="boots",
                        api_key="synthetic-r4",
                        base_url=url_box[0] + "/track",
                        client=c,
                        cancel_event=flag,
                        timeout_s=1.5,
                    )
                else:
                    def _run_stage() -> str:
                        f = LiveHttpFetcher(client=c, timeout_s=1.5, enforce_ssrf=False)
                        try:
                            f.fetch_snapshot(url_box[0] + "/page", cancel_event=flag)
                        except CandidateSkipError as exc:
                            assert all(not lk.locked() for lk in f._origin_locks.values())
                            return exc.reason
                        return "unexpected"

                    fut1 = pool.submit(_run_stage)
                assert active.wait(1.0)
                fut2 = pool.submit(lambda: c.get(url_box[0] + "/independent", timeout=2.0))
                time.sleep(0.10)
                flag.set()
                res1 = fut1.result(timeout=3.0)
                res2 = fut2.result(timeout=3.0)
                if mode == "track":
                    assert res1.used_fallback is True
                else:
                    assert res1 == "cancelled_grace_expired"
                assert res2.status_code == 200 and res2.text == "ok"

        # #2a: Track B mounted 307 redirect stops cleanly on cancel and deadline with worker dead
        for mode in ("cancel", "timeout"):
            flag = threading.Event()
            helpers: list[threading.Thread] = []
            with httpx.Client(
                mounts={url_box[1]: httpx.HTTPTransport(trust_env=False)},
                trust_env=False,
                follow_redirects=True,
                event_hooks={"request": [lambda r: helpers.append(threading.current_thread())]},
            ) as c:
                tmr = None
                if mode == "cancel":
                    tmr = threading.Timer(0.14, flag.set)
                    tmr.daemon = True
                    tmr.start()
                t0 = time.monotonic()
                out = expand_semantic_intent_openai(
                    query="boots",
                    api_key="synthetic-r4",
                    base_url=url_box[0] + "/redirect",
                    client=c,
                    cancel_event=flag,
                    timeout_s=0.45 if mode == "timeout" else 1.5,
                )
                elapsed = time.monotonic() - t0
                if tmr is not None:
                    tmr.cancel()
                assert out.used_fallback is True
                assert helpers and not helpers[0].is_alive()
                assert elapsed < (0.50 if mode == "timeout" else 0.35)

        # #2b: Rerank mounted 307 redirect stays inside 0.55s shared budget with worker dead & V6 untouched
        rs = [_make_verified_record("01_shopify_multi_variant.json")]
        before_json = json.dumps(rs)
        helpers_rr: list[threading.Thread] = []
        with httpx.Client(
            mounts={url_box[1]: httpx.HTTPTransport(trust_env=False)},
            trust_env=False,
            follow_redirects=True,
            event_hooks={"request": [lambda r: helpers_rr.append(threading.current_thread())]},
        ) as c:
            t0 = time.monotonic()
            ranked, _rr = rerank_verified_products(
                records=rs,
                query="boots",
                max_results=1,
                api_key="synthetic-r4",
                client=c,
                base_url=url_box[0] + "/redirect",
                enable_vision=False,
                vision_timeout_s=0.55,
                text_timeout_s=0.55,
            )
            elapsed_rr = time.monotonic() - t0
        assert json.dumps(ranked) == before_json
        assert elapsed_rr <= 0.55
        assert helpers_rr and not helpers_rr[0].is_alive()
    finally:
        for s, th in zip(srvs, ths):
            s.shutdown()
            s.server_close()
            th.join(timeout=3)


# ---------------------------------------------------------------------------
# 11. Gate 3 Round 5 Regression Tests (All 4 Blockers)
# ---------------------------------------------------------------------------


def test_r5_1_2_cross_origin_redirect_auth_and_provider_redirect_policy() -> None:
    """R5 #1 no cross-origin/downgraded Authorization replay; #2 honor follow_redirects=False & protect provider keys."""
    from dalet_search.discovery import AnthropicWebSearchProvider, GeminiWebSearchProvider

    # --- R5 #1: Track B + rerank reject cross-origin/port/scheme-downgraded 307/308, allow same-origin ---
    start = "https://api.example/endpoint"
    rs = [_make_verified_record("01_shopify_multi_variant.json")]
    before_json = json.dumps(rs)
    for code in (307, 308):
        for target, expect_same_origin in (
            ("/next", True),
            ("https://other.example/next", False),
            ("https://api.example:8443/next", False),
            ("http://api.example/next", False),
        ):
            for task in ("intent", "rank"):
                visits: list[tuple[str, int | None, str, bool]] = []

                def _mock(req: httpx.Request) -> httpx.Response:
                    visits.append((req.url.host, req.url.port, req.url.scheme, "authorization" in req.headers))
                    if len(visits) == 1:
                        return httpx.Response(code, headers={"Location": target})
                    return httpx.Response(
                        200,
                        json={
                            "output": [
                                {
                                    "type": "message",
                                    "content": [
                                        {
                                            "type": "output_text",
                                            "text": json.dumps(
                                                {
                                                    "intent_summary": "boots",
                                                    "sub_queries": ["boots"],
                                                    "ranked": [{"id": 1, "why": "match"}],
                                                }
                                            ),
                                        }
                                    ],
                                }
                            ]
                        },
                    )

                with httpx.Client(
                    transport=httpx.MockTransport(_mock), follow_redirects=True, trust_env=False
                ) as c:
                    if task == "intent":
                        res = expand_semantic_intent_openai(
                            query="boots", api_key="synthetic-r5", base_url=start, client=c
                        )
                        assert res.used_fallback is (not expect_same_origin)
                    else:
                        ranked, _rr = rerank_verified_products(
                            records=rs,
                            query="boots",
                            max_results=1,
                            api_key="synthetic-r5",
                            client=c,
                            base_url=start,
                            enable_vision=False,
                        )
                        assert json.dumps(ranked) == before_json
                if expect_same_origin:
                    assert [v[3] for v in visits] == [True, True]
                else:
                    # Cross-origin/port/downgrade MUST be rejected BEFORE sending hop 2
                    assert [v[3] for v in visits] == [True]

    # --- R5 #2: Network-free HTTPTransport subclass tests for Gemini & Anthropic 307/308 ---
    class _ProviderStub(httpx.HTTPTransport):
        def __init__(self, status_code: int, target_url: str) -> None:
            super().__init__(trust_env=False)
            self.status_code = status_code
            self.target_url = target_url
            self.visits: list[tuple[str, bool]] = []

        def handle_request(self, request: httpx.Request) -> httpx.Response:
            has_key = any(k in request.headers for k in ("x-api-key", "x-goog-api-key"))
            self.visits.append((request.url.host, has_key))
            if request.url.host == "source.example":
                return httpx.Response(self.status_code, headers={"location": self.target_url})
            return httpx.Response(200, json={})

    for code in (307, 308):
        for follow in (False, True):
            for prov_cls in (GeminiWebSearchProvider, AnthropicWebSearchProvider):
                tr = _ProviderStub(code, "https://other.example/next")
                with httpx.Client(transport=tr, trust_env=False, follow_redirects=follow) as c:
                    with pytest.raises((httpx.HTTPStatusError, ValueError)):
                        prov_cls(
                            api_key="synthetic-r5", base_url="https://source.example/send", client=c
                        ).search("boots")
                # Never forwards provider API keys to other.example (whether follow_redirects is False or True)
                assert tr.visits == [("source.example", True)]


def test_r5_3_4_same_merchant_shopify_session_cookies_and_stalled_tls_handshake_cancel() -> None:
    """R5 #3 snapshot-scoped RFC 6265 cookies for Shopify .js/.json; #4 stalled TLS handshake aborts inside budget."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from socketserver import BaseRequestHandler, ThreadingTCPServer
    from dalet_search.acquisition import parse_snapshot_to_ir
    from dalet_search.contract.v6_assembler import assemble_v6_response
    from dalet_search.contract.validation import validate_v6_record

    good_raw = _load_fixture("01_shopify_multi_variant.json")

    # --- R5 #3: Region cookie set by HTML is sent to same-merchant .js/.json over HTTPS (and blocked on 403/HTTP) ---
    class _MerchantStub(httpx.HTTPTransport):
        def __init__(self, require_region: bool) -> None:
            super().__init__(trust_env=False)
            self.require_region = require_region
            self.visits: list[tuple[str, bool]] = []

        def handle_request(self, request: httpx.Request) -> httpx.Response:
            path = request.url.path
            has_region = "region=US" in request.headers.get("cookie", "")
            self.visits.append((path, has_region))
            if path == "/robots.txt":
                return httpx.Response(404)
            if path.endswith(".js") or path.endswith(".json"):
                if self.require_region and not has_region:
                    return httpx.Response(403)
                return httpx.Response(
                    200, json=good_raw["shopify_js" if path.endswith(".js") else "shopify_json"]
                )
            return httpx.Response(
                200, text=good_raw["html"], headers={"Set-Cookie": "region=US; Path=/; Secure"}
            )

    for require_region in (False, True):
        tr = _MerchantStub(require_region)
        with httpx.Client(transport=tr, trust_env=False) as c:
            snap = LiveHttpFetcher(client=c).fetch_snapshot(good_raw["url"])
            rec = assemble_v6_response(parse_snapshot_to_ir(snap))
            assert validate_v6_record(rec).passed
            assert len(rec["variants"]) == 6
            assert tr.visits == [
                ("/robots.txt", False),
                ("/products/merino-everyday-crewneck", False),
                ("/products/merino-everyday-crewneck.js", True),
                ("/products/merino-everyday-crewneck.json", True),
            ]

    # --- R5 #4a & #4b: Direct stalled TLS handshake AND cross-origin redirected TLS handshake both terminate cleanly ---
    arrived = threading.Event()

    class _PausedTLS(BaseRequestHandler):
        def handle(self) -> None:
            arrived.set()
            time.sleep(1.0)

    redirect_code = [307]
    mounted_box = [""]

    class _RedirSrc(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            return None

        def do_POST(self) -> None:  # noqa: N802
            clen = int(self.headers.get("Content-Length") or "0")
            if clen > 0:
                self.rfile.read(clen)
            self.send_response(redirect_code[0])
            self.send_header("Location", mounted_box[0] + "/new")
            self.end_headers()

    dst_srv = ThreadingTCPServer(("127.0.0.1", 0), _PausedTLS)
    src_srv = ThreadingHTTPServer(("127.0.0.1", 0), _RedirSrc)
    mounted_box[0] = f"https://127.0.0.1:{dst_srv.server_address[1]}"
    source_url = f"http://127.0.0.1:{src_srv.server_port}/query"
    workers = [
        threading.Thread(target=dst_srv.serve_forever, daemon=True),
        threading.Thread(target=src_srv.serve_forever, daemon=True),
    ]
    for w in workers:
        w.start()
    try:
        # (a) Direct HTTPS endpoint stalled inside TLS handshake: cancel & deadline both kill worker cleanly!
        for mode in ("cancel", "deadline"):
            arrived.clear()
            helpers: list[threading.Thread] = []
            flag = threading.Event()
            with httpx.Client(
                trust_env=False,
                event_hooks={"request": [lambda req: helpers.append(threading.current_thread())]},
            ) as c:
                tmr = None
                if mode == "cancel":
                    tmr = threading.Timer(0.14, flag.set)
                    tmr.daemon = True
                    tmr.start()
                t0 = time.monotonic()
                out = expand_semantic_intent_openai(
                    query="boots",
                    api_key="synthetic-r5",
                    base_url=mounted_box[0] + "/direct",
                    client=c,
                    cancel_event=flag,
                    timeout_s=1.5 if mode == "cancel" else 0.40,
                )
                dt = time.monotonic() - t0
                if tmr is not None:
                    tmr.cancel()
                assert out.used_fallback is True
                assert arrived.is_set()
                assert helpers and not helpers[-1].is_alive()
                assert dt < (0.35 if mode == "cancel" else 0.48)

        # (b) Cross-origin 307/308 redirect to mounted HTTPS endpoint is rejected BEFORE opening TLS socket
        for code in (307, 308):
            redirect_code[0] = code
            arrived.clear()
            helpers = []
            with httpx.Client(
                trust_env=False,
                follow_redirects=True,
                mounts={mounted_box[0]: httpx.HTTPTransport(trust_env=False)},
                event_hooks={"request": [lambda req: helpers.append(threading.current_thread())]},
            ) as c:
                t0 = time.monotonic()
                out = expand_semantic_intent_openai(
                    query="boots",
                    api_key="synthetic-r5",
                    base_url=source_url,
                    client=c,
                    timeout_s=0.5,
                )
                dt = time.monotonic() - t0
                assert out.used_fallback is True
                assert not arrived.is_set()
                assert len(helpers) == 1 and not helpers[0].is_alive()
                assert dt < 0.25
    finally:
        dst_srv.shutdown()
        dst_srv.server_close()
        src_srv.shutdown()
        src_srv.server_close()
        for w in workers:
            w.join(timeout=3)


# ---------------------------------------------------------------------------
# 12. Gate 3 Round 6 Host-Only Cookie & Compliant Recall Regression Tests
# ---------------------------------------------------------------------------


def test_r6_host_only_cookie_not_sent_to_child_subdomain_and_explicit_domain_preserved() -> None:
    """R6 Blocker 1: host-only cookie stays on exact setting host; explicit Domain= reaches child subdomain."""
    from urllib.parse import urlparse
    from dalet_search.models import CandidateSkipError

    good_raw = _load_fixture("01_shopify_multi_variant.json")
    origin = urlparse(good_raw["url"]).hostname or "www.northridgegoods.example"

    class _Store(httpx.HTTPTransport):
        def __init__(self, cookie_attr: str, redir_dest: str) -> None:
            super().__init__(trust_env=False)
            self.cookie_attr = cookie_attr
            self.redir_dest = redir_dest
            self.visits: list[tuple[str, str, bool]] = []

        def handle_request(self, request: httpx.Request) -> httpx.Response:
            u = request.url
            if u.path == "/robots.txt":
                return httpx.Response(404)
            kind = u.path.split(".")[-1] if "." in u.path else "html"
            self.visits.append((u.host, kind, "region=US" in request.headers.get("cookie", "")))
            if u.path.endswith(".js"):
                if u.host == origin:
                    return httpx.Response(307, headers={"Location": self.redir_dest + u.path})
                return httpx.Response(403)
            if u.path.endswith(".json"):
                raise AssertionError("403 on .js must stop auxiliary .json fetch")
            return httpx.Response(
                200,
                text=good_raw["html"],
                headers={"Set-Cookie": "region=US; Path=/products; Secure" + self.cookie_attr},
            )

    cases = [
        ("", f"https://tenant.{origin}", False),
        (f"; Domain={origin}", f"https://tenant.{origin}", True),
        ("", "https://unrelated.example", False),
        (f"; Domain={origin}", f"http://tenant.{origin}", False),
    ]
    for attr, dest, expect_child_cookie in cases:
        tr = _Store(attr, dest)
        with httpx.Client(transport=tr, trust_env=False) as c:
            with pytest.raises(CandidateSkipError) as exc_info:
                LiveHttpFetcher(client=c).fetch_snapshot(good_raw["url"])
        assert exc_info.value.reason == "http_403_blocked"
        assert tr.visits[0][1:] == ("html", False)
        assert tr.visits[1] == (origin, "js", True)
        assert tr.visits[2][2] is expect_child_cookie


def test_recall_fixes_strip_site_operator_ignore_ui_buttons_shipping_us_and_429_short_circuit() -> None:
    """Compliant recall fixes: strip site:, ignore size-guide UI buttons, schema shippingDestination US, 429 short-circuit."""
    from dalet_search.acquisition import _detect_us_eligibility
    from dalet_search.contract.completeness import extract_dom_option_controls
    from dalet_search.discovery import expand_us_shopping_queries
    from dalet_search.models import CandidateSkipError, RankedCandidate
    from dalet_search.pipeline import prioritize_candidates_by_domain_quota

    # 1. Track B strips any `site:...` operator emitted by LLM
    def _site_mock(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": json.dumps(
                                    {
                                        "intent_summary": "Burgundy winter sweater",
                                        "sub_queries": [
                                            "site:nordstrom.com burgundy crewneck sweater",
                                            "SITE:macys.com wine cable knit pullover",
                                            "merlot cashmere turtleneck US brand",
                                        ],
                                    }
                                ),
                            }
                        ],
                    }
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_site_mock)) as c:
        res = expand_semantic_intent_openai(query="burgundy sweater", api_key="synthetic-r6", client=c)
    assert res.used_fallback is False
    assert all("site:" not in q.lower() for q in res.sub_queries)
    assert res.sub_queries[0] == "burgundy crewneck sweater"

    # 2. Round 2 expansion is category-agnostic (no hardcoded "apparel")
    r2_qs = expand_us_shopping_queries("ceramic pour over coffee dripper", round_index=2)
    assert all("apparel" not in q.lower() for q in r2_qs)

    # 3. UI helper buttons like showSizeDetails/sizeGuide are NOT misclassified as unmapped option controls,
    # while genuine unmapped size pickers ARE still extracted.
    html_ui = """
    <html><body>
      <button name="showSizeDetails" value="open">Size Details</button>
      <button name="size-guide" value="guide">Size Guide</button>
      <select name="size"><option value="S">S</option><option value="M">M</option></select>
    </body></html>
    """
    dom_opts, _ = extract_dom_option_controls(html_ui)
    assert "showsizedetails" not in dom_opts
    assert "size-guide" not in dom_opts
    assert dom_opts.get("size") == {"S", "M"}

    # 4. Schema.org shippingDetails.shippingDestination.addressCountry verifies US (and rejects non-US)
    ev_us = _detect_us_eligibility(
        html_text="<html><body><p>$85</p></body></html>",
        final_url="https://brand.example/products/dripper",
        sha="a" * 64,
        http_status=200,
        offers_list=[
            {
                "@type": "Offer",
                "priceCurrency": "USD",
                "shippingDetails": {
                    "@type": "OfferShippingDetails",
                    "shippingDestination": {"@type": "DefinedRegion", "addressCountry": "US"},
                },
            }
        ],
    )
    assert ev_us.locator == "jsonld:shippingDestination"
    with pytest.raises(CandidateSkipError) as exc_non_us:
        _detect_us_eligibility(
            html_text="<html><body><p>$85</p></body></html>",
            final_url="https://brand.example/products/dripper",
            sha="a" * 64,
            http_status=200,
            offers_list=[
                {
                    "@type": "Offer",
                    "priceCurrency": "USD",
                    "shippingDetails": {
                        "@type": "OfferShippingDetails",
                        "shippingDestination": {"@type": "DefinedRegion", "addressCountry": "CA"},
                    },
                }
            ],
        )
    assert exc_non_us.value.reason == "non_us_eligibility"

    # 5. Default 1-per-domain first-pass prioritization & immediate 429 domain short-circuit
    cands = [
        RankedCandidate("https://a.example/p/1", "https://a.example/p/1", 0.9),
        RankedCandidate("https://a.example/p/2", "https://a.example/p/2", 0.8),
        RankedCandidate("https://b.example/p/1", "https://b.example/p/1", 0.7),
    ]
    ordered = prioritize_candidates_by_domain_quota(cands)
    assert [c.canonical_url for c in ordered] == [
        "https://a.example/p/1",
        "https://b.example/p/1",
        "https://a.example/p/2",
    ]

    class _Prov429(DiscoveryProvider):
        name = "mock_429"
        supports_concurrency = False

        def search(self, sub_query: str, *, max_results: int = 10, timeout_s: float = 15.0) -> list[SearchHit]:
            return [
                SearchHit("https://rl.example/products/a", "", "", 1, sub_query, self.name),
                SearchHit("https://rl.example/products/b", "", "", 2, sub_query, self.name),
            ]

    hits_seen: list[str] = []

    def _h429(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/robots.txt":
            return httpx.Response(404)
        hits_seen.append(req.url.path)
        return httpx.Response(429)

    with httpx.Client(transport=httpx.MockTransport(_h429)) as c:
        out = run_live_search(
            query="sweater",
            provider_name="openai",
            provider=_Prov429(),
            fetcher=LiveHttpFetcher(client=c),
            budget=BudgetConfig(max_results=2, max_candidates=10, max_discovery_rounds=1),
            enable_vision_rerank=False,
        )
    assert hits_seen == ["/products/a"]
    reasons = [e.skip_reason for e in out.ledger.candidates]
    assert reasons == ["http_429_rate_limited", "domain_short_circuited"]


def test_recall_r2_pickers_does_not_ship_and_streaming_domain_quota() -> None:
    """Recall R2: keep product-details-size/color-toggle/size-toggle pickers, reject doesNotShip US, preserve quota on queue refresh."""
    from dalet_search.acquisition import (
        SnapshotBundle,
        _detect_us_eligibility,
        compute_snapshot_sha256,
        parse_snapshot_to_ir,
    )
    from dalet_search.contract.completeness import extract_dom_option_controls
    from dalet_search.models import CandidateSkipError, RankedCandidate
    from dalet_search.pipeline import prioritize_candidates_by_domain_quota

    # 1. Generic words like details/toggle must NOT suppress real size/color controls under singleton gate
    for picker_html, expected_key in (
        ('<select id="product-details-size"><option value="S">S</option><option value="M" disabled>M</option></select>', "product-details-size"),
        ('<input type="radio" name="color-toggle" value="Blue" checked><input type="radio" name="color-toggle" value="Black" disabled>', "color-toggle"),
        ('<button name="size-toggle" value="S">S</button><button name="size-toggle" value="M" disabled>M</button>', "size-toggle"),
    ):
        opts, _ = extract_dom_option_controls(picker_html)
        assert expected_key in opts and len(opts[expected_key]) == 2
        url = "https://shop.example/products/tee"
        data = {
            "@context": "https://schema.org",
            "@type": "Product",
            "name": "River cotton tee",
            "brand": {"@type": "Brand", "name": "River"},
            "url": url,
            "sku": "RT001",
            "image": "https://shop.example/img/tee.jpg",
            "offers": {
                "@type": "Offer",
                "url": url,
                "price": "32.00",
                "priceCurrency": "USD",
                "availability": "https://schema.org/InStock",
            },
        }
        html = f'<html lang="en-US"><head><script type="application/ld+json">{json.dumps(data)}</script></head><body><form>{picker_html}</form></body></html>'
        snap = SnapshotBundle(
            requested_url=url,
            final_url=url,
            http_status=200,
            observed_at="2026-12-25T10:00:00.000Z",
            snapshot_sha256=compute_snapshot_sha256(html.encode()),
            html_text=html,
        )
        with pytest.raises(CandidateSkipError) as exc_pick:
            parse_snapshot_to_ir(snap)
        assert exc_pick.value.reason == "unverified_variant_completeness"

    # 2. doesNotShip=true for US (alone or with CA positive) MUST be rejected; US positive + CA excluded passes
    for ship_payload in (
        {"@type": "OfferShippingDetails", "shippingDestination": {"@type": "DefinedRegion", "addressCountry": "US"}, "doesNotShip": True},
        [
            {"@type": "OfferShippingDetails", "shippingDestination": {"@type": "DefinedRegion", "addressCountry": "CA"}},
            {"@type": "OfferShippingDetails", "shippingDestination": {"@type": "DefinedRegion", "addressCountry": "US"}, "doesNotShip": True},
        ],
    ):
        with pytest.raises(CandidateSkipError) as exc_dns:
            _detect_us_eligibility(
                html_text="<html><body>$32</body></html>",
                final_url="https://shop.example/products/tee",
                sha="a" * 64,
                http_status=200,
                offers_list=[{"@type": "Offer", "priceCurrency": "USD", "shippingDetails": ship_payload}],
            )
        assert exc_dns.value.reason == "non_us_eligibility"

    ev_ok = _detect_us_eligibility(
        html_text="<html><body>$32</body></html>",
        final_url="https://shop.example/products/tee",
        sha="a" * 64,
        http_status=200,
        offers_list=[
            {
                "@type": "Offer",
                "priceCurrency": "USD",
                "shippingDetails": [
                    {"@type": "OfferShippingDetails", "shippingDestination": {"@type": "DefinedRegion", "addressCountry": "US"}},
                    {"@type": "OfferShippingDetails", "shippingDestination": {"@type": "DefinedRegion", "addressCountry": "CA"}, "doesNotShip": True},
                ],
            }
        ],
    )
    assert ev_ok.locator == "jsonld:shippingDestination"

    # 3. Streaming queue refresh seeded with dispatched_domain_counts keeps untried domain G ahead of A2
    refreshed = prioritize_candidates_by_domain_quota(
        [
            RankedCandidate("https://a.example/products/2", "https://a.example/products/2", 0.9),
            RankedCandidate("https://g.example/products/1", "https://g.example/products/1", 0.5),
        ],
        prior_domain_counts={"a.example": 1},
    )
    assert [c.canonical_url for c in refreshed] == [
        "https://g.example/products/1",
        "https://a.example/products/2",
    ]


def test_price_preference_ranking_cheaper_budget_and_prompt_injection() -> None:
    """Price preference ('cheaper is better' / 'under $80') sorts in-stock items by price, demotes sold-out, preserves V6 bytes."""
    from dalet_search.rerank import detect_price_preference

    assert detect_price_preference("breathable linen shirt, cheaper is better") == ("low", None)
    assert detect_price_preference("linen shirt under $80") == ("low", 80.0)
    assert detect_price_preference("luxury cashmere sweater") == ("high", None)
    assert detect_price_preference("burgundy sweater", "no specified budget") == ("none", None)

    base_rec = _make_verified_record("01_shopify_multi_variant.json")

    def _mk(code: str, price_dollars: int, *, sold_out: bool = False) -> dict[str, Any]:
        rec = json.loads(json.dumps(base_rec))
        rec["item_code"] = code
        for v in rec["variants"]:
            v["price_minor"] = price_dollars * 100
            v["availability"] = "out_of_stock" if sold_out else "in_stock"
        return rec

    # 1. "cheaper is better" under heuristic_fallback: $198, $49, $64, $69, $124 + sold-out $20
    recs = [
        _mk("itm_198", 198),
        _mk("itm_49", 49),
        _mk("itm_64", 64),
        _mk("itm_69", 69),
        _mk("itm_124", 124),
        _mk("itm_20_oos", 20, sold_out=True),
    ]
    before_by_code = {r["item_code"]: json.dumps(r, sort_keys=True) for r in recs}
    ranked, rr = rerank_verified_products(
        records=recs,
        query="breathable linen shirt, cheaper is better",
        max_results=6,
        api_key=None,
        enable_vision=False,
    )
    assert rr.rerank_mode == "heuristic_fallback"
    assert [r["item_code"] for r in ranked] == [
        "itm_49",
        "itm_64",
        "itm_69",
        "itm_124",
        "itm_198",
        "itm_20_oos",
    ]
    assert "$49.00" in rr.match_reasons["itm_49"]
    for r in ranked:
        assert json.dumps(r, sort_keys=True) == before_by_code[r["item_code"]]

    # 2. Explicit budget "under $80" prioritizes in-budget in-stock items ahead of over-budget & sold-out
    recs_b = [_mk("itm_95", 95), _mk("itm_75", 75), _mk("itm_49", 49), _mk("itm_120", 120), _mk("itm_25_oos", 25, sold_out=True)]
    ranked_b, rr_b = rerank_verified_products(
        records=recs_b,
        query="linen shirt under $80",
        max_results=5,
        api_key=None,
        enable_vision=False,
    )
    assert [r["item_code"] for r in ranked_b] == ["itm_49", "itm_75", "itm_95", "itm_120", "itm_25_oos"]
    assert "Within $80 budget" in rr_b.match_reasons["itm_49"]

    # 3. Vision/text rerank prompts include explicit price preference & verified min_price_usd
    seen_prompts: list[str] = []

    def _capture_prompt(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_prompts.append(json.dumps(body.get("input")))
        return httpx.Response(
            200,
            json={
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": json.dumps({"ranked": [{"id": 2, "why": "Best value at $49"}]}),
                            }
                        ],
                    }
                ]
            },
        )

    class _TinyImgFetcher:
        supports_concurrency = True

        def fetch_image_bytes(self, *a: Any, **kw: Any) -> tuple[bytes, str]:
            return _TINY_PNG, "image/png"

    with httpx.Client(transport=httpx.MockTransport(_capture_prompt)) as c:
        ranked_vis, rr_vis = rerank_verified_products(
            records=[_mk("itm_198", 198), _mk("itm_49", 49)],
            query="breathable linen shirt, cheaper is better",
            max_results=2,
            api_key="synthetic-price-pref",
            fetcher=_TinyImgFetcher(),  # type: ignore[arg-type]
            enable_vision=True,
            client=c,
        )
        ranked_llm, rr_llm = rerank_verified_products(
            records=[_mk("itm_198", 198), _mk("itm_49", 49)],
            query="breathable linen shirt, cheaper is better",
            max_results=2,
            api_key="synthetic-price-pref",
            enable_vision=False,
            client=c,
        )
    assert rr_vis.rerank_mode == "vision" and [r["item_code"] for r in ranked_vis] == ["itm_49", "itm_198"]
    assert rr_llm.rerank_mode == "text_fallback" and [r["item_code"] for r in ranked_llm] == ["itm_49", "itm_198"]
    assert len(seen_prompts) == 2
    for prompt_blob in seen_prompts:
        assert "Price preference: low" in prompt_blob
        assert "min_price_usd" in prompt_blob and "49.0" in prompt_blob


def test_model_rerank_enforces_stock_and_price_priorities_pre_truncation() -> None:
    """Conflicting model rankings in both vision and text_fallback enforce availability & price priority before truncation while preserving neutral model order and V6 bytes."""
    base_rec = _make_verified_record("01_shopify_multi_variant.json")

    def _mk_cents(code: str, price_minor: int, *, sold_out: bool = False) -> dict[str, Any]:
        rec = json.loads(json.dumps(base_rec))
        rec["item_code"] = code
        for v in rec["variants"]:
            v["price_minor"] = price_minor
            v["availability"] = "out_of_stock" if sold_out else "in_stock"
        return rec

    class _TinyImgFetcher:
        supports_concurrency = True

        def fetch_image_bytes(self, *a: Any, **kw: Any) -> tuple[bytes, str]:
            return _TINY_PNG, "image/png"

    def _mock_client(ranked_ids: list[int]) -> httpx.Client:
        payload = {
            "output": [
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": json.dumps(
                                {"ranked": [{"id": i, "why": f"Model note for #{i}"} for i in ranked_ids]}
                            ),
                        }
                    ],
                }
            ]
        }
        return httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, json=payload)))

    # 1. Reversed complete model order [5,4,3,2,1] across vision & text_fallback for under $80 (truncated to 3), cheaper, and luxury
    five = [
        _mk_cents("itm_4899", 4899),
        _mk_cents("itm_5790", 5790),
        _mk_cents("itm_6200", 6200),
        _mk_cents("itm_9800", 9800),
        _mk_cents("itm_19800", 19800),
    ]
    before_five = {r["item_code"]: json.dumps(r, sort_keys=True) for r in five}
    cases = [
        ("linen shirt under $80", 3, [5, 4, 3, 2, 1], ["itm_4899", "itm_5790", "itm_6200"]),
        ("breathable linen shirt, cheaper is better", 5, [5, 4, 3, 2, 1], ["itm_4899", "itm_5790", "itm_6200", "itm_9800", "itm_19800"]),
        ("luxury linen shirt", 5, [1, 2, 3, 4, 5], ["itm_19800", "itm_9800", "itm_6200", "itm_5790", "itm_4899"]),
    ]
    for enable_vis, expected_mode in ((True, "vision"), (False, "text_fallback")):
        for q, limit, model_ids, expected_codes in cases:
            with _mock_client(model_ids) as c:
                ranked, rr = rerank_verified_products(
                    records=five,
                    query=q,
                    max_results=limit,
                    api_key="synthetic-r2-price",
                    fetcher=_TinyImgFetcher() if enable_vis else None,  # type: ignore[arg-type]
                    enable_vision=enable_vis,
                    client=c,
                )
            assert rr.rerank_mode == expected_mode
            assert [r["item_code"] for r in ranked] == expected_codes
            assert all(rr.match_reasons[r["item_code"]].startswith("Model note for #") for r in ranked)
            for r in ranked:
                assert json.dumps(r, sort_keys=True) == before_five[r["item_code"]]

    # 2. Conflicting stock order: sold-out $20 ranked #1 by model [3,2,1] is demoted last in both vision & text_fallback
    stock_recs = [_mk_cents("itm_49", 4900), _mk_cents("itm_198", 19800), _mk_cents("itm_20_oos", 2000, sold_out=True)]
    before_stock = {r["item_code"]: json.dumps(r, sort_keys=True) for r in stock_recs}
    for enable_vis, expected_mode in ((True, "vision"), (False, "text_fallback")):
        with _mock_client([3, 2, 1]) as c:
            ranked_low, rr_low = rerank_verified_products(
                records=stock_recs,
                query="cheaper linen shirt",
                max_results=3,
                api_key="synthetic-r2-stock",
                fetcher=_TinyImgFetcher() if enable_vis else None,  # type: ignore[arg-type]
                enable_vision=enable_vis,
                client=c,
            )
            ranked_neutral, rr_neutral = rerank_verified_products(
                records=stock_recs,
                query="red clothes",
                max_results=3,
                api_key="synthetic-r2-stock",
                fetcher=_TinyImgFetcher() if enable_vis else None,  # type: ignore[arg-type]
                enable_vision=enable_vis,
                client=c,
            )
        assert rr_low.rerank_mode == expected_mode and [r["item_code"] for r in ranked_low] == ["itm_49", "itm_198", "itm_20_oos"]
        assert rr_neutral.rerank_mode == expected_mode and [r["item_code"] for r in ranked_neutral] == ["itm_198", "itm_49", "itm_20_oos"]
        for r in ranked_low + ranked_neutral:
            assert json.dumps(r, sort_keys=True) == before_stock[r["item_code"]]

    # 3. Neutral query ("red clothes") with all in-stock candidates preserves exact model order [3,1,2] in both modes
    neutral_recs = [_mk_cents("itm_a", 4900), _mk_cents("itm_b", 6900), _mk_cents("itm_c", 19800)]
    for enable_vis, expected_mode in ((True, "vision"), (False, "text_fallback")):
        with _mock_client([3, 1, 2]) as c:
            ranked_n, rr_n = rerank_verified_products(
                records=neutral_recs,
                query="red clothes",
                max_results=3,
                api_key="synthetic-r2-neutral",
                fetcher=_TinyImgFetcher() if enable_vis else None,  # type: ignore[arg-type]
                enable_vision=enable_vis,
                client=c,
            )
        assert rr_n.rerank_mode == expected_mode
        assert [r["item_code"] for r in ranked_n] == ["itm_c", "itm_a", "itm_b"]

    # 4. Heuristic over-budget item under "$80" is not labeled "Lower-priced"
    _, rr_h = rerank_verified_products(records=five, query="linen shirt under $80", max_results=5, api_key=None, enable_vision=False)
    assert "Lower-priced" not in rr_h.match_reasons["itm_19800"]
    assert "Within $80 budget" in rr_h.match_reasons["itm_4899"]
