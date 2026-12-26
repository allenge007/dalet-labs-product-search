"""Security & BYOK unit/integration tests for public BYOK mode, CORS, rate limiting,
anti-SSRF guards, and GitHub Pages recorded showcase validation.

Zero live network calls and zero real API keys.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time
from typing import Any

import httpx
import pytest

from dalet_search.web import jobs as web_jobs, server as web_server
from dalet_search.acquisition import LiveHttpFetcher
from dalet_search.discovery import get_discovery_provider
from dalet_search.models import BudgetConfig, CandidateSkipError
from dalet_search.pipeline import run_acquire_urls
from dalet_search.contract.validation import run_official_validator_cli

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
DOCS_DIR = REPO_ROOT / "docs"


def _http_req(
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | str | None = None,
) -> tuple[int, dict[str, str], str]:
    conn = HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        raw_body: bytes | None
        if isinstance(body, str):
            raw_body = body.encode("utf-8")
        else:
            raw_body = body
        conn.request(method, path, body=raw_body, headers=headers or {})
        resp = conn.getresponse()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, resp.read().decode("utf-8")
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 1. Public BYOK Isolation, Env-Key Ignoring, Concurrency & Key Redaction
# ---------------------------------------------------------------------------


def test_public_byok_ignores_env_keys_blocks_query_string_and_redacts_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-server-env-secret-DO-NOT-USE-9999")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaServerEnvSecretDoNotUse99999999")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-server-env-secret-9999999")

    server = web_server.create_demo_server(
        host="127.0.0.1",
        port=0,
        public_byok=True,
        sample_dir=tmp_path,  # must be ignored in public_byok mode
        cors_origins=["https://allenge007.github.io"],
    )
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        # 1. /api/health returns clean mode & providers with zero env/path leaks
        st, hdrs, raw = _http_req(
            port,
            "GET",
            "/api/health",
            headers={"Origin": "https://allenge007.github.io"},
        )
        assert st == 200
        health = json.loads(raw)
        assert health == {"ok": True, "mode": "public-byok", "providers": ["anthropic", "gemini", "openai"]}
        assert hdrs.get("access-control-allow-origin") == "https://allenge007.github.io"
        assert str(tmp_path) not in raw and "sk-server-env" not in raw

        # 2. Missing X-Provider-Api-Key returns 400 even though server env vars are set
        st_no_key, _, raw_no_key = _http_req(
            port,
            "POST",
            "/api/search",
            headers={
                "Content-Type": "application/json",
                "Origin": "https://allenge007.github.io",
            },
            body=json.dumps({"query": "linen shirt"}),
        )
        assert st_no_key == 400
        assert "X-Provider-Api-Key" in raw_no_key
        assert "sk-server-env" not in raw_no_key

        # 3. API key in URL query string is rejected with 400
        st_qs, _, raw_qs = _http_req(
            port,
            "POST",
            "/api/search?api_key=sk-leaked-in-url-1234567890",
            headers={
                "Content-Type": "application/json",
                "X-Provider-Api-Key": "sk-header-key-1234567890",
            },
            body=json.dumps({"query": "linen shirt"}),
        )
        assert st_qs == 400
        assert "query string" in raw_qs.lower()
        assert "sk-leaked-in-url" not in raw_qs

        # 4. Input guards: bad provider, injected model, limit > 5, query > 400 chars, body > 16 KiB
        base_hdrs = {
            "Content-Type": "application/json",
            "X-Provider-Api-Key": "sk-valid-user-key-abcdef123456",
        }
        assert _http_req(port, "POST", "/api/search", headers=base_hdrs, body=json.dumps({"query": "shirt", "provider": "evil"}))[0] == 400
        assert _http_req(port, "POST", "/api/search", headers=base_hdrs, body=json.dumps({"query": "shirt", "provider": "gemini", "model": "../evil:run"}))[0] == 400
        assert _http_req(port, "POST", "/api/search", headers=base_hdrs, body=json.dumps({"query": "shirt", "limit": 6}))[0] == 400
        assert _http_req(port, "POST", "/api/search", headers=base_hdrs, body=json.dumps({"query": "x" * 401}))[0] == 400
        oversized = json.dumps({"query": "shirt", "pad": "a" * (17 * 1024)})
        assert _http_req(port, "POST", "/api/search", headers=base_hdrs, body=oversized)[0] == 413

        # 5. Simulated ValueError containing caller API key is redacted to [REDACTED]
        user_secret = "sk-caller-secret-canary-7777777"

        def _boom(**kw: Any) -> dict[str, Any]:
            raise ValueError(f"Upstream rejected Authorization: Bearer {kw['api_key']} ({user_secret})")

        monkeypatch.setattr(web_jobs, "execute_live_demo_search", _boom)
        st_err, _, raw_err = _http_req(
            port,
            "POST",
            "/api/search",
            headers={
                "Content-Type": "application/json",
                "X-Provider-Api-Key": user_secret,
            },
            body=json.dumps({"query": "linen shirt", "provider": "openai", "limit": 3}),
        )
        assert st_err == 400
        assert user_secret not in raw_err
        assert "[REDACTED]" in raw_err

        # 6. Zero disk persistence: no latest_live.json created in tmp_path
        assert not (tmp_path / "latest_live.json").exists()
        st_lat, _, raw_lat = _http_req(port, "GET", "/api/latest-live")
        assert st_lat == 200 and json.loads(raw_lat) == {"available": False, "data": None}
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=5)


def test_per_request_byok_concurrent_isolation_across_all_providers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent requests with distinct keys across OpenAI/Gemini/Anthropic never cross-contaminate or touch os.environ."""
    env_before = dict(os.environ)
    seen_calls: list[tuple[str, str, str]] = []
    seen_lock = threading.Lock()
    barrier = threading.Barrier(3)

    def _capture_exec(**kw: Any) -> dict[str, Any]:
        # Verify providers can be constructed directly with per-request key without touching os.environ
        prov = get_discovery_provider(kw["provider"], api_key=kw["api_key"], model=kw["model"])
        assert getattr(prov, "api_key") == kw["api_key"]
        barrier.wait(timeout=3.0)
        with seen_lock:
            seen_calls.append((kw["provider"], kw["model"], kw["api_key"]))
        return {
            "mode": "live",
            "query": kw["query"],
            "provider": kw["provider"],
            "model": kw["model"],
            "elapsed_s": 0.1,
            "budget": {"max_results": kw["max_results"], "max_candidates": 30, "max_discovery_rounds": 3},
            "official_cli_passed": True,
            "products": [],
            "skipped_stores": [],
            "search_errors": [],
            "rounds": [],
            "summary": {"accepted_count": 0, "skipped_stores_count": 0, "search_errors_count": 0},
        }

    monkeypatch.setattr(web_jobs, "execute_live_demo_search", _capture_exec)
    server = web_server.create_demo_server(
        host="127.0.0.1",
        port=0,
        public_byok=True,
        max_concurrency=3,
        rate_limit_max=20,
    )
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        reqs = [
            ("openai", "gpt-6-luna", "sk-openai-user-A-111111111"),
            ("gemini", "gemini-2.5-flash", "AIzaGeminiUserB222222222222"),
            ("anthropic", "claude-sonnet-4-6", "sk-ant-user-C-33333333333"),
        ]

        def _fire(item: tuple[str, str, str]) -> tuple[int, dict[str, Any]]:
            prov_name, model_name, key = item
            st, _, raw = _http_req(
                port,
                "POST",
                "/api/search",
                headers={"Content-Type": "application/json", "X-Provider-Api-Key": key},
                body=json.dumps({"query": f"query-{prov_name}", "provider": prov_name, "model": model_name, "limit": 5}),
            )
            assert key not in raw
            return st, json.loads(raw)

        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(_fire, reqs))

        assert all(st == 200 for st, _ in results)
        assert sorted(seen_calls) == sorted(reqs)
        assert dict(os.environ) == env_before

        # Cross-user job isolation: User B's key cannot read User A's async job
        st_j, _, raw_j = _http_req(
            port,
            "POST",
            "/api/search-jobs",
            headers={"Content-Type": "application/json", "X-Provider-Api-Key": "sk-userA-job-key-1111111"},
            body=json.dumps({"query": "linen shirt", "provider": "openai", "limit": 2}),
        )
        assert st_j == 202
        job_id = json.loads(raw_j)["job_id"]
        # Wrong key -> 404 (not found / isolated); missing key -> 403
        assert _http_req(port, "GET", f"/api/search-jobs/{job_id}")[0] == 403
        assert _http_req(port, "GET", f"/api/search-jobs/{job_id}", headers={"X-Provider-Api-Key": "sk-userB-wrong-key-222222"})[0] == 404
        assert _http_req(port, "GET", f"/api/search-jobs/{job_id}", headers={"X-Provider-Api-Key": "sk-userA-job-key-1111111"})[0] == 200
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=5)


# ---------------------------------------------------------------------------
# 2. CORS Whitelist & Sliding-Window Rate Limiting + Trust-Proxy
# ---------------------------------------------------------------------------


def test_public_byok_cors_preflight_rate_limit_and_trust_proxy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        web_jobs,
        "execute_live_demo_search",
        lambda **kw: {"mode": "live", "products": [], "skipped_stores": [], "search_errors": []},
    )
    server = web_server.create_demo_server(
        host="127.0.0.1",
        port=0,
        public_byok=True,
        cors_origins=["https://allenge007.github.io"],
        trust_proxy=False,
        rate_limit_max=2,
        rate_limit_window_s=600.0,
    )
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        # 1. Allowed CORS preflight
        st_ok, h_ok, _ = _http_req(
            port,
            "OPTIONS",
            "/api/search-jobs",
            headers={
                "Origin": "https://allenge007.github.io",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type, X-Provider-Api-Key",
            },
        )
        assert st_ok == 204
        assert h_ok.get("access-control-allow-origin") == "https://allenge007.github.io"
        assert "X-Provider-Api-Key" in (h_ok.get("access-control-allow-headers") or "")

        # 2. Disallowed Origin rejected on OPTIONS and POST without ACAO header
        st_bad_opt, h_bad_opt, _ = _http_req(
            port, "OPTIONS", "/api/search", headers={"Origin": "https://evil.example"}
        )
        assert st_bad_opt == 403
        assert "access-control-allow-origin" not in h_bad_opt

        st_bad_post, h_bad_post, _ = _http_req(
            port,
            "POST",
            "/api/search",
            headers={
                "Origin": "https://evil.example",
                "Content-Type": "application/json",
                "X-Provider-Api-Key": "sk-test-key-1234567890",
            },
            body=json.dumps({"query": "shirt"}),
        )
        assert st_bad_post == 403
        assert "access-control-allow-origin" not in h_bad_post

        # 3. Rate limit (2/window) ignores spoofed X-Forwarded-For when trust_proxy=False
        good_hdrs = {
            "Origin": "https://allenge007.github.io",
            "Content-Type": "application/json",
            "X-Provider-Api-Key": "sk-rate-test-1234567890",
        }
        assert _http_req(port, "POST", "/api/search", headers={**good_hdrs, "X-Forwarded-For": "1.1.1.1"}, body=json.dumps({"query": "q1"}))[0] == 200
        assert _http_req(port, "POST", "/api/search", headers={**good_hdrs, "X-Forwarded-For": "2.2.2.2"}, body=json.dumps({"query": "q2"}))[0] == 200
        st_rl, h_rl, _ = _http_req(port, "POST", "/api/search", headers={**good_hdrs, "X-Forwarded-For": "3.3.3.3"}, body=json.dumps({"query": "q3"}))
        assert st_rl == 429
        assert int(h_rl.get("retry-after", "0")) >= 1
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=5)

    # 4. With trust_proxy=True, rightmost X-Forwarded-For IP is used (leftmost spoofing cannot bypass limit)
    srv_proxy = web_server.create_demo_server(
        host="127.0.0.1",
        port=0,
        public_byok=True,
        trust_proxy=True,
        rate_limit_max=1,
        rate_limit_window_s=600.0,
    )
    p2 = srv_proxy.server_address[1]
    th2 = threading.Thread(target=srv_proxy.serve_forever, daemon=True)
    th2.start()
    try:
        hdrs = {"Content-Type": "application/json", "X-Provider-Api-Key": "sk-proxy-test-1234567890"}
        assert _http_req(p2, "POST", "/api/search", headers={**hdrs, "X-Forwarded-For": "9.9.9.9, 198.51.100.10"}, body=json.dumps({"query": "q1"}))[0] == 200
        # Same rightmost real IP with different spoofed leftmost IP MUST still hit 429
        assert _http_req(p2, "POST", "/api/search", headers={**hdrs, "X-Forwarded-For": "8.8.8.8, 198.51.100.10"}, body=json.dumps({"query": "q2"}))[0] == 429
        # Different rightmost real IP gets its own bucket
        assert _http_req(p2, "POST", "/api/search", headers={**hdrs, "X-Forwarded-For": "198.51.100.11"}, body=json.dumps({"query": "q3"}))[0] == 200
    finally:
        srv_proxy.shutdown()
        srv_proxy.server_close()
        th2.join(timeout=5)


# ---------------------------------------------------------------------------
# 3. Anti-SSRF Guard (Direct IPs, IPv4-Mapped IPv6, DNS, Ports & Redirects)
# ---------------------------------------------------------------------------


def test_ssrf_blocks_private_loopback_metadata_mapped_ipv6_dns_and_redirects_but_allows_public() -> None:
    seen_urls: list[str] = []
    good_raw = json.loads((FIXTURES_DIR / "01_shopify_multi_variant.json").read_text(encoding="utf-8"))

    def handler(req: httpx.Request) -> httpx.Response:
        seen_urls.append(str(req.url))
        if req.url.path == "/robots.txt":
            return httpx.Response(404)
        if req.url.host == "redir-evil.example":
            return httpx.Response(302, headers={"Location": "http://127.0.0.1:5000/fava/account"})
        if req.url.path.endswith(".js"):
            return httpx.Response(200, json=good_raw["shopify_js"])
        if req.url.path.endswith(".json"):
            return httpx.Response(200, json=good_raw["shopify_json"])
        return httpx.Response(200, text=good_raw["html"])

    def resolver(host: str, port: int) -> list[str]:
        if host == "private-dns.example":
            return ["10.0.0.5"]
        if host == "mixed-dns.example":
            return ["93.184.216.34", "169.254.169.254"]
        return ["93.184.216.34"]

    blocked_targets = [
        "http://127.0.0.1/admin",
        "http://localhost/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/secret",
        "http://[::1]/secret",
        "http://[::ffff:127.0.0.1]/secret",
        "http://[::ffff:169.254.169.254]/latest/meta-data/",
        "https://public-shop.example:5000/products/test",
        "file:///etc/passwd",
        "https://private-dns.example/products/test",
        "https://mixed-dns.example/products/test",
    ]

    with httpx.Client(transport=httpx.MockTransport(handler)) as c:
        fetcher = LiveHttpFetcher(client=c, enforce_ssrf=True, ip_resolver=resolver)
        for bad_url in blocked_targets:
            with pytest.raises(CandidateSkipError) as exc_info:
                fetcher.fetch_snapshot(bad_url)
            assert exc_info.value.reason == "ssrf_blocked", f"Expected ssrf_blocked for {bad_url}"

        # ZERO HTTP requests should have fired for any of the direct blocked targets
        assert seen_urls == []

        # Public URL redirecting 302 -> http://127.0.0.1:5000/ MUST block before contacting 127.0.0.1
        out_redir = run_acquire_urls(
            urls=["https://redir-evil.example/products/redirect-trap"],
            fetcher=fetcher,
        )
        assert len(out_redir.records) == 0
        assert any(cand.skip_reason == "ssrf_blocked" for cand in out_redir.ledger.candidates)
        assert not any("127.0.0.1" in u for u in seen_urls)

        # Positive control: legitimate public IP (93.184.216.34) on port 443 succeeds!
        out_ok = run_acquire_urls(urls=[good_raw["url"]], fetcher=fetcher)
        assert len(out_ok.records) == 1


# ---------------------------------------------------------------------------
# 4. GitHub Pages Recorded Showcase Official V6 Validation & Static Hygiene
# ---------------------------------------------------------------------------


def test_docs_recorded_runs_pass_official_v6_validator_and_pages_html_is_clean() -> None:
    rec_path = DOCS_DIR / "recorded-runs.json"
    html_path = DOCS_DIR / "index.html"
    assert rec_path.is_file(), "docs/recorded-runs.json must exist for GitHub Pages"
    assert html_path.is_file(), "docs/index.html must exist for GitHub Pages"

    bundle = json.loads(rec_path.read_text(encoding="utf-8"))
    runs = bundle.get("runs") or []
    independent_runs = [r for r in runs if not r.get("derived_view")]
    assert len(independent_runs) >= 2, "Must bundle at least 2 independent real 5-item live runs"

    seen_timestamps: set[str] = set()
    seen_queries: set[str] = set()
    seen_indep_codes: set[str] = set()
    for r in independent_runs:
        prods = r.get("products") or []
        assert len(prods) == 5, f"Independent run {r.get('id')} must contain 5 verified products"
        ts = str(r.get("generated_at") or "")
        q = str(r.get("query") or "").strip().lower()
        assert ts and ts not in seen_timestamps, f"Duplicate or missing generated_at on {r.get('id')}"
        assert q and q not in seen_queries, f"Duplicate query on {r.get('id')}"
        seen_timestamps.add(ts)
        seen_queries.add(q)
        codes = {p["item_code"] for p in prods}
        assert len(codes) == 5 and codes.isdisjoint(seen_indep_codes), "Independent runs must have disjoint item_codes"
        seen_indep_codes.update(codes)

    for r in runs:
        label_low = str(r.get("label") or "").lower()
        rm = str(r.get("rerank_mode") or "")
        if "visual" in label_low:
            assert rm == "vision", f"Label {r.get('label')!r} claims visual rank but rerank_mode={rm!r}"
        if r.get("derived_view"):
            assert "derived" in label_low, f"Derived view {r.get('id')} must be explicitly labeled derived"

    all_records: list[dict[str, Any]] = []
    for run in runs:
        for p in run.get("products") or []:
            assert isinstance(p.get("v6_record"), dict)
            all_records.append(p["v6_record"])
    assert len(all_records) >= 10

    with tempfile.TemporaryDirectory(prefix="dalet-docs-v6-") as td:
        paths: list[Path] = []
        for idx, rec in enumerate(all_records, start=1):
            fp = Path(td) / f"{idx:02d}_{rec['item_code'][:14]}.json"
            fp.write_text(json.dumps(rec), encoding="utf-8")
            paths.append(fp)
        cli_res = run_official_validator_cli(paths)
    assert cli_res.passed is True and cli_res.returncode == 0

    # Privacy & hygiene checks on docs/index.html and docs/recorded-runs.json
    html_text = html_path.read_text(encoding="utf-8")
    rec_text = rec_path.read_text(encoding="utf-8")
    for name, text in (("docs/index.html", html_text), ("docs/recorded-runs.json", rec_text)):
        assert not re.search(r"/(?:Users|Volumes|home)/[A-Za-z0-9_.-]+", text), f"Local path leaked in {name}"
        assert not re.search(r"(?:\bsk-[A-Za-z0-9_-]{16,}|\bAIza[A-Za-z0-9_-]{16,}|\bgho_[A-Za-z0-9_]{10,}|Bearer\s+[A-Za-z0-9._-]{16,})", text), f"Secret token leaked in {name}"
        assert not re.search(r"data:image/", text), f"Image data URI leaked in {name}"
        assert not re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text), f"Email address leaked in {name}"
    assert "localStorage.setItem" not in html_text
    assert "sessionStorage.setItem" not in html_text
    assert "X-Provider-Api-Key" in html_text

    # Syntax-check inline JS of docs/index.html with node --check (zero runtime/syntax errors)
    script_body = html_text.split("<script>")[1].split("</script>")[0]
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
        tf.write(script_body)
        js_path = tf.name
    try:
        proc = subprocess.run(["node", "--check", js_path], capture_output=True, text=True)
        assert proc.returncode == 0, f"docs/index.html JS syntax error: {proc.stderr}"
    finally:
        Path(js_path).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# 5. Security Regressions: Proxy Fail-Closed, IP-Pinned Cookies,
#    Public Root UI, HTTP Framing, Port Validation, and Frontend DOM Isolation
# ---------------------------------------------------------------------------


def test_b4_ssrf_proxy_fail_closed_and_nit5_port_zero_and_image_ports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B4 (P7) & Nit 5: default client disables env proxies; explicit HTTPProxy fails closed; port :0 & non-standard image ports rejected."""
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:8888")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:8888")
    f_default = LiveHttpFetcher(enforce_ssrf=True)
    default_client = f_default._get_client()
    try:
        tr = f_default._effective_transport_for_url(default_client, "https://public-shop.example/products/a")
        assert type(getattr(tr, "_pool", None)).__name__ == "ConnectionPool"
        assert f_default._should_pin_transport(tr) is True
    finally:
        default_client.close()

    # Explicitly constructed proxy client MUST fail closed on fetch_snapshot and fetch_image_bytes under enforce_ssrf=True
    with httpx.Client(proxy="http://127.0.0.1:8888", trust_env=False) as proxy_client:
        f_proxy = LiveHttpFetcher(
            client=proxy_client,
            enforce_ssrf=True,
            ip_resolver=lambda h, p: ["93.184.216.34"],
        )
        with pytest.raises(CandidateSkipError) as exc_info:
            f_proxy.fetch_snapshot("https://public-shop.example/products/a")
        assert exc_info.value.reason == "ssrf_blocked"
        assert f_proxy.fetch_image_bytes("https://public-shop.example/hero.png") is None

    # Nit 5: explicit port :0 is rejected (never treated as default 443/80); non-standard image port rejected by default even with injected client
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200))) as mc:
        f_strict = LiveHttpFetcher(client=mc, enforce_ssrf=True, ip_resolver=lambda h, p: ["93.184.216.34"])
        with pytest.raises(CandidateSkipError) as exc0:
            f_strict.fetch_snapshot("https://public-shop.example:0/products/a")
        assert exc0.value.reason == "ssrf_blocked"
        assert f_strict.fetch_image_bytes("https://public-shop.example:8443/hero.png") is None


def test_b5_ip_pinned_same_site_secure_cookie_preserved_and_cross_domain_isolated() -> None:
    """B5 (P13): IP-pinned direct ConnectionPool sends same-host Secure cookies on .js/.json while blocking subdomain/cross-domain/downgrade."""
    good_raw = json.loads((FIXTURES_DIR / "01_shopify_multi_variant.json").read_text(encoding="utf-8"))
    origin_host = "www.northridgegoods.example"
    js_json_cookies: list[tuple[str, str, str]] = []

    class _DirectPinNet:
        def __init__(self, *, redir_js_to: str | None = None) -> None:
            self.redir_js_to = redir_js_to
            self.did_redir = False
            self.peers: list[tuple[str, int]] = []

        def connect_tcp(self, host: str, port: int, **kw: Any) -> Any:
            self.peers.append((host, port))
            return _Stream(self)

    class _Stream:
        def __init__(self, net: _DirectPinNet) -> None:
            self.net = net
            self.buf = b""

        def start_tls(self, ssl_context: Any, server_hostname: str | None = None, timeout: Any = None) -> "_Stream":
            return self

        def get_extra_info(self, name: str) -> Any:
            return None

        def close(self) -> None:
            return None

        def write(self, buffer: bytes, timeout: Any = None) -> None:
            if not buffer.startswith(b"GET"):
                return
            lines = buffer.decode("latin1").split("\r\n")
            path = lines[0].split()[1]
            hdrs: dict[str, str] = {}
            for ln in lines[1:]:
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    hdrs[k.strip().lower()] = v.strip()
            host_hdr = hdrs.get("host", "")
            cookie_hdr = hdrs.get("cookie", "")
            if path == "/robots.txt":
                self.buf = b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n"
                return
            js_json_cookies.append((host_hdr, path, cookie_hdr))
            if path.endswith(".js"):
                if self.net.redir_js_to and not self.net.did_redir:
                    self.net.did_redir = True
                    self.buf = (
                        f"HTTP/1.1 307 Temporary Redirect\r\nLocation: {self.net.redir_js_to}{path}\r\nContent-Length: 0\r\n\r\n"
                    ).encode("latin1")
                    return
                if "session=secret_tok" not in cookie_hdr:
                    self.buf = b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n"
                    return
                body = json.dumps(good_raw["shopify_js"]).encode("utf-8")
                self.buf = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body
                return
            if path.endswith(".json"):
                if "session=secret_tok" not in cookie_hdr:
                    self.buf = b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n"
                    return
                body = json.dumps(good_raw["shopify_json"]).encode("utf-8")
                self.buf = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body
                return
            body = good_raw["html"].encode("utf-8")
            self.buf = (
                b"HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n"
                b"Set-Cookie: session=secret_tok; Path=/products; Secure; HttpOnly\r\n"
                b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body
            )

        def read(self, max_bytes: int, timeout: Any = None) -> bytes:
            out = self.buf
            self.buf = b""
            return out

    # 1. Positive control: IP-pinned same-host HTTPS sends session cookie to .js and .json
    net_ok = _DirectPinNet()
    tr_ok = httpx.HTTPTransport(trust_env=False)
    tr_ok._pool._network_backend = net_ok
    with httpx.Client(transport=tr_ok, trust_env=False) as c_ok:
        f_ok = LiveHttpFetcher(client=c_ok, enforce_ssrf=True, ip_resolver=lambda h, p: ["93.184.216.34"])
        snap = f_ok.fetch_snapshot(good_raw["url"])
    assert snap.shopify_js is not None and snap.shopify_json is not None
    assert all(peer == ("93.184.216.34", 443) for peer in net_ok.peers)
    by_path = {path: ck for _, path, ck in js_json_cookies}
    assert by_path["/products/merino-everyday-crewneck"] == ""
    assert "session=secret_tok" in by_path["/products/merino-everyday-crewneck.js"]
    assert "session=secret_tok" in by_path["/products/merino-everyday-crewneck.json"]

    # 2. Negative control: IP-pinned redirect to child subdomain or cross-host MUST NOT send host-only Secure cookie
    for target_origin in (f"https://tenant.{origin_host}", "https://other.example", f"http://{origin_host}"):
        js_json_cookies.clear()
        net_iso = _DirectPinNet(redir_js_to=target_origin)
        tr_iso = httpx.HTTPTransport(trust_env=False)
        tr_iso._pool._network_backend = net_iso
        with httpx.Client(transport=tr_iso, trust_env=False) as c_iso:
            f_iso = LiveHttpFetcher(client=c_iso, enforce_ssrf=True, ip_resolver=lambda h, p: ["93.184.216.34"])
            with pytest.raises(CandidateSkipError) as exc_iso:
                f_iso.fetch_snapshot(good_raw["url"])
        assert exc_iso.value.reason == "http_403_blocked"
        child_visits = [ck for idx_v, (host_h, p, ck) in enumerate(js_json_cookies) if p.endswith(".js") and idx_v >= 2]
        assert child_visits and all("session=secret_tok" not in ck for ck in child_visits)


def test_nit2_and_nit4_public_byok_root_ui_and_strict_http_framing() -> None:
    """Nit 2 & Nit 4: public-byok GET / serves BYOK UI (not X-Demo-Token local UI), and rejects Transfer-Encoding / duplicate Content-Length / missing Content-Length."""
    import socket as _sock

    server = web_server.create_demo_server(host="127.0.0.1", port=0, public_byok=True)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        st_root, _, html_root = _http_req(port, "GET", "/")
        assert st_root == 200
        assert "X-Provider-Api-Key" in html_root
        assert "DEMO_CSRF_TOKEN" not in html_root

        st_rec, _, raw_rec = _http_req(port, "GET", "/recorded-runs.json")
        assert st_rec == 200 and "runs" in json.loads(raw_rec)

        def _raw_post(raw_http: bytes) -> int:
            with _sock.create_connection(("127.0.0.1", port), timeout=5) as s:
                s.sendall(raw_http)
                first_line = s.recv(1024).decode("latin1").split("\r\n", 1)[0]
                return int(first_line.split()[1])

        # Transfer-Encoding rejected with 400
        st_te = _raw_post(
            b"POST /api/search HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
            b"X-Provider-Api-Key: sk-frame-test-12345678\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
        )
        assert st_te == 400

        # Duplicate Content-Length rejected with 400
        st_dup = _raw_post(
            b"POST /api/search HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
            b"X-Provider-Api-Key: sk-frame-test-12345678\r\nContent-Length: 16\r\nContent-Length: 16\r\n\r\n{\"query\":\"test\"}"
        )
        assert st_dup == 400

        # Missing Content-Length rejected with 411
        st_miss = _raw_post(
            b"POST /api/search HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
            b"X-Provider-Api-Key: sk-frame-test-12345678\r\n\r\n"
        )
        assert st_miss == 411
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=5)


def test_b1_b2_b3_nit1_pages_frontend_security_in_node_dom() -> None:
    """Node in-memory DOM tests verifying credential isolation, ?api= trust confirmation, XSS escaping, and 401 error summary."""
    html_text = (DOCS_DIR / "index.html").read_text(encoding="utf-8")
    script_body = html_text.split("<script>")[1].split("</script>")[0]
    # Remove top-level init() auto-invocation so harness controls init() cleanly
    script_body = script_body.rsplit("init();", 1)[0]

    harness = r"""
const assert = require("assert");
const els = {};
function mkEl(id, val = "") {
  const cls = new Set();
  return {
    id,
    value: val,
    innerHTML: "",
    textContent: "",
    disabled: false,
    className: "",
    classList: {
      add(c) { cls.add(c); },
      remove(c) { cls.delete(c); },
      contains(c) { return cls.has(c); },
    },
  };
}
[
  ["api-base-input", ""],
  ["provider-select", "openai"],
  ["model-select", "gpt-6-luna"],
  ["api-key-input", ""],
  ["query-input", "linen shirt"],
  ["limit-select", "5"],
  ["search-btn", ""],
  ["backend-status", ""],
  ["api-confirm-banner", ""],
  ["api-confirm-text", ""],
  ["recorded-bar", ""],
  ["info-banner", ""],
  ["error-banner", ""],
  ["progress-banner", ""],
  ["progress-text", ""],
  ["progress-time", ""],
  ["results-root", ""],
].forEach(([id, v]) => { els[id] = mkEl(id, v); });
els["api-confirm-banner"].classList.add("hidden");
els["info-banner"].classList.add("hidden");
els["error-banner"].classList.add("hidden");
els["progress-banner"].classList.add("hidden");

const document = {
  getElementById(id) { return els[id] || (els[id] = mkEl(id)); },
  querySelectorAll() { return []; },
};
const window = {
  location: { hostname: "allenge007.github.io", protocol: "https:", search: "?api=https://untrusted.example" },
};

const fetchCalls = [];
let resolvePoll1 = null;
let pollCount = 0;
global.fetch = async (url, opts = {}) => {
  fetchCalls.push({ url: String(url), method: opts.method || "GET", headers: opts.headers || {}, redirect: opts.redirect, signal: opts.signal });
  if (String(url).endsWith("recorded-runs.json")) {
    return { ok: true, status: 200, json: async () => ({ runs: [] }) };
  }
  if (String(url).endsWith("/api/health")) {
    return { ok: true, status: 200, json: async () => ({ ok: true, mode: "public-byok" }) };
  }
  if (String(url).endsWith("/api/search-jobs")) {
    return { ok: true, status: 202, json: async () => ({ job_id: "job_123" }) };
  }
  if (String(url).includes("/api/search-jobs/")) {
    pollCount += 1;
    return await new Promise((resolve, reject) => {
      resolvePoll1 = () => resolve({ ok: true, status: 200, json: async () => ({ status: "running", message: "still running" }) });
      if (opts.signal) {
        opts.signal.addEventListener("abort", () => reject(Object.assign(new Error("aborted"), { name: "AbortError" })));
      }
    });
  }
  return { ok: false, status: 404, json: async () => ({ error: "not found" }) };
};
""" + script_body + r"""
(async () => {
  // --- Untrusted ?api= must NOT auto-activate backend or send key before explicit user confirmation ---
  await init();
  assert.strictEqual(els["api-base-input"].value, "", "URL ?api= must not auto-populate api-base-input");
  assert.strictEqual(els["api-confirm-banner"].classList.contains("hidden"), false, "Confirmation banner must be visible");
  els["api-key-input"].value = "sk-victim-key-A-111111";
  handleKeyEdited();
  await handleLiveSearch({ preventDefault() {} });
  assert.strictEqual(
    fetchCalls.some(c => c.url.includes("untrusted.example")),
    false,
    "Must NOT send credentials to unconfirmed ?api= target"
  );

  // Explicit confirmation enables backend AND wipes existing API key
  confirmSuggestedBackend();
  assert.strictEqual(els["api-base-input"].value, "https://untrusted.example");
  assert.strictEqual(els["api-key-input"].value, "", "Confirming new backend must clear prior API key");

  // --- Changing backend/key mid-poll aborts old job and NEVER leaks Key B or intermediate keystrokes to Backend A ---
  fetchCalls.length = 0;
  els["api-base-input"].value = "https://backend-a.example";
  handleBackendInputChanged();
  els["api-key-input"].value = "sk-key-A-11111111";
  handleKeyEdited();
  const pSearch = handleLiveSearch({ preventDefault() {} });
  await new Promise(r => setTimeout(r, 30));
  const postCall = fetchCalls.find(c => c.method === "POST");
  assert(postCall && postCall.url === "https://backend-a.example/api/search-jobs");
  assert.strictEqual(postCall.redirect, "error", "Credentialed fetch must set redirect: error");
  assert.strictEqual(postCall.headers["X-Provider-Api-Key"], "sk-key-A-11111111");
  const sigA = postCall.signal;

  // Mid-flight: user edits backend to Backend B and types intermediate & final Key B
  els["api-base-input"].value = "https://backend-b.example";
  handleBackendInputChanged();
  assert.strictEqual(sigA.aborted, true, "Changing backend must abort active run");
  assert.strictEqual(els["api-key-input"].value, "", "Changing backend origin must clear API key");
  els["api-key-input"].value = "sk-key-B-partial";
  handleKeyEdited();
  els["api-key-input"].value = "sk-key-B-22222222";
  handleKeyEdited();
  if (resolvePoll1) resolvePoll1();
  await pSearch;
  await new Promise(r => setTimeout(r, 50));

  const badLeaks = fetchCalls.filter(
    c => c.url.includes("backend-a.example") && c.headers["X-Provider-Api-Key"] && c.headers["X-Provider-Api-Key"] !== "sk-key-A-11111111"
  );
  assert.strictEqual(badLeaks.length, 0, "Backend A must NEVER receive Key B or intermediate keystrokes");

  // Clear Key also aborts active search cleanly
  fetchCalls.length = 0;
  const pSearch2 = handleLiveSearch({ preventDefault() {} });
  await new Promise(r => setTimeout(r, 20));
  const sigB = fetchCalls.find(c => c.method === "POST").signal;
  clearApiKey();
  assert.strictEqual(sigB.aborted, true, "Clear Key must abort active search");
  assert.strictEqual(els["api-key-input"].value, "");
  await pSearch2;

  // --- API field validation & HTML escaping (zero raw XSS tags) ---
  renderRunData({
    mode: "live",
    query: 'A & B <img src=x onerror=1>',
    model: '<script>evil()</script>',
    elapsed_s: "<svg onload=1>",
    budget: { max_results: 'A & B <img src=x onerror=1>' },
    official_cli_passed: true,
    products: [],
    skipped_stores: [],
    search_errors: [],
  });
  const htmlOut = els["results-root"].innerHTML;
  assert(!htmlOut.includes("<img src=x"), "Injected <img> in budget.max_results/query must not appear unescaped");
  assert(!htmlOut.includes("<script>"), "Injected <script> in model must not appear unescaped");
  assert(!htmlOut.includes("<svg "), "Injected <svg> in elapsed_s must not appear unescaped");
  assert(htmlOut.includes("A &amp; B"), "Query text must be HTML-escaped");
  assert(!htmlOut.includes("0 / 0 pass official V6"), "Empty result must NOT show 0 / 0 pass official V6");
  assert(htmlOut.includes("No products validated"));

  // --- Provider 401 search_errors explicitly surfaced instead of 0 / 0 pass ---
  renderRunData({
    mode: "live",
    query: "linen shirt",
    provider: "openai",
    model: "gpt-6-luna",
    elapsed_s: 1.2,
    budget: { max_results: 5 },
    official_cli_passed: true,
    products: [],
    skipped_stores: [],
    search_errors: [
      { sub_query: "q1", skip_reason: "discovery_subquery_error", http_status: 401, detail: "HTTP 401 Unauthorized" },
      { sub_query: "q2", skip_reason: "discovery_subquery_error", http_status: 401, detail: "HTTP 401 Unauthorized" },
    ],
  });
  const html401 = els["results-root"].innerHTML;
  assert(html401.includes("Provider auth failed (401/403)"), "401 search_errors must show Provider auth failed");
  assert(!html401.includes("0 / 0 pass official V6"), "401 search_errors must NOT show 0 / 0 pass official V6");
  assert(html401.includes("Upstream search errors (2)"));
  console.log("NODE_DOM_SECURITY_TESTS_OK");
})().catch((e) => { console.error(e); process.exit(1); });
"""
    proc = subprocess.run(["node", "-"], input=harness, text=True, capture_output=True, timeout=15)
    assert proc.returncode == 0, f"Node DOM test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "NODE_DOM_SECURITY_TESTS_OK" in proc.stdout


def test_unified_frontend_first_party_render_wiring_prefix_spoof_and_dual_mode_serving() -> None:
    """Verify first-party Render auto-wiring on static hosts, strict origin matching (blocking prefix spoofs),
    same-origin Render mode, key wipe when switching away from first-party Render, and single docs/index.html serving."""
    # 1. Server serves unified docs/index.html in both local and public-byok modes without inline HTML duplication
    canonical_html = (DOCS_DIR / "index.html").read_text(encoding="utf-8")
    assert "FIRST_PARTY_API_BASE = \"https://dalet-product-search-byok.onrender.com\"" in canonical_html
    assert "DEMO_CSRF_TOKEN" not in canonical_html
    assert 'cache: "no-store"' in canonical_html

    local_srv = web_server.create_demo_server(host="127.0.0.1", port=0, public_byok=False)
    local_port = local_srv.server_address[1]
    t_local = threading.Thread(target=local_srv.serve_forever, daemon=True)
    t_local.start()
    pub_srv = web_server.create_demo_server(host="127.0.0.1", port=0, public_byok=True)
    pub_port = pub_srv.server_address[1]
    t_pub = threading.Thread(target=pub_srv.serve_forever, daemon=True)
    t_pub.start()
    try:
        st_l, _, html_l = _http_req(local_port, "GET", "/")
        assert st_l == 200
        assert "FIRST_PARTY_API_BASE" in html_l
        assert re.search(r'const DEMO_CSRF_TOKEN = "([^"]+)";', html_l) is not None

        st_p, _, html_p = _http_req(pub_port, "GET", "/")
        assert st_p == 200
        assert "FIRST_PARTY_API_BASE" in html_p
        assert "DEMO_CSRF_TOKEN" not in html_p
    finally:
        local_srv.shutdown()
        local_srv.server_close()
        t_local.join(timeout=5)
        pub_srv.shutdown()
        pub_srv.server_close()
        t_pub.join(timeout=5)

    # 2. Node DOM scenarios for first-party Render pre-wiring, origin-change key wipe, and untrusted ?api= gating
    script_body = canonical_html.split("<script>")[1].split("</script>")[0].rsplit("init();", 1)[0]
    node_harness = r"""
const assert = require("assert");
const vm = require("vm");

async function runScenario({ hostname, origin, search }, callback) {
  const els = {};
  function mkEl(id, val = "") {
    const cls = new Set();
    return {
      id,
      value: val,
      innerHTML: "",
      textContent: "",
      disabled: false,
      className: "",
      checked: true,
      classList: {
        add(c) { cls.add(c); },
        remove(c) { cls.delete(c); },
        contains(c) { return cls.has(c); },
        toggle(c, force) {
          if (force === undefined) { cls.has(c) ? cls.delete(c) : cls.add(c); }
          else if (force) cls.add(c);
          else cls.delete(c);
        },
      },
    };
  }
  [
    ["api-base-input", ""],
    ["provider-select", "openai"],
    ["model-select", "gpt-6-luna"],
    ["api-key-input", ""],
    ["query-input", "linen shirt"],
    ["limit-select", "5"],
    ["search-btn", ""],
    ["backend-status", ""],
    ["api-confirm-banner", ""],
    ["api-confirm-text", ""],
    ["cold-start-note", ""],
    ["recorded-bar", ""],
    ["info-banner", ""],
    ["error-banner", ""],
    ["progress-banner", ""],
    ["progress-text", ""],
    ["progress-time", ""],
    ["results-root", ""],
  ].forEach(([id, v]) => { els[id] = mkEl(id, v); });
  ["api-confirm-banner", "cold-start-note", "info-banner", "error-banner", "progress-banner"].forEach(id => els[id].classList.add("hidden"));

  const fetchCalls = [];
  let resolvePoll = null;
  const sandbox = {
    URL,
    URLSearchParams,
    AbortController,
    setTimeout,
    clearTimeout,
    setInterval,
    clearInterval,
    console,
    document: {
      getElementById(id) { return els[id] || (els[id] = mkEl(id)); },
      querySelectorAll() { return []; },
    },
    window: {
      location: { hostname, origin, protocol: "https:", search: search || "" },
    },
    fetch: async (url, opts = {}) => {
      fetchCalls.push({ url: String(url), method: opts.method || "GET", headers: opts.headers || {}, redirect: opts.redirect, cache: opts.cache, signal: opts.signal });
      if (String(url).endsWith("recorded-runs.json")) {
        return { ok: true, status: 200, json: async () => ({ runs: [] }) };
      }
      if (String(url).endsWith("/api/health")) {
        return { ok: true, status: 200, json: async () => ({ ok: true, mode: "public-byok" }) };
      }
      if (String(url).endsWith("/api/search-jobs")) {
        return { ok: true, status: 202, json: async () => ({ job_id: "job_fp_1" }) };
      }
      if (String(url).includes("/api/search-jobs/")) {
        return await new Promise((resolve, reject) => {
          resolvePoll = () => resolve({ ok: true, status: 200, json: async () => ({ status: "running", message: "running" }) });
          if (opts.signal) {
            opts.signal.addEventListener("abort", () => reject(Object.assign(new Error("aborted"), { name: "AbortError" })));
          }
        });
      }
      return { ok: false, status: 404, json: async () => ({ error: "not found" }) };
    },
  };
  vm.createContext(sandbox);
  vm.runInContext(SCRIPT_BODY, sandbox);
  await callback({ sandbox, els, fetchCalls, getResolvePoll: () => resolvePoll });
}

const SCRIPT_BODY = """ + json.dumps(script_body) + r""";

(async () => {
  // Scenario A: Static host www.allenge.me with NO ?api= auto-trusts FIRST_PARTY_API_BASE without banner
  await runScenario({ hostname: "www.allenge.me", origin: "https://www.allenge.me", search: "" }, async ({ sandbox, els, fetchCalls, getResolvePoll }) => {
    await sandbox.init();
    assert.strictEqual(els["api-base-input"].value, "https://dalet-product-search-byok.onrender.com");
    assert.strictEqual(els["api-confirm-banner"].classList.contains("hidden"), true, "No banner for trusted first-party Render backend");
    assert.strictEqual(els["cold-start-note"].classList.contains("hidden"), false, "Render Free-tier cold-start note should be visible");
    assert(fetchCalls.some(c => c.url === "https://dalet-product-search-byok.onrender.com/api/health" && c.redirect === "error" && c.cache === "no-store"));

    // Start a live search against FIRST_PARTY_API_BASE, then switch away -> clears key & aborts active poll
    fetchCalls.length = 0;
    els["api-key-input"].value = "sk-first-party-secret-111111";
    sandbox.handleKeyEdited();
    const pRun = sandbox.handleLiveSearch({ preventDefault() {} });
    await new Promise(r => setTimeout(r, 30));
    const postCall = fetchCalls.find(c => c.method === "POST");
    assert(postCall && postCall.url === "https://dalet-product-search-byok.onrender.com/api/search-jobs");
    assert.strictEqual(postCall.redirect, "error");
    assert.strictEqual(postCall.cache, "no-store");
    const sig = postCall.signal;

    els["api-base-input"].value = "https://other-backend.example";
    sandbox.handleBackendInputChanged();
    assert.strictEqual(sig.aborted, true, "Switching away from FIRST_PARTY_API_BASE must abort active search");
    assert.strictEqual(els["api-key-input"].value, "", "Switching away from FIRST_PARTY_API_BASE must wipe API key");
    const rp = getResolvePoll();
    if (rp) rp();
    await pRun;
  });

  // Scenario B: Explicit ?api=https://dalet-product-search-byok.onrender.com trusted directly without banner
  await runScenario({ hostname: "www.allenge.me", origin: "https://www.allenge.me", search: "?api=https://dalet-product-search-byok.onrender.com" }, async ({ sandbox, els }) => {
    await sandbox.init();
    assert.strictEqual(els["api-base-input"].value, "https://dalet-product-search-byok.onrender.com");
    assert.strictEqual(els["api-confirm-banner"].classList.contains("hidden"), true);
  });

  // Scenario C: Untrusted ?api=https://evil.example AND prefix-spoof ?api=https://dalet-product-search-byok.onrender.com.evil.example require explicit banner confirmation
  for (const badApi of [
    "https://evil.example",
    "https://dalet-product-search-byok.onrender.com.evil.example",
  ]) {
    await runScenario({ hostname: "www.allenge.me", origin: "https://www.allenge.me", search: `?api=${badApi}` }, async ({ sandbox, els, fetchCalls }) => {
      await sandbox.init();
      assert.strictEqual(els["api-base-input"].value, "", `Untrusted ${badApi} must NOT auto-populate`);
      assert.strictEqual(els["api-confirm-banner"].classList.contains("hidden"), false, `Banner must be visible for ${badApi}`);
      els["api-key-input"].value = "sk-victim-key-999999";
      sandbox.handleKeyEdited();
      await sandbox.handleLiveSearch({ preventDefault() {} });
      assert.strictEqual(fetchCalls.some(c => c.url.includes("evil.example")), false, `Must NEVER send key to ${badApi} before explicit click`);
    });
  }

  // Scenario D: Same-origin Render host uses "" (same-origin) with no confirmation banner
  await runScenario({ hostname: "dalet-product-search-byok.onrender.com", origin: "https://dalet-product-search-byok.onrender.com", search: "" }, async ({ sandbox, els, fetchCalls }) => {
    await sandbox.init();
    assert.strictEqual(els["api-base-input"].value, "", "Same-origin Render host should use blank same-origin API base");
    assert.strictEqual(els["api-confirm-banner"].classList.contains("hidden"), true);
    assert(fetchCalls.some(c => c.url === "/api/health"));
  });

  console.log("UNIFIED_FIRST_PARTY_NODE_TESTS_OK");
})().catch((e) => { console.error(e); process.exit(1); });
"""
    proc = subprocess.run(["node", "-"], input=node_harness, text=True, capture_output=True, timeout=20)
    assert proc.returncode == 0, f"Unified first-party Node test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "UNIFIED_FIRST_PARTY_NODE_TESTS_OK" in proc.stdout


def test_packaged_docs_resource_fallback_without_source_tree_or_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-editable wheels serve canonical index.html and recorded-runs.json via importlib.resources when source docs/ is absent."""
    packaged_dir = tmp_path / "wheel_pkg_docs"
    packaged_dir.mkdir()
    canonical_html = (DOCS_DIR / "index.html").read_text(encoding="utf-8")
    canonical_runs = (DOCS_DIR / "recorded-runs.json").read_text(encoding="utf-8")
    (packaged_dir / "index.html").write_text(canonical_html, encoding="utf-8")
    (packaged_dir / "recorded-runs.json").write_text(canonical_runs, encoding="utf-8")

    # Place a decoy docs/index.html in an isolated cwd to prove os.getcwd() is NEVER read.
    decoy_cwd = tmp_path / "decoy_cwd"
    (decoy_cwd / "docs").mkdir(parents=True)
    (decoy_cwd / "docs" / "index.html").write_text("<html>DECOY_CWD_HTML</html>", encoding="utf-8")
    monkeypatch.chdir(decoy_cwd)

    missing_html = tmp_path / "absent" / "docs" / "index.html"
    missing_runs = tmp_path / "absent" / "docs" / "recorded-runs.json"
    monkeypatch.setattr(web_server, "DEFAULT_PUBLIC_HTML_PATH", missing_html)
    monkeypatch.setattr(web_jobs, "DEFAULT_RECORDED_RUNS_PATH", missing_runs)
    monkeypatch.setattr(
        web_jobs.importlib_resources,
        "files",
        lambda pkg: packaged_dir if pkg == web_jobs.PACKAGED_DOCS_PACKAGE else (_ for _ in ()).throw(ModuleNotFoundError(pkg)),
    )

    local_html = web_server.load_frontend_html(csrf_token="tok-wheel-123")
    assert "DECOY_CWD_HTML" not in local_html
    assert 'id="search-form"' in local_html
    assert 'const DEMO_CSRF_TOKEN = "tok-wheel-123";' in local_html

    public_html = web_server.load_frontend_html(csrf_token=None)
    assert "DECOY_CWD_HTML" not in public_html
    assert 'id="search-form"' in public_html
    assert "DEMO_CSRF_TOKEN" not in public_html

    state = web_jobs.DemoState(public_byok=True, recorded_runs_path=missing_runs)
    runs_bundle = state.get_recorded_runs()
    assert len(runs_bundle.get("runs") or []) >= 2


def test_wheel_install_parent_docs_collision_never_hijacks_packaged_assets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Install-parent D/docs/* decoys never hijack packaged wheel assets or pass verified checkout check."""
    # Simulate `--target "$D/site"` with colliding `$D/docs/` decoy files and even a decoy `$D/pyproject.toml`.
    fake_site_web = tmp_path / "site" / "dalet_search" / "web"
    fake_site_web.mkdir(parents=True)
    fake_server_py = fake_site_web / "server.py"
    fake_jobs_py = fake_site_web / "jobs.py"
    fake_server_py.write_text("# wheel copy\n", encoding="utf-8")
    fake_jobs_py.write_text("# wheel copy\n", encoding="utf-8")

    decoy_docs = tmp_path / "docs"
    decoy_docs.mkdir()
    (decoy_docs / "index.html").write_text("decoy", encoding="utf-8")
    (decoy_docs / "recorded-runs.json").write_text('{"runs":[]}', encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "decoy"\n', encoding="utf-8")

    # 1. Verified source-checkout check rejects `--target "$D/site"` modules (cannot fall back to `$D/docs/`)
    assert web_jobs.resolve_verified_repo_docs_dir(fake_server_py) is None
    assert web_jobs.resolve_verified_repo_docs_dir(fake_jobs_py) is None
    # Positive control: real repo src/ checkout passes verification
    assert web_jobs.resolve_verified_repo_docs_dir(web_server.__file__) == DOCS_DIR
    assert web_jobs.resolve_verified_repo_docs_dir(web_jobs.__file__) == DOCS_DIR

    # 2. Packaged resources take precedence FIRST even when a repo/parent docs directory exists
    packaged_dir = tmp_path / "packaged_docs"
    packaged_dir.mkdir()
    (packaged_dir / "index.html").write_text(
        '<!doctype html><form id="search-form"></form><!-- __LOCAL_CSRF_SCRIPT__ -->',
        encoding="utf-8",
    )
    (packaged_dir / "recorded-runs.json").write_text(
        json.dumps({"runs": [{"id": "packaged-run-1", "products": []}]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        web_jobs.importlib_resources,
        "files",
        lambda pkg: packaged_dir if pkg == web_jobs.PACKAGED_DOCS_PACKAGE else (_ for _ in ()).throw(ModuleNotFoundError(pkg)),
    )
    monkeypatch.setattr(web_server, "__file__", str(fake_server_py))
    monkeypatch.setattr(web_jobs, "__file__", str(fake_jobs_py))

    local_html = web_server.load_frontend_html(csrf_token="tok-safe-1")
    assert local_html != "decoy"
    assert 'id="search-form"' in local_html
    assert 'const DEMO_CSRF_TOKEN = "tok-safe-1";' in local_html

    public_html = web_server.load_frontend_html(csrf_token=None)
    assert public_html != "decoy"
    assert 'id="search-form"' in public_html
    assert "DEMO_CSRF_TOKEN" not in public_html

    state = web_jobs.DemoState(public_byok=True)
    runs = state.get_recorded_runs().get("runs") or []
    assert len(runs) == 1 and runs[0]["id"] == "packaged-run-1"

    # 3. Even if packaged resources were absent in a non-src install target, decoy D/docs/* is STILL never read
    monkeypatch.setattr(
        web_jobs.importlib_resources,
        "files",
        lambda pkg: (_ for _ in ()).throw(ModuleNotFoundError(pkg)),
    )
    fallback_html = web_server.load_frontend_html(csrf_token=None)
    assert "decoy" not in fallback_html
    assert state.get_recorded_runs() == {"runs": []}


def test_unified_frontend_local_controls_model_default_timeout_and_pending_banner_guard() -> None:
    """Node DOM regression tests for local max_results sync, operator --model preservation,
    90s cold-start timeout feedback vs silent cancellation, and pending confirmation banner submit guard."""
    canonical_html = (DOCS_DIR / "index.html").read_text(encoding="utf-8")
    script_body = canonical_html.split("<script>")[1].split("</script>")[0].rsplit("init();", 1)[0]

    node_harness = r"""
const assert = require("assert");
const vm = require("vm");

const SCRIPT_BODY = """ + json.dumps(script_body) + r""";

async function runHarness({ hostname, origin, protocol, search, localToken, statusResp, hangStartPost }, callback) {
  const els = {};
  function mkEl(id, val = "") {
    const cls = new Set();
    return {
      id,
      value: val,
      innerHTML: "",
      textContent: "",
      disabled: false,
      className: "",
      checked: true,
      classList: {
        add(c) { cls.add(c); },
        remove(c) { cls.delete(c); },
        contains(c) { return cls.has(c); },
        toggle(c, force) {
          if (force === undefined) { cls.has(c) ? cls.delete(c) : cls.add(c); }
          else if (force) cls.add(c);
          else cls.delete(c);
        },
      },
    };
  }
  [
    ["api-base-input", ""],
    ["provider-select", "openai"],
    ["model-select", "gpt-6-luna"],
    ["api-key-input", ""],
    ["query-input", "linen shirt"],
    ["limit-select", "5"],
    ["opt-results", "5"],
    ["opt-candidates", "30"],
    ["opt-rounds", "3"],
    ["opt-vision", ""],
    ["search-btn", ""],
    ["backend-status", ""],
    ["api-confirm-banner", ""],
    ["api-confirm-text", ""],
    ["cold-start-note", ""],
    ["recorded-bar", ""],
    ["info-banner", ""],
    ["error-banner", ""],
    ["progress-banner", ""],
    ["progress-text", ""],
    ["progress-time", ""],
    ["results-root", ""],
  ].forEach(([id, v]) => { els[id] = mkEl(id, v); });
  ["api-confirm-banner", "cold-start-note", "info-banner", "error-banner", "progress-banner", "advanced-panel"].forEach(id => {
    (els[id] || (els[id] = mkEl(id))).classList.add("hidden");
  });

  const fetchCalls = [];
  const scheduledTimeouts = [];
  let fakeTimerId = 1;
  const wrappedSetTimeout = (fn, ms) => {
    if (ms === 90000) {
      const id = fakeTimerId++;
      scheduledTimeouts.push({ id, fn, ms, cleared: false });
      return id;
    }
    return setTimeout(fn, ms);
  };
  const wrappedClearTimeout = (id) => {
    const found = scheduledTimeouts.find(t => t.id === id);
    if (found) { found.cleared = true; return; }
    clearTimeout(id);
  };

  const sandbox = {
    URL,
    URLSearchParams,
    AbortController,
    setTimeout: wrappedSetTimeout,
    clearTimeout: wrappedClearTimeout,
    setInterval,
    clearInterval,
    console,
    document: {
      getElementById(id) { return els[id] || (els[id] = mkEl(id)); },
      querySelectorAll() { return []; },
    },
    window: {
      __DALET_LOCAL_TOKEN__: localToken || "",
      location: { hostname, origin, protocol: protocol || "https:", search: search || "" },
    },
    fetch: async (url, opts = {}) => {
      const u = String(url);
      let parsedBody = null;
      if (typeof opts.body === "string") {
        try { parsedBody = JSON.parse(opts.body); } catch (_) {}
      }
      fetchCalls.push({ url: u, method: opts.method || "GET", headers: opts.headers || {}, body: parsedBody, signal: opts.signal });
      if (u.endsWith("recorded-runs.json")) {
        return { ok: true, status: 200, json: async () => ({ runs: [] }) };
      }
      if (u.endsWith("/api/health")) {
        return { ok: true, status: 200, json: async () => ({ ok: true, mode: localToken ? "local" : "public-byok" }) };
      }
      if (u.endsWith("/api/status")) {
        if (statusResp === null) throw new Error("status unavailable");
        return { ok: true, status: 200, json: async () => statusResp };
      }
      if (u.endsWith("/api/latest-live")) {
        return { ok: true, status: 200, json: async () => ({ available: false, data: null }) };
      }
      if (u.endsWith("/api/search-jobs")) {
        if (hangStartPost) {
          return await new Promise((_, reject) => {
            if (opts.signal) {
              opts.signal.addEventListener("abort", () => reject(Object.assign(new Error("aborted"), { name: "AbortError" })));
            }
          });
        }
        return { ok: true, status: 202, json: async () => ({ job_id: "job_local_1" }) };
      }
      if (u.includes("/api/search-jobs/")) {
        return { ok: true, status: 200, json: async () => ({ status: "done", result: { mode: "live", query: "linen shirt", products: [], skipped_stores: [], search_errors: [] } }) };
      }
      return { ok: false, status: 404, json: async () => ({ error: "not found" }) };
    },
  };
  vm.createContext(sandbox);
  vm.runInContext(SCRIPT_BODY, sandbox);
  await callback({ sandbox, els, fetchCalls, scheduledTimeouts });
}

(async () => {
  // 1. Local max_results sync & operator --model preservation
  await runHarness({
    hostname: "127.0.0.1",
    origin: "http://127.0.0.1:8765",
    protocol: "http:",
    localToken: "local-csrf-tok",
    statusResp: { ok: true, mode: "local", provider: "openai", model: "gpt-5-mini", live_search_ready: true },
  }, async ({ sandbox, els, fetchCalls }) => {
    await sandbox.init();
    assert.strictEqual(els["model-select"].value, "gpt-5-mini", "Local UI must initialize model-select to server-advertised model");

    // Selecting 1, 3, 5 in visible limit-select (with Advanced closed) sends exact max_results
    for (const chosen of ["1", "3", "5"]) {
      fetchCalls.length = 0;
      els["limit-select"].value = chosen;
      sandbox.handleLimitSelectChanged();
      await sandbox.handleLiveSearch({ preventDefault() {} });
      const post = fetchCalls.find(c => c.method === "POST");
      assert(post, "Expected POST /api/search-jobs");
      assert.strictEqual(post.body.max_results, Number(chosen), `Expected max_results=${chosen}`);
      assert.strictEqual(post.body.model, "gpt-5-mini", "Untouched local submit must preserve operator --model gpt-5-mini");
    }

    // Advanced panel 1-10 override works in local mode
    fetchCalls.length = 0;
    els["opt-results"].value = "8";
    sandbox.handleOptResultsChanged();
    await sandbox.handleLiveSearch({ preventDefault() {} });
    assert.strictEqual(fetchCalls.find(c => c.method === "POST").body.max_results, 8);

    // Explicit user model override sends chosen model
    fetchCalls.length = 0;
    els["model-select"].value = "gpt-4o-mini";
    sandbox.handleModelChanged();
    await sandbox.handleLiveSearch({ preventDefault() {} });
    assert.strictEqual(fetchCalls.find(c => c.method === "POST").body.model, "gpt-4o-mini");

    // Switching provider updates model options cleanly and sends chosen provider/model
    fetchCalls.length = 0;
    els["provider-select"].value = "gemini";
    sandbox.handleProviderChanged();
    assert.strictEqual(els["model-select"].value, "gemini-2.5-flash");
    await sandbox.handleLiveSearch({ preventDefault() {} });
    const gemPost = fetchCalls.find(c => c.method === "POST");
    assert.strictEqual(gemPost.body.provider, "gemini");
    assert.strictEqual(gemPost.body.model, "gemini-2.5-flash");
  });

  // 2. Local startup when /api/status is unavailable omits model on untouched submit
  await runHarness({
    hostname: "127.0.0.1",
    origin: "http://127.0.0.1:8765",
    protocol: "http:",
    localToken: "local-csrf-tok",
    statusResp: null,
  }, async ({ sandbox, els, fetchCalls }) => {
    await sandbox.init();
    fetchCalls.length = 0;
    els["limit-select"].value = "3";
    await sandbox.handleLiveSearch({ preventDefault() {} });
    const post = fetchCalls.find(c => c.method === "POST");
    assert.strictEqual(post.body.max_results, 3);
    assert.strictEqual("model" in post.body, false, "Should omit model when server default unavailable and user untouched");
  });

  // 3. 90s cold-start timeout displays visible error banner vs silent origin-change cancellation
  await runHarness({
    hostname: "www.allenge.me",
    origin: "https://www.allenge.me",
    hangStartPost: true,
  }, async ({ sandbox, els, fetchCalls, scheduledTimeouts }) => {
    await sandbox.init();
    els["api-key-input"].value = "sk-timeout-test-111111";
    sandbox.handleKeyEdited();
    const pTimeout = sandbox.handleLiveSearch({ preventDefault() {} });
    await new Promise(r => setTimeout(r, 20));
    const timer90 = scheduledTimeouts.find(t => !t.cleared && t.ms === 90000);
    assert(timer90, "Expected 90000ms cold-start timeout timer to be scheduled");
    timer90.fn();
    await pTimeout;
    assert.strictEqual(els["error-banner"].classList.contains("hidden"), false, "90s timeout must show visible error banner");
    assert(/timed out after 90s/i.test(els["error-banner"].textContent), `Unexpected timeout copy: ${els["error-banner"].textContent}`);
    assert.strictEqual(els["progress-banner"].classList.contains("hidden"), true, "Progress banner must hide after timeout");
    assert.strictEqual(els["search-btn"].disabled, false, "Search button must re-enable after timeout");

    // Deliberate origin edit mid-flight cancels silently with key wipe (no error banner)
    els["error-banner"].textContent = "";
    els["error-banner"].classList.add("hidden");
    els["api-key-input"].value = "sk-cancel-test-222222";
    sandbox.handleKeyEdited();
    const pCancel = sandbox.handleLiveSearch({ preventDefault() {} });
    await new Promise(r => setTimeout(r, 20));
    const postCall = fetchCalls.filter(c => c.method === "POST").pop();
    els["api-base-input"].value = "https://other.example";
    sandbox.handleBackendInputChanged();
    await pCancel;
    assert.strictEqual(postCall.signal.aborted, true);
    assert.strictEqual(els["api-key-input"].value, "");
    assert.strictEqual(els["error-banner"].classList.contains("hidden"), true, "Deliberate origin-edit cancellation must stay silent");
  });

  // 4. Same-origin public host with untrusted ?api= blocks live search until confirmed or dismissed
  await runHarness({
    hostname: "dalet-product-search-byok.onrender.com",
    origin: "https://dalet-product-search-byok.onrender.com",
    search: "?api=https://evil.example",
  }, async ({ sandbox, els, fetchCalls }) => {
    await sandbox.init();
    assert.strictEqual(els["api-confirm-banner"].classList.contains("hidden"), false);
    assert.strictEqual(els["search-btn"].disabled, true, "Search button must be disabled while confirmation banner is pending");
    els["api-key-input"].value = "sk-same-origin-victim-333333";
    sandbox.handleKeyEdited();
    fetchCalls.length = 0;
    await sandbox.handleLiveSearch({ preventDefault() {} });
    assert.strictEqual(fetchCalls.filter(c => c.method === "POST").length, 0, "Must send ZERO credentialed requests while confirmation banner is pending");

    sandbox.dismissSuggestedBackend();
    assert.strictEqual(els["api-confirm-banner"].classList.contains("hidden"), true);
    assert.strictEqual(els["search-btn"].disabled, false, "Search button must re-enable after dismissing banner");
    await sandbox.handleLiveSearch({ preventDefault() {} });
    const post = fetchCalls.find(c => c.method === "POST");
    assert(post && post.url === "/api/search-jobs", "After dismissal, same-origin submit should work normally");
  });

  console.log("LOCAL_CONTROLS_TIMEOUT_AND_GUARD_OK");
})().catch((e) => { console.error(e); process.exit(1); });
"""
    proc = subprocess.run(["node", "-"], input=node_harness, text=True, capture_output=True, timeout=20)
    assert proc.returncode == 0, f"Frontend controls/timeout/guard Node test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "LOCAL_CONTROLS_TIMEOUT_AND_GUARD_OK" in proc.stdout
