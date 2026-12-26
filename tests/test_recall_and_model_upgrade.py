"""Unit tests for recall optimizations and OpenAI model upgrade (gpt-6-luna)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from dalet_search.acquisition import LiveHttpFetcher
from dalet_search.cli import build_parser
from dalet_search.discovery import (
    DEFAULT_OPENAI_SEARCH_MODEL,
    DiscoveryProvider,
    OpenAIWebSearchProvider,
    expand_us_shopping_queries,
    get_discovery_provider,
)
from dalet_search.models import BudgetConfig, RankedCandidate, SearchHit
from dalet_search.pipeline import prioritize_candidates_by_domain_quota, run_live_search

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def test_default_openai_model_is_gpt_6_luna_and_overrides_work() -> None:
    assert DEFAULT_OPENAI_SEARCH_MODEL == "gpt-6-luna"
    prov_default = get_discovery_provider("openai", env={"OPENAI_API_KEY": "dummy"})
    assert isinstance(prov_default, OpenAIWebSearchProvider)
    assert prov_default.model == "gpt-6-luna"

    prov_env = get_discovery_provider(
        "openai", env={"OPENAI_API_KEY": "dummy", "OPENAI_MODEL": "gpt-5.4-mini"}
    )
    assert isinstance(prov_env, OpenAIWebSearchProvider)
    assert prov_env.model == "gpt-5.4-mini"

    prov_explicit = get_discovery_provider(
        "openai",
        model="gpt-5.4-nano",
        env={"OPENAI_API_KEY": "dummy", "OPENAI_MODEL": "gpt-5.4-mini"},
    )
    assert isinstance(prov_explicit, OpenAIWebSearchProvider)
    assert prov_explicit.model == "gpt-5.4-nano"

    assert BudgetConfig().max_candidates == 30
    args = build_parser().parse_args(["search", "--query", "linen shirt"])
    assert args.max_candidates == 30
    assert args.max_rounds == 3
    assert args.model is None


def test_stage1_retries_transient_5xx_and_timeout_but_not_4xx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("dalet_search.providers.base.time.sleep", lambda s: sleeps.append(s))

    ok_payload = {
        "output": [
            {"type": "web_search_call", "status": "completed"},
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "text": "Found it.",
                        "annotations": [
                            {
                                "type": "url_citation",
                                "url": "https://shop.example/products/tee",
                                "title": "Organic Tee",
                            }
                        ],
                    }
                ],
            },
        ]
    }

    # 1. Transient 500 -> 503 -> 200 succeeds on 3rd attempt with exponential backoff
    attempts = {"n": 0}

    def transient_handler(req: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(500, json={"error": {"message": "server error"}})
        if attempts["n"] == 2:
            return httpx.Response(503, json={"error": {"message": "overloaded"}})
        return httpx.Response(200, json=ok_payload)

    with httpx.Client(transport=httpx.MockTransport(transient_handler)) as c:
        prov = OpenAIWebSearchProvider("dummy", client=c)
        hits = prov.search("organic cotton tee")
    assert attempts["n"] == 3
    assert sleeps == [0.8, 2.0]
    assert len(hits) == 1 and hits[0].url == "https://shop.example/products/tee"

    # 2. Transient ReadTimeout -> 200 retries once and succeeds
    sleeps.clear()
    t_attempts = {"n": 0}

    def timeout_then_ok(req: httpx.Request) -> httpx.Response:
        t_attempts["n"] += 1
        if t_attempts["n"] == 1:
            raise httpx.ReadTimeout("temporary socket timeout")
        return httpx.Response(200, json=ok_payload)

    with httpx.Client(transport=httpx.MockTransport(timeout_then_ok)) as c:
        prov = OpenAIWebSearchProvider("dummy", client=c)
        hits = prov.search("organic cotton tee")
    assert t_attempts["n"] == 2
    assert sleeps == [0.8]
    assert len(hits) == 1

    # 3. Non-transient 400 fails immediately with zero retries
    sleeps.clear()
    bad_attempts = {"n": 0}

    def bad_request_handler(req: httpx.Request) -> httpx.Response:
        bad_attempts["n"] += 1
        return httpx.Response(400, json={"error": {"message": "invalid parameter"}})

    with httpx.Client(transport=httpx.MockTransport(bad_request_handler)) as c:
        prov = OpenAIWebSearchProvider("dummy", client=c)
        with pytest.raises(httpx.HTTPStatusError) as exc:
            prov.search("organic cotton tee")
    assert exc.value.response.status_code == 400
    assert bad_attempts["n"] == 1
    assert sleeps == []


def test_domain_priority_quota_limits_first_pass_per_domain() -> None:
    cands = [
        RankedCandidate(f"https://hog.example/products/p{i}", f"https://hog.example/products/p{i}", 1.0 - i * 0.05)
        for i in range(1, 6)
    ] + [
        RankedCandidate("https://fresh1.example/products/a", "https://fresh1.example/products/a", 0.50),
        RankedCandidate("https://fresh2.example/products/b", "https://fresh2.example/products/b", 0.45),
    ]
    ordered = prioritize_candidates_by_domain_quota(cands, max_per_domain_first_pass=2)
    urls = [c.canonical_url for c in ordered]
    assert urls[:4] == [
        "https://hog.example/products/p1",
        "https://hog.example/products/p2",
        "https://fresh1.example/products/a",
        "https://fresh2.example/products/b",
    ]
    assert urls[4:] == [
        "https://hog.example/products/p3",
        "https://hog.example/products/p4",
        "https://hog.example/products/p5",
    ]


class _StaticRoundProvider(DiscoveryProvider):
    name = "static_test"

    def __init__(self, urls_by_round: list[list[str]]) -> None:
        self._urls_by_round = urls_by_round
        self.seen_sub_queries: list[str] = []
        self._round_calls = 0

    def search(
        self, sub_query: str, *, max_results: int = 10, timeout_s: float = 15.0
    ) -> list[SearchHit]:
        self.seen_sub_queries.append(sub_query)
        idx = 0 if len(self.seen_sub_queries) <= 4 else 1
        urls = self._urls_by_round[min(idx, len(self._urls_by_round) - 1)]
        return [
            SearchHit(url=u, title=f"H{i}", snippet="", rank=i, sub_query=sub_query, provider=self.name)
            for i, u in enumerate(urls, start=1)
        ]


def test_site_level_short_circuit_preserves_budget_and_round2_excludes_failed_domains() -> None:
    good_raw = _load_fixture("01_shopify_multi_variant.json")
    incomplete_raw = _load_fixture("02_shopify_incomplete_mismatch.json")

    # Round 0: 4 URLs on unsupported.example + 3 URLs on incomplete.example + 1 valid Shopify store
    # Round 1: another valid Shopify store on a fresh domain
    round0_urls = [
        "https://unsupported.example/products/a",
        "https://unsupported.example/products/b",
        "https://unsupported.example/products/c",
        "https://incomplete.example/products/i1",
        "https://incomplete.example/products/i2",
        "https://incomplete.example/products/i3",
        good_raw["url"],
    ]
    round1_urls = [
        good_raw["url"].replace("northridgegoods.example", "freshgood.example"),
    ]
    provider = _StaticRoundProvider([round0_urls, round1_urls])
    fetched_paths: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        u = str(req.url)
        host = (req.url.host or "").removeprefix("www.")
        if req.url.path == "/robots.txt":
            return httpx.Response(404)
        fetched_paths.append(u)
        if host == "unsupported.example":
            return httpx.Response(200, text="<html><body><h1>Plain page</h1></body></html>")
        if host == "incomplete.example":
            if u.endswith(".js"):
                return httpx.Response(200, json=incomplete_raw["shopify_js"])
            if u.endswith(".json"):
                return httpx.Response(200, json=incomplete_raw["shopify_json"])
            return httpx.Response(200, text=incomplete_raw["html"])
        if host in {"northridgegoods.example", "freshgood.example"}:
            if u.endswith(".js"):
                return httpx.Response(200, json=good_raw["shopify_js"])
            if u.endswith(".json"):
                return httpx.Response(200, json=good_raw["shopify_json"])
            html = good_raw["html"].replace("northridgegoods.example", host)
            return httpx.Response(200, text=html)
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as c:
        out = run_live_search(
            query="merino crewneck",
            provider_name="openai",
            provider=provider,
            fetcher=LiveHttpFetcher(client=c),
            budget=BudgetConfig(max_results=2, max_candidates=5, max_discovery_rounds=2),
        )

    # Budget is only 5, yet 8 total URLs were discovered:
    # - unsupported.example/a evaluated (1) -> unsupported_storefront -> b & c short-circuited (0 budget!)
    # - incomplete.example/i1 & i2 evaluated (2, 3) -> 2x unverified_variant_completeness -> i3 short-circuited (0 budget!)
    # - northridge.example evaluated (4) -> accepted #1!
    # - Round 2 discovers freshgood.example -> evaluated (5) -> accepted #2!
    assert len(out.records) == 2
    assert not any("unsupported.example/products/b" in u for u in fetched_paths)
    assert not any("unsupported.example/products/c" in u for u in fetched_paths)
    assert not any("incomplete.example/products/i3" in u for u in fetched_paths)

    ledger = out.ledger.to_dict()
    assert ledger["summary"]["candidates_evaluated"] == 5
    assert ledger["summary"]["skip_reasons"].get("domain_short_circuited") == 3
    assert ledger["summary"]["candidates_skipped_budget"] == 0

    # Round 2 sub-queries must explicitly exclude domains already tried/failed in Round 1
    assert len(out.ledger.rounds) == 2
    r2_queries = out.ledger.rounds[1].sub_queries
    assert all("unsupported.example" in q for q in r2_queries)
    assert all("incomplete.example" in q for q in r2_queries)
    assert all("northridgegoods.example" in q for q in r2_queries)


def test_expand_us_shopping_queries_adds_exclusions_only_after_round_0() -> None:
    r0 = expand_us_shopping_queries("linen shirt", round_index=0, exclude_domains=["gap.com"])
    assert all("gap.com" not in q for q in r0)

    r1 = expand_us_shopping_queries(
        "linen shirt", round_index=1, exclude_domains=["www.gap.com", "patagonia.com"]
    )
    assert all("gap.com" in q and "patagonia.com" in q for q in r1)


def test_post_upgrade_b1_malformed_credential_rejected_and_redacted() -> None:
    from dalet_search.models import sanitize_error_detail, validate_api_key

    bad_key = "canary-secret-token-12345\ninvalid-line"
    with pytest.raises(ValueError) as exc:
        validate_api_key(bad_key, provider_name="openai")
    assert "canary-secret-token-12345" not in str(exc.value)

    with pytest.raises(ValueError) as exc2:
        OpenAIWebSearchProvider(bad_key)
    assert "canary-secret-token-12345" not in str(exc2.value)

    proto_err = httpx.LocalProtocolError(f"Illegal header value b'Bearer {bad_key}'")
    safe = sanitize_error_detail(proto_err, secrets=(bad_key,))
    assert "canary-secret-token-12345" not in safe
    assert "invalid-line" not in safe

    # Even if a custom provider raises an exception containing its api_key, pipeline redacts it
    class _LeakyProvider(DiscoveryProvider):
        name = "leaky"
        api_key = "super-secret-canary-99999"

        def search(self, sub_query: str, *, max_results: int = 10, timeout_s: float = 15.0) -> list[SearchHit]:
            raise RuntimeError(f"Failed with Bearer {self.api_key}")

    out = run_live_search(
        query="boots",
        provider_name="openai",
        provider=_LeakyProvider(),
        budget=BudgetConfig(max_discovery_rounds=1),
    )
    ledger_json = json.dumps(out.ledger.to_dict())
    assert "super-secret-canary-99999" not in ledger_json


def test_post_upgrade_b2_redirect_origin_serialization_and_monotonic_robots_cache() -> None:
    import threading
    import time

    events: list[tuple[str, str]] = []
    events_lock = threading.Lock()
    active_on_dest = {"count": 0, "peak": 0}
    robots_calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        host = req.url.host
        path = req.url.path
        if host != "destination.example":
            if path == "/robots.txt":
                return httpx.Response(404)
            return httpx.Response(302, headers={"Location": f"https://destination.example{path}"})
        with events_lock:
            active_on_dest["count"] += 1
            active_on_dest["peak"] = max(active_on_dest["peak"], active_on_dest["count"])
            events.append(("start", path))
        try:
            time.sleep(0.03)
            if path == "/robots.txt":
                robots_calls["n"] += 1
                if robots_calls["n"] == 1:
                    return httpx.Response(200, text="User-agent: *\nDisallow: /products/\n")
                return httpx.Response(503)
            return httpx.Response(200, text="<html>should never fetch disallowed</html>")
        finally:
            with events_lock:
                events.append(("end", path))
                active_on_dest["count"] -= 1

    class _LocalParallelFetcher(LiveHttpFetcher):
        def _get_client(self) -> httpx.Client:
            return httpx.Client(transport=httpx.MockTransport(handler), trust_env=False)

    urls = ["https://a.example/products/item-a", "https://b.example/products/item-b"]
    provider = _StaticRoundProvider([urls])
    fetcher = _LocalParallelFetcher(timeout_s=5.0)
    out = run_live_search(
        query="boots",
        provider_name="openai",
        provider=provider,
        fetcher=fetcher,
        budget=BudgetConfig(max_results=5, max_candidates=5, max_discovery_rounds=1),
    )
    # Peak concurrency on destination.example must be 1 (strictly serialized per hop origin).
    assert active_on_dest["peak"] == 1
    assert robots_calls["n"] == 1
    assert [c.skip_reason for c in out.ledger.candidates] == ["robots_disallowed", "robots_disallowed"]
    assert fetcher._robots_cache.get("https://destination.example") is not None
    assert not any(p.startswith("/products/") for _, p in events)


def test_post_upgrade_b4_nonconsecutive_mixed_skips_reset_streak_and_report_accurate_reasons() -> None:
    good_raw = _load_fixture("01_shopify_multi_variant.json")
    incomplete_raw = _load_fixture("02_shopify_incomplete_mismatch.json")
    non_usd_raw = _load_fixture("03_shopify_non_usd.json")

    def serve(raw: dict[str, Any], req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith(".js"):
            return httpx.Response(200, json=raw["shopify_js"])
        if req.url.path.endswith(".json"):
            return httpx.Response(200, json=raw["shopify_json"]) if "shopify_json" in raw else httpx.Response(404)
        return httpx.Response(200, text=raw["html"])

    # Case 1: structural -> timeout (resets streak!) -> structural -> valid product (must be accepted!)
    urls = [f"https://same.example/products/{i}" for i in range(4)]

    def mixed_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/robots.txt":
            return httpx.Response(404)
        idx = int(req.url.path.split("/")[2].split(".")[0])
        if idx == 0:
            return serve(incomplete_raw, req)
        if idx == 1:
            raise httpx.ReadTimeout("transient timeout")
        if idx == 2:
            return serve(non_usd_raw, req)
        return serve(good_raw, req)

    with httpx.Client(transport=httpx.MockTransport(mixed_handler)) as c:
        out = run_live_search(
            query="crewneck",
            provider_name="openai",
            provider=_StaticRoundProvider([urls]),
            fetcher=LiveHttpFetcher(client=c),
            budget=BudgetConfig(max_results=5, max_candidates=10, max_discovery_rounds=1),
        )
    assert len(out.records) == 1
    assert [e.outcome for e in out.ledger.candidates] == ["skipped", "skipped", "skipped", "accepted"]

    # Case 2: consecutive mixed structural skips report both reasons honestly (never "2x non_usd_currency")
    urls2 = [f"https://same2.example/products/{i}" for i in range(3)]

    def consec_mixed_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/robots.txt":
            return httpx.Response(404)
        idx = int(req.url.path.split("/")[2].split(".")[0])
        if idx == 0:
            return serve(incomplete_raw, req)
        return serve(non_usd_raw, req)

    with httpx.Client(transport=httpx.MockTransport(consec_mixed_handler)) as c:
        out2 = run_live_search(
            query="crewneck",
            provider_name="openai",
            provider=_StaticRoundProvider([urls2]),
            fetcher=LiveHttpFetcher(client=c),
            budget=BudgetConfig(max_results=5, max_candidates=10, max_discovery_rounds=1),
        )
    sc = [e for e in out2.ledger.candidates if e.skip_reason == "domain_short_circuited"]
    assert len(sc) == 1
    assert "2x non_usd_currency" not in (sc[0].skip_detail or "")
    assert "unverified_variant_completeness, non_usd_currency" in (sc[0].skip_detail or "")


def test_post_upgrade_b5_permanent_protocol_errors_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("dalet_search.providers.base.time.sleep", lambda s: sleeps.append(s))

    for err_cls in (httpx.LocalProtocolError, httpx.UnsupportedProtocol):
        attempts = {"n": 0}
        sleeps.clear()

        def handler(req: httpx.Request, _cls: type[Exception] = err_cls) -> httpx.Response:
            attempts["n"] += 1
            raise _cls("permanent local error")

        with httpx.Client(transport=httpx.MockTransport(handler)) as c:
            prov = OpenAIWebSearchProvider("dummy", client=c)
            with pytest.raises(err_cls):
                prov.search("boots")
        assert attempts["n"] == 1
        assert sleeps == []


def test_r2_b2_default_port_origin_normalization_and_robots_redirect_serialization() -> None:
    import threading
    import time

    for mode in ("default-port", "rules-redirect"):
        lock = threading.Lock()
        active = 0
        peak = 0
        robots_calls = 0

        def handler(req: httpx.Request) -> httpx.Response:
            nonlocal active, peak, robots_calls
            h = req.url.host
            path = req.url.path
            if h != "destination.example":
                if path == "/robots.txt":
                    if mode == "rules-redirect":
                        return httpx.Response(
                            302, headers={"Location": "https://destination.example/robots.txt"}
                        )
                    return httpx.Response(404)
                port_suffix = ":443" if mode == "default-port" and h == "b.example" else ""
                return httpx.Response(
                    302, headers={"Location": f"https://destination.example{port_suffix}{path}"}
                )
            with lock:
                active += 1
                peak = max(peak, active)
                if path == "/robots.txt":
                    robots_calls += 1
                order = robots_calls
            try:
                time.sleep(0.03)
                if path == "/robots.txt":
                    if order == 1:
                        return httpx.Response(200, text="User-agent: *\nDisallow: /products/\n")
                    return httpx.Response(503)
                return httpx.Response(404)
            finally:
                with lock:
                    active -= 1

        class _LocalParallelFetcher(LiveHttpFetcher):
            def _get_client(self) -> httpx.Client:
                return httpx.Client(transport=httpx.MockTransport(handler), trust_env=False)

        urls = ["https://a.example/products/a", "https://b.example/products/b"]
        fetcher = _LocalParallelFetcher(timeout_s=5.0)
        out = run_live_search(
            query="boots",
            provider_name="openai",
            provider=_StaticRoundProvider([urls]),
            fetcher=fetcher,
            budget=BudgetConfig(max_results=5, max_candidates=5, max_discovery_rounds=1),
        )
        assert peak == 1, f"{mode}: peak={peak}"
        assert robots_calls == 1, f"{mode}: robots_calls={robots_calls}"
        assert [c.skip_reason for c in out.ledger.candidates] == [
            "robots_disallowed",
            "robots_disallowed",
        ]
        assert fetcher._robots_cache.get("https://destination.example") is not None


def test_r3_robots_redirect_query_variants_do_not_collide_in_either_order() -> None:
    from dalet_search.models import CandidateSkipError

    for order in ("ab", "ba"):
        def respond(request: httpx.Request) -> httpx.Response:
            url = request.url
            if url.host == "rules.example":
                directive = "Disallow: /products/" if url.params.get("shop") == "b" else "Allow: /"
                return httpx.Response(200, text=f"User-agent: *\n{directive}\n")
            if url.path == "/robots.txt":
                return httpx.Response(
                    302,
                    headers={"Location": f"https://rules.example/robots.txt?shop={url.host[0]}"},
                )
            return httpx.Response(200, text="<html>product</html>")

        with httpx.Client(transport=httpx.MockTransport(respond), trust_env=False) as client:
            fetcher = LiveHttpFetcher(client=client)
            outcomes: dict[str, str] = {}
            for shop in order:
                try:
                    fetcher.fetch_snapshot(f"https://{shop}.example/products/boots")
                    outcomes[shop] = "fetched"
                except CandidateSkipError as exc:
                    outcomes[shop] = exc.reason
            assert outcomes == {"a": "fetched", "b": "robots_disallowed"}, f"order={order}: {outcomes}"
            # Target origin canonical key must NOT be polluted by query-parameterized redirects
            assert "https://rules.example" not in fetcher._robots_cache
