# Architecture

`dalet-labs-product-search` is a four-stage live US product discovery, verification, and Alabaster `scene-product-v6` assembly pipeline with a single zero-build frontend (`docs/index.html`) and a Python stdlib HTTP server supporting both local interactive mode and hardened public Bring-Your-Own-Key (`--public-byok`) deployment.

## Four-Stage Pipeline

```text
Stage 1 — Live Web Discovery (providers/ + discovery/)
  • SearchProvider / DiscoveryProvider adapters: OpenAI, Gemini, Anthropic
  • Dual-track Round 0: immediate primary shopping query + parallel intent expansion
  • URL canonicalization, non-PDP filtering, RRF ranking, domain-first prioritization
          │
          ▼
Stage 2 — Concurrent Live Acquisition (acquisition/http.py + acquisition/parsers/)
  • Rolling multi-domain pool (serialized per origin) with monotonic per-site deadlines
  • Fail-closed anti-SSRF transport: DNS public-IP verification, IP pinning, TLS SNI,
    host-strict RFC 6265 cookies, robots.txt compliance, zero anti-bot bypass
  • Storefront parsers: Shopify (.js/.json + HTML), JSON-LD ProductGroup/Product, HTML DOM
          │
          ▼
Stage 3 — Grounded Contract Assembly & Validation (contract/)
  • Cross-source variant completeness proof (including sold-out variants)
  • Explicit US market eligibility & USD pricing checks (never inferred from "$")
  • EvidencePointer grounding check (snapshot_sha256) -> deterministic V6 assembly
  • Untouched official validator: vendor/alabaster-v6-complete-contract/
          │
          ▼
Stage 4 — Post-Gate Reranking & Delivery (rerank.py + web/ + docs/index.html)
  • Zero-mutation post-gate reranker: vision + semantic -> text -> deterministic heuristic
  • CLI (`dalet-search`) and stdlib HTTP server (`web/server.py` + `web/jobs.py`)
  • Single canonical frontend (`docs/index.html`) for local, public BYOK, and GitHub Pages
```

## Package Structure

| Path | Responsibility |
| --- | --- |
| `src/dalet_search/providers/` | `SearchProvider` protocol, `DiscoveryProvider` base class, wall-bounded HTTP JSON helpers, and live web-search adapters (`openai.py`, `gemini.py`, `anthropic.py`). |
| `src/dalet_search/discovery/` | Query normalization, URL canonicalization, non-PDP filtering (`query.py`), Reciprocal Rank Fusion (RRF), domain-first ordering, and provider factory (`fusion.py`). |
| `src/dalet_search/acquisition/http.py` | Security-hardened `LiveHttpFetcher`: `robots.txt`, fail-closed SSRF IP/port/redirect guards, IP-pinned TLS SNI connections, snapshot-scoped cookies, and thumbnail fetching. |
| `src/dalet_search/acquisition/parsers/` | Pure storefront parsers producing grounded IR candidates: Shopify (`shopify.py`), JSON-LD (`jsonld.py`), and HTML/DOM extractors (`html.py`). |
| `src/dalet_search/contract/` | Grounded intermediate representation (`ir.py`), anti-self-verification completeness gates (`completeness.py`), deterministic V6 assembler (`v6_assembler.py`), and official validator bridge (`validation.py`). |
| `src/dalet_search/pipeline.py` | End-to-end orchestration (`run_live_search`, `run_acquire_urls`, `run_eval_offline`), rolling Stage 2 concurrency, grace windows, and Skip Ledger recording. |
| `src/dalet_search/rerank.py` | Post-gate multimodal vision/text/heuristic reranker delegating thumbnail fetches to `acquisition.http.LiveHttpFetcher.fetch_image_bytes`. |
| `src/dalet_search/models.py` | Shared dataclasses (`BudgetConfig`, `SearchHit`, `CandidateLedgerEntry`, `ReferenceImage`), key validation, and credential/image redaction utilities. |
| `src/dalet_search/web/` | In-memory async job manager, concurrency/rate-limit admission, and payload builders (`jobs.py`); stdlib HTTP server serving `docs/index.html` (`server.py`). |
| `src/dalet_search/cli.py` | CLI entrypoints (`search`, `acquire-urls`, `eval-offline`, `demo`). |
| `docs/` | Canonical single-file frontend (`index.html`) and official-validated recorded showcase (`recorded-runs.json`). |
| `vendor/alabaster-v6-complete-contract/` | Untouched official Alabaster V6 JSON Schema and semantic validator. |

## Key Engineering Principles

1. **Open-Web Live Discovery Only**: Live search never falls back to static merchant catalogs or offline fixtures. Missing provider credentials fail explicitly with `ProviderNotConfiguredError`.
2. **Polite Acquisition & Honest Skip Ledger**: `robots.txt` rules, HTTP 403/429 responses, and bot/CAPTCHA challenges stop immediately without bypass attempts. Every rejected candidate and its structured reason code are recorded in the run ledger.
3. **Zero-Invention V6 Truthfulness**: Every IR field is bound to a fetched snapshot via `EvidencePointer` (`snapshot_sha256`, `source_url`, `locator`, `excerpt`). Sold-out variants remain explicit (`"availability": "out_of_stock"`), and unverified variant sets, non-USD prices, or unverified US eligibility skip rather than guess.
4. **Post-Gate Reranking**: Reranking executes strictly after official V6 validation and only reorders or truncates already-valid records without modifying any field of the V6 JSON.

## Security Boundaries & Public BYOK Runtime

### Outbound HTTP Security Boundary (`acquisition/http.py`)

All outbound merchant page and thumbnail requests pass through `LiveHttpFetcher` with `enforce_ssrf=True` by default:
- Disables environment proxy inheritance (`trust_env=False`) and fails closed on unpinned proxy transports.
- Restricts schemes to `http`/`https` and standard ports (`80`/`443`), rejecting port `:0` and non-standard ports.
- Resolves DNS before every request and 3xx redirect hop, verifying that every returned IPv4/IPv6 address (including IPv4-mapped IPv6) is globally routable, and pins the TCP connection to the validated IP while preserving TLS SNI and RFC 6265 host-strict cookie isolation.

### Public BYOK & Frontend Security (`web/` + `docs/index.html`)

- **Per-Request Credential Isolation**: In `--public-byok` mode, server environment variables and disk caches are ignored. Visitor keys arrive strictly in `X-Provider-Api-Key` (never URL query strings), are never persisted to disk or logs, and are scrubbed to `[REDACTED]` in any error response. Async job polling binds each `job_id` to a SHA-256 digest of `job_id:api_key`.
- **Single Canonical Frontend**: `web/server.py` serves `docs/index.html` directly in both local and `--public-byok` modes. Local loopback mode injects a per-process `X-Demo-Token` CSRF token and exposes Offline Fixtures and memory-only photo search; `--public-byok` and static GitHub Pages modes omit local CSRF tokens and run strictly in BYOK + Recorded Showcase mode.
- **Origin Trust & Credential Lifecycle**: On static GitHub Pages hosts (`www.allenge.me`, `allenge007.github.io`), `docs/index.html` pre-wires the first-party Render backend (`https://dalet-product-search-byok.onrender.com`) using strict `URL.origin` equality. Any untrusted `?api=` origin (including prefix-spoofed domains) displays an explicit confirmation banner and blocks credential transmission until confirmed. All credentialed `fetch()` calls enforce `redirect: "error"` and `cache: "no-store"`, and changing the backend origin immediately aborts active polls and wipes the in-memory API key.
- **Admission & Framing Controls**: `--public-byok` enforces explicit CORS origin allowlists, rejects `Transfer-Encoding` and duplicate/missing `Content-Length` headers, caps body size (`16 KiB`), query length (`400` chars), and result count (`5`), and applies a global concurrency semaphore plus per-IP sliding-window rate limiting (`--trust-proxy` reads only the rightmost `X-Forwarded-For` IP).

### Scaling Beyond Single-Process Demo Hosting

The stdlib `ThreadingHTTPServer` keeps single-container deployments minimal (~50 MB RSS, well within free-tier container budgets). For higher-throughput multi-tenant production workloads, the same `pipeline.py` and `web/jobs.py` boundaries can be hosted behind an ASGI server (e.g., Uvicorn/FastAPI) with an external worker queue and Redis-backed rate limiting and job state.
