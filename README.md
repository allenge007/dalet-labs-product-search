# Dalet Labs Product Search

A live US product search, verification, and grounded Alabaster `scene-product-v6` assembly pipeline written in Python 3.12+.

- **Live Showcase & Hosted BYOK Demo (GitHub Pages, pre-wired to Render Free-tier BYOK backend)**: [https://www.allenge.me/dalet-labs-product-search/](https://www.allenge.me/dalet-labs-product-search/)
- **System Architecture**: [ARCHITECTURE.md](ARCHITECTURE.md)
- **One-Click Free BYOK Backend (Render Blueprint)**: [Deploy to Render](https://render.com/deploy?repo=https://github.com/allenge007/dalet-labs-product-search)

Every emitted product record is assembled deterministically from live merchant page evidence and passes the **untouched** official `vendor/alabaster-v6-complete-contract/validate_response.py` validator (Draft 2020-12 JSON Schema + production semantic validator) before reaching the output.

## Design Principles

- **Open-Web Live Discovery Only**: Zero static merchant catalogs, zero SearchAPI/SerpApi wrappers, and zero fallback to offline fixtures during live search. Missing provider credentials fail explicitly with `ProviderNotConfiguredError`.
- **Polite, Transparent Acquisition**: Strictly honors `robots.txt`, stops immediately on HTTP 403/429 or bot/CAPTCHA challenges (zero anti-bot bypasses), uses isolated per-request connections with snapshot-scoped RFC 6265 host-strict cookies, and records every skipped candidate and reason in a structured Skip Ledger.
- **Zero-Invention V6 Truthfulness**: `vendor/alabaster-v6-complete-contract/` is completely untouched. Every IR field carries a cryptographic `EvidencePointer` (`snapshot_sha256`, `source_url`, `locator`, `excerpt`), sold-out variants are explicitly preserved with `"availability": "out_of_stock"`, and US market eligibility requires an explicit US country/locale/shipping signal (never inferred from bare `$` or `USD` alone).
- **Post-Gate Reranking**: Visual and semantic reranking runs strictly *after* official V6 validation and only reorders/truncates already-verified records without mutating a single byte of any V6 field.

## Four-Stage Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full design overview, security boundaries, and scaling notes.

```
Stage 1 — Multi-Track Live Web Discovery (`providers/` + `discovery/`)
  ├── Pluggable live backends: OpenAI Responses (`web_search`), Gemini (`google_search`),
  │   and Anthropic (`web_search_20250305`)
  ├── Dual-track Round 0: immediate primary shopping query + parallel semantic intent
  │   expansion (category-agnostic, `site:` retailer operators stripped)
  ├── URL canonicalization, non-PDP filtering, Reciprocal Rank Fusion (RRF),
  │   per-domain first-pass prioritization (1 URL/domain before overflow)
  └── Dynamic exclusion re-query rounds when < max_results (zero general store spidering)
          │
          ▼
Stage 2 — Concurrent Live Acquisition & Completeness Proof (`acquisition/`, `contract/completeness.py`)
  ├── Rolling multi-domain concurrency (up to 6 domains, serialized per origin),
  │   single monotonic per-site deadline, immediate 403/429/robots short-circuiting
  ├── Public storefront adapters: Shopify (`HTML` + `/products/<handle>.js` + `.json`)
  │   and generic JSON-LD `ProductGroup` / `Product` + HTML DOM option controls
  ├── Snapshot-scoped RFC 6265 cookie jar (exact host-only matching, Secure & path enforced)
  └── Anti-self-verification completeness gate:
      • Cross-checks Shopify `.js` against independent `.json`, `ShopifyAnalytics.meta`,
        `<select name="id">`, DOM pickers, and JSON-LD counts
      • Rejects singleton JSON-LD products with unmapped DOM option pickers
      • Enforces explicit USD pricing, explicit US market/shipping eligibility
        (honoring `doesNotShip: true` exclusions), and explicit per-variant stock
          │
          ▼
Stage 3 — Grounded IR, Deterministic V6 Assembly & Validation (`contract/`)
  ├── `verify_ir_grounding()` verifies every field's `EvidencePointer` against `snapshot_sha256`
  ├── Strict V6 option-kind whitelist (unknown labels skip with `unmappable_option_kind`)
  ├── Exact 7 ordered page sections, 5 specification tabs, 36 fixed rows,
  │   strict `common` vs `selected` isolation, zero invented policies or size guides
  └── Runs untouched `vendor/alabaster-v6-complete-contract/` schema + semantic checks
          │
          ▼
Stage 4 — Post-Gate Multimodal Reranking (`rerank.py`) & Unified Web Demo (`web/` + `docs/index.html`)
  ├── Shared-budget reranker: vision + semantic (fetches public merchant hero thumbnails
  │   with anti-SSRF IP pinning, per-hop TLS SNI isolation, and size/MIME magic-byte caps)
  │   -> text semantic fallback -> deterministic heuristic fallback
  ├── Optional photo input (`--image-file` or local Web UI upload): processed strictly in memory
  │   (never persisted to disk/logs/caches) to run image-description search + visual rerank
  └── Stdlib HTTP server (`python -m dalet_search demo`) serving the single canonical
      `docs/index.html` in loopback local mode or hardened `--public-byok` mode
```

### Package Layout

```text
src/dalet_search/
├── providers/          # SearchProvider protocol, DiscoveryProvider ABC, OpenAI/Gemini/Anthropic adapters
├── discovery/          # Query normalization, URL canonicalization, RRF ranking & provider factory
├── acquisition/
│   ├── http.py         # LiveHttpFetcher (SSRF IP-pinning, TLS SNI, robots.txt, RFC 6265 cookies, thumbnails)
│   └── parsers/        # Shopify (.js/.json), JSON-LD ProductGroup/Product, and HTML/DOM extractors
├── contract/           # Grounded IR, completeness proofs, V6 assembler, and official validator bridge
├── web/                # In-memory job manager, rate limiter, and stdlib HTTP server serving docs/index.html
├── pipeline.py         # End-to-end orchestration (search, acquire-urls, eval-offline)
├── rerank.py           # Post-gate zero-mutation multimodal/text/heuristic reranker
├── models.py           # Shared dataclasses, key validation, and redaction helpers
└── cli.py              # CLI entrypoints (`search`, `acquire-urls`, `eval-offline`, `demo`)
```

## Quickstart (Python 3.12+)

### 1. Install Dependencies

```sh
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r vendor/alabaster-v6-complete-contract/requirements.txt
.venv/bin/pip install -e ".[dev]"
```

Verify the untouched official contract validator on its bundled example:

```sh
.venv/bin/python vendor/alabaster-v6-complete-contract/validate_response.py \
  vendor/alabaster-v6-complete-contract/examples/accepted-structure.json
```

### 2. Configure Live Search Provider Credentials

Live search uses one of the following environment variables (default provider: `openai`, default model: `gpt-6-luna`, overridable via `OPENAI_MODEL` or `--model`):

```sh
export OPENAI_API_KEY="your-openai-key"
# Optional alternative providers:
# export GEMINI_API_KEY="your-gemini-key"        # --provider gemini
# export ANTHROPIC_API_KEY="your-anthropic-key"  # --provider anthropic
```

### 3. Run Offline Verification (Zero Network, Zero API Keys)

```sh
.venv/bin/pytest -q
.venv/bin/python -m dalet_search eval-offline --fixtures tests/fixtures
```

### 4. Run Live Product Search (CLI)

```sh
.venv/bin/python -m dalet_search search \
  --query "cozy burgundy sweater for a winter dinner" \
  --max-results 5 \
  --max-candidates 30 \
  --max-rounds 3 \
  --timeout 9.0 \
  --out-dir runs/burgundy-sweater
```

Key CLI options for `search`:
- `--query`: Natural-language product query (optional when `--image-file` is provided).
- `--image-file`: Optional local JPEG/PNG/WEBP reference photo (`<= 4 MB`, held in memory only for image-description search and visual reranking).
- `--max-results` (default `5`), `--max-candidates` (default `30`), `--max-rounds` (default `3`), `--timeout` (default `9.0`s per site).
- `--provider` (`openai` | `gemini` | `anthropic`), `--model` (defaults to `gpt-6-luna` for OpenAI), `--no-vision-rerank`.

To acquire and validate specific live merchant URLs directly (without Stage 1 web search):

```sh
.venv/bin/python -m dalet_search acquire-urls \
  --urls https://example-brand.com/products/example-item \
  --out-dir runs/direct-acquire
```

Validate any emitted product JSON directly against the untouched official CLI:

```sh
.venv/bin/python vendor/alabaster-v6-complete-contract/validate_response.py \
  runs/burgundy-sweater/products/*.json
```

### 5. Launch the Interactive Local Web Demo

```sh
.venv/bin/python -m dalet_search demo --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765` in a browser. The local server uses Python's stdlib `http.server` (loopback binding only) and includes:
- **Live Search**: Natural-language query bar, optional in-memory photo attachment, real-time stage progress, and an **Advanced** panel for `Max results` (`1–10`), `Max candidates`, `Search rounds`, and visual reranking toggle.
- **Product Cards & V6 Inspector**: Displays verified US pricing, in-stock vs sold-out variant breakdowns, match reasoning, and raw official-validated V6 JSON.
- **Skip Ledger**: Transparent breakdown of every skipped store, rate limit, or completeness mismatch encountered during the run.
- **Offline Fixtures Tab**: Instant deterministic replay of the 8 contract verification fixtures without making any network calls.

## Verification & Benchmark Summary

### Offline Verification
- **Unit & Integration Suite**: `118/118` tests passing (`pytest -q`), covering V6 schema/semantic assembly, anti-self-verification completeness gates, per-request BYOK isolation (`openai`/`gemini`/`anthropic`), public CORS/rate-limit/framing/key-redaction controls, default-on fail-closed anti-SSRF guards (direct IPs, IPv4-mapped IPv6, DNS, proxy fail-closed, IP-pinned RFC 6265 cookies, non-standard ports, and redirect traps), host-strict cookies, cancellation teardown, local demo CSRF/origin controls, Node in-memory DOM security tests for the unified `docs/index.html` frontend (including first-party Render backend auto-wiring and prefix-spoof rejection), and official V6 validation of all bundled recorded showcase runs.
- **Offline Contract Evaluation**: `8/8` frozen fixtures passing (`eval-offline --fixtures tests/fixtures`), verifying both accepted multi-variant Shopify/JSON-LD products and hard-gate rejections (`unverified_variant_completeness`, `non_usd_currency`, `missing_explicit_stock`, `unmappable_option_kind`, `non_us_eligibility`).

### Live Cross-Category Recall Benchmark (`gpt-6-luna`)
Measured end-to-end across 5 diverse open-web queries (`max_results=5`, `max_candidates=30`, `max_rounds=3`, `timeout=9.0s`) with official validator CLI checks on every accepted product:

| Query | Accepted | Official V6 CLI | HTTP 429s | Wall-Clock Latency |
| --- | ---: | --- | ---: | ---: |
| `cozy burgundy sweater for a winter dinner` | 5 / 5 | 5 / 5 PASS | 0 | 32.3s |
| `red clothes` | 5 / 5 | 5 / 5 PASS | 0 | 26.1s |
| `minimalist waterproof commuter backpack` | 5 / 5 | 5 / 5 PASS | 0 | 17.9s |
| `ceramic pour over coffee dripper` | 5 / 5 | 5 / 5 PASS | 0 | 16.1s |
| `breathable linen shirt under $120` | 5 / 5 | 5 / 5 PASS | 0 | 24.5s |
| **Total** | **25 / 25** | **25 / 25 PASS** | **0** | **23.4s avg** |

## Public Demo / BYOK Architecture & Deployment

The repository ships a single zero-build frontend (`docs/index.html` + `docs/recorded-runs.json`) served identically by GitHub Pages and the Python stdlib backend (`web/server.py`) in both local and hardened `--public-byok` modes:

- **Zero-Key Recorded Showcase + Pre-Wired Hosted BYOK (GitHub Pages)**: Visiting [https://www.allenge.me/dalet-labs-product-search/](https://www.allenge.me/dalet-labs-product-search/) lets visitors immediately browse two independent real recorded 5/5 US runs (`ergonomic office chair` and `red clothes`) plus an explicitly labeled derived price-preference re-rank view (15 verified product cards passing untouched `vendor/alabaster-v6-complete-contract/validate_response.py`, with sold-out variant preservation and the full Skip Ledger) with zero API key setup. For live searches, the hosted static page is pre-wired to the first-party Render BYOK backend (`https://dalet-product-search-byok.onrender.com`); because it runs on Render Free tier, the first request after an idle period may take ~30–50s to wake up.
- **Bring Your Own Key (BYOK) Live Mode**: Visitors can use the pre-wired first-party backend or point the UI at any trusted self-hosted BYOK backend, select `openai`, `gemini`, or `anthropic`, and enter their own API key in memory only (never written to `localStorage`, cookies, or URL query strings; transmitted strictly via `X-Provider-Api-Key` with `redirect: "error"` and `cache: "no-store"`, cleared automatically on backend origin change; untrusted `?api=` URL parameters — including prefix-spoofed origins — are shown only as a confirmation banner requiring explicit visitor approval). Only submit API keys to a backend you trust.
- **Hardened Public Security Controls (`--public-byok` / `DALET_PUBLIC_BYOK=1`)**:
  - **Strict Per-Request Isolation**: Never reads or mutates `os.environ` keys; missing `X-Provider-Api-Key` returns HTTP `400`, query-string keys return HTTP `400`, and any error message containing credentials is scrubbed to `[REDACTED]`.
  - **Zero Persistent Caching**: Disables server-side result caching and cross-user job access (async job polling is bound to a SHA-256 digest of `job_id:api_key` without storing the raw key; official V6 CLI verification uses short-lived `TemporaryDirectory` files cleaned immediately on exit).
  - **Input, Framing, Concurrency & Rate Limits**: Enforces provider/model whitelists, `limit <= 5`, `16 KiB` body limit (`413`), `400`-char query limit, rejects `Transfer-Encoding` and duplicate/conflicting `Content-Length` headers (`400`/`411`), global concurrency semaphore (default `3`), and per-IP sliding-window rate limiting (default `10` searches / `10 min`, HTTP `429` + `Retry-After`). Only reads the rightmost `X-Forwarded-For` IP when `--trust-proxy` is explicitly enabled behind a loopback-only reverse proxy that overwrites client-supplied forwarding headers.
  - **Explicit CORS, Root UI & Health Endpoint**: Restricts cross-origin access to `--cors-origins` / `DALET_CORS_ORIGINS` (`OPTIONS` preflight + `Access-Control-Allow-Headers: Content-Type, X-Provider-Api-Key`), serves the BYOK UI on `/`, and exposes `GET /api/health` without leaking internal paths or environment variables.
  - **Default-On Anti-SSRF Guard (Fail-Closed)**: Disables environment proxy inheritance (`trust_env=False`), refuses unpinned proxy transports, validates `http`/`https`, standard public ports (`80`/`443`), and verifies that *all* resolved IPv4/IPv6 addresses (including IPv4-mapped IPv6 such as `::ffff:127.0.0.1` and `169.254.169.254`) are globally routable public IPs before every request and 3xx redirect hop (with RFC 6265 cookies matched against the canonical domain before IP pinning); blocked targets are logged as `ssrf_blocked`.

### One-Click Cloud Deployment (Render Blueprint) & Connecting the Frontend

1. Click [Deploy to Render](https://render.com/deploy?repo=https://github.com/allenge007/dalet-labs-product-search) to deploy `render.yaml` (`dalet-product-search-byok`, free Docker web service with `DALET_PUBLIC_BYOK=1`, `DALET_TRUST_PROXY=1`, `DALET_CORS_ORIGINS=https://www.allenge.me,https://allenge007.github.io`, and health check `/api/health`).
2. Open the GitHub Pages showcase at `https://www.allenge.me/dalet-labs-product-search/?api=https://<your-render-url>` (or paste your Render URL into **Backend API URL**).
3. When opening via `?api=...`, review the displayed origin in the confirmation banner and explicitly click **Trust & use this backend** before entering your OpenAI, Gemini, or Anthropic API key.

### Self-Hosting the Public BYOK Backend (Behind HTTPS Reverse Proxy)

```sh
.venv/bin/python -m dalet_search demo \
  --public-byok \
  --host 127.0.0.1 \
  --port 8765 \
  --cors-origins https://www.allenge.me,https://allenge007.github.io \
  --trust-proxy
```

Place Caddy or Nginx on the same host in front of `127.0.0.1:8765` for TLS termination, configure the reverse proxy to overwrite/strip client-supplied `X-Forwarded-For` headers and enforce request read timeouts/connection limits, then publish `docs/` via GitHub Pages (links with `?api=https://your-backend.example` display a confirmation banner before connecting).

## Known Boundaries & Trade-Offs

- **Hard-Stop Ethics over Coverage**: Storefronts returning HTTP 403/429, bot challenges, or `robots.txt` `Disallow` rules are skipped immediately and logged in the Skip Ledger rather than bypassed or retried aggressively. Similarly, SPA/JS-only pages without public Shopify endpoints or JSON-LD are skipped rather than scraped with headless browser automation.
- **Robots.txt 403/429 Fetch Boundary**: When a site's `/robots.txt` endpoint itself returns HTTP 403 or 429 (distinct from product/auxiliary 403/429 responses, which always hard-stop), the current robots parser treats the policy file as absent rather than disallowing the origin; product-level and auxiliary-endpoint 403/429 responses always halt immediately.
- **Strict US/USD Scope**: Only explicit US market/shipping eligibility and explicit USD pricing are accepted; non-USD currencies are never converted and bare `$`/`USD` never implies US eligibility.
- **Photo Search Semantics**: Optional photo upload performs in-memory multimodal image-description search plus visual candidate reranking over open-web product results; it is not pixel-level reverse image search.
- **Zero-Invention Content Boundary**: Merchant policies, brand stories, model measurements, and size guides that are not explicitly present on the fetched product page remain `null` / `"missing"` in the V6 payload.
