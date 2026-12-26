# WORK.md — Dalet Labs v2.1 Implementation Plan & Status

## Scope
Build the Dalet Labs Take-Home v2.1 live US product search and grounded Alabaster `scene-product-v6` assembly pipeline on worktree branch `impl-v21` (branched from `main` commit `7547f3e`), leaving `vendor/alabaster-v6-complete-contract/` completely untouched.

## Milestones & Checklist

- [x] **Step 0 — Official Contract Baseline & Environment**
  - Read `REQUEST.md`, `FORMATTING.md`, `destinations.md`, `scene-product-v6-response.schema.json`, `product_page_v6.schema.json`, `validate_response.py`, examples, and all Python validator modules.
  - Setup Python 3.12+ `.venv` with `jsonschema[format]==4.25.1`, `httpx`, `beautifulsoup4`, `pytest`.
  - Verified `validate_response.py` passes `accepted-structure.json` (rc=0) and rejects `rejected-missing-option-fields.json` (rc=1).

- [x] **Stage 1 — Pluggable Live Discovery & Ranking Ledger (`src/dalet_search/discovery.py`, `models.py`)**
  - Implemented `DiscoveryProvider` interface with `OpenAIWebSearchProvider`, `GeminiWebSearchProvider`, and `AnthropicWebSearchProvider` + `ProviderNotConfiguredError`.
  - Implemented US shopping query expansion (3–5 sub-queries, multi-round expansion, zero general two-hop spidering), URL canonicalization, non-PDP filtering, RRF ranking, budget guards, and structured `RunLedger`.

- [x] **Stage 2 — Single-Snapshot Live Acquisition & Anti-Self-Verification Completeness (`src/dalet_search/acquisition.py`, `completeness.py`)**
  - Implemented polite `LiveHttpFetcher` with `robots.txt` respect, SHA-256 snapshot digest, UTC `observed_at`, zero anti-bot/CAPTCHA bypass.
  - Implemented Shopify Storefront and Generic JSON-LD `ProductGroup`/`Product` adapters.
  - Implemented independent variant completeness reconciler, hard US/USD gate, hard explicit stock gate, and sold-out variant preservation.

- [x] **Stage 3 — Evidence-Pointer IR, Deterministic V6 Assembler & Official Validator (`src/dalet_search/ir.py`, `v6_assembler.py`, `validation.py`)**
  - Enforced mandatory `EvidencePointer` grounding via `verify_ir_grounding()`.
  - Enforced V6 per-field nullability whitelist (`options[].kind`, `options[].customer_option`, `options[].label`, omitting absent `purchasable`/`catalog_format`).
  - Built deterministic V6 assembler with exact 7 sections, 5 spec tabs, 36 fixed rows, strict `common` vs `selected` isolation, plain fit-note paragraphs, and zero invented content.
  - Integrated untouched official vendor validator (in-process + subprocess CLI + per-module attribution).

- [x] **Stage 4 — Pipeline, CLI, Offline CI Fixtures, Pytest Suite & Live US Merchant Verification (`src/dalet_search/pipeline.py`, `cli.py`, `tests/`)**
  - Built `search`, `acquire-urls`, and `eval-offline` CLI subcommands.
  - Added 7 frozen CI fixtures under `tests/fixtures/` and 15 deterministic pytest tests covering all required contract invariants.
  - Executed live `acquire-urls` against 5 real public US Shopify product URLs and verified all 4 accepted V6 outputs pass untouched `vendor/alabaster-v6-complete-contract/validate_response.py` (rc=0).
