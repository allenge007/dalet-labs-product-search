"""Stage 4 — CLI entrypoints (`python -m dalet_search` / `dalet-search`)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from dalet_search.web.server import DEFAULT_DEMO_MODEL, serve_demo
from dalet_search.models import (
    MAX_REFERENCE_IMAGE_BYTES,
    BudgetConfig,
    ProviderNotConfiguredError,
    validate_reference_image,
)
from dalet_search.pipeline import run_acquire_urls, run_eval_offline, run_live_search


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dalet-search",
        description="Dalet Labs v2.1 — Live US Product Search & Grounded Alabaster V6 Assembler",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. search (live discovery + live acquisition + V6 assembly + official validation)
    p_search = sub.add_parser(
        "search",
        help="Run live web search discovery, live merchant acquisition, and official V6 validation.",
    )
    p_search.add_argument(
        "--query",
        default="",
        help="Product search query (optional when --image-file is supplied).",
    )
    p_search.add_argument(
        "--image-file",
        type=Path,
        default=None,
        help="Optional local JPEG/PNG/WEBP reference photo (<= 4 MB, processed in memory only).",
    )
    p_search.add_argument(
        "--no-vision-rerank",
        action="store_true",
        help="Disable visual image download & multimodal reranking (falls back to text/heuristic).",
    )
    p_search.add_argument(
        "--provider",
        choices=["openai", "gemini", "anthropic"],
        default="openai",
        help="Live web search provider backend (requires matching API key env var).",
    )
    p_search.add_argument(
        "--model",
        default=None,
        help="Optional provider model override (default for openai: gpt-6-luna).",
    )
    p_search.add_argument("--max-results", type=int, default=5, help="Target qualified products.")
    p_search.add_argument("--max-candidates", type=int, default=30, help="Max candidate URLs.")
    p_search.add_argument("--max-rounds", type=int, default=3, help="Max live discovery rounds.")
    p_search.add_argument("--timeout", type=float, default=9.0, help="Per-site HTTP timeout (s).")
    p_search.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/latest-search"),
        help="Directory for results.json, products/*.json, run_ledger.json, summary.md.",
    )

    # 2. acquire-urls (live acquisition directly on merchant URLs)
    p_acq = sub.add_parser(
        "acquire-urls",
        help="Acquire live merchant URLs directly through Stage 2, Stage 3, and official V6 validator.",
    )
    p_acq.add_argument("--urls", nargs="+", required=True, help="One or more live merchant HTTPS URLs.")
    p_acq.add_argument("--timeout", type=float, default=15.0, help="Per-site HTTP timeout (s).")
    p_acq.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/latest-acquire"),
        help="Directory for results.json, products/*.json, run_ledger.json, summary.md.",
    )

    # 3. eval-offline (strictly offline CI evaluation over frozen fixtures)
    p_eval = sub.add_parser(
        "eval-offline",
        help="Run deterministic offline CI evaluation over frozen fixtures (never used by live search).",
    )
    p_eval.add_argument(
        "--fixtures",
        type=Path,
        default=Path("tests/fixtures"),
        help="Directory containing frozen JSON fixtures.",
    )
    p_eval.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional output directory for eval_offline_report.json.",
    )

    # 4. demo (local stdlib interactive web UI or public BYOK API server)
    p_demo = sub.add_parser(
        "demo",
        help="Start interactive web demo (loopback local mode by default, or --public-byok).",
    )
    p_demo.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host (default: 127.0.0.1; non-loopback requires --public-byok).",
    )
    p_demo.add_argument("--port", type=int, default=8765, help="Server port (default: 8765).")
    p_demo.add_argument(
        "--magpie-oai",
        action="store_true",
        help="Allow reading local Magpie OpenAI key in-memory when OPENAI_API_KEY is unset (ignored in --public-byok).",
    )
    p_demo.add_argument(
        "--sample-dir",
        type=Path,
        default=Path("/tmp/dalet-demo-sample"),
        help="Directory for sanitized latest_live.json cache in local mode (ignored in --public-byok).",
    )
    p_demo.add_argument(
        "--model",
        default=DEFAULT_DEMO_MODEL,
        help=f"Default OpenAI web_search model (default: {DEFAULT_DEMO_MODEL}).",
    )
    p_demo.add_argument(
        "--public-byok",
        action="store_true",
        default=os.environ.get("DALET_PUBLIC_BYOK", "").strip().lower() in {"1", "true", "yes"},
        help="Public BYOK mode: require X-Provider-Api-Key header per request, ignore env keys, zero disk persistence, enforce rate limits & CORS.",
    )
    p_demo.add_argument(
        "--cors-origins",
        default=os.environ.get("DALET_CORS_ORIGINS", ""),
        help="Comma-separated allowed CORS origins (e.g. https://allenge007.github.io).",
    )
    p_demo.add_argument(
        "--trust-proxy",
        action="store_true",
        default=os.environ.get("DALET_TRUST_PROXY", "").strip().lower() in {"1", "true", "yes"},
        help="Trust rightmost IP in X-Forwarded-For for rate limiting behind a reverse proxy.",
    )
    p_demo.add_argument(
        "--max-concurrency",
        type=int,
        default=None,
        help="Global concurrent search cap (default: 3 in --public-byok, 2 in local mode).",
    )
    p_demo.add_argument(
        "--rate-limit-max",
        type=int,
        default=10,
        help="Per-IP request limit per window in --public-byok mode (default: 10).",
    )
    p_demo.add_argument(
        "--rate-limit-window",
        type=float,
        default=600.0,
        help="Sliding rate-limit window in seconds for --public-byok mode (default: 600).",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "search":
        ref_image = None
        if args.image_file is not None:
            try:
                with args.image_file.open("rb") as fh:
                    raw_img_bytes = fh.read(MAX_REFERENCE_IMAGE_BYTES + 1)
                ref_image = validate_reference_image(raw_img_bytes)
            except (OSError, ValueError) as exc:
                print(f"ERROR: Invalid --image-file: {exc}", file=sys.stderr)
                return 2
        if not (args.query or "").strip() and ref_image is None:
            print("ERROR: Provide --query or --image-file.", file=sys.stderr)
            return 2

        budget = BudgetConfig(
            max_results=args.max_results,
            max_candidates=args.max_candidates,
            max_discovery_rounds=args.max_rounds,
            per_site_timeout_s=args.timeout,
        )
        try:
            output = run_live_search(
                query=args.query,
                provider_name=args.provider,
                budget=budget,
                out_dir=args.out_dir,
                model=args.model,
                reference_image=ref_image,
                enable_vision_rerank=not args.no_vision_rerank,
            )
        except (ProviderNotConfiguredError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

        print(
            json.dumps(
                {
                    "mode": "search",
                    "query": output.ledger.query,
                    "query_mode": output.ledger.query_mode,
                    "provider": args.provider,
                    "rerank_mode": output.ledger.rerank_mode,
                    "stage_timings": output.ledger.stage_timings,
                    "accepted_count": len(output.records),
                    "out_dir": str(args.out_dir),
                    "product_files": [str(p) for p in output.product_files],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "acquire-urls":
        budget = BudgetConfig(
            max_results=len(args.urls),
            max_candidates=len(args.urls),
            max_discovery_rounds=1,
            per_site_timeout_s=args.timeout,
        )
        output = run_acquire_urls(urls=args.urls, budget=budget, out_dir=args.out_dir)
        print(
            json.dumps(
                {
                    "mode": "acquire-urls",
                    "accepted_count": len(output.records),
                    "skipped_count": output.ledger.to_dict()["summary"]["skipped_count"],
                    "out_dir": str(args.out_dir),
                    "product_files": [str(p) for p in output.product_files],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "eval-offline":
        report = run_eval_offline(args.fixtures, out_dir=args.out_dir)
        print(json.dumps(report, indent=2))
        return 0 if report["all_passed"] else 1

    if args.command == "demo":
        cors_list = [o.strip() for o in (args.cors_origins or "").split(",") if o.strip()]
        return serve_demo(
            host=args.host,
            port=args.port,
            use_magpie_oai=args.magpie_oai,
            sample_dir=args.sample_dir,
            model=args.model,
            public_byok=args.public_byok,
            cors_origins=cors_list,
            trust_proxy=args.trust_proxy,
            max_concurrency=args.max_concurrency,
            rate_limit_max=args.rate_limit_max,
            rate_limit_window_s=args.rate_limit_window,
        )

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
