#!/usr/bin/env python3
"""chaos-llm-bench CLI: reproducible OpenAI-compatible LLM latency, power, and parity suite."""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from chaos_llm_bench.client import http_get_json
from chaos_llm_bench.report import render_comparison, render_markdown
from chaos_llm_bench.suites import run_cold_start, run_matrix_point, run_parity_suite


def _parse_int_list(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


async def _resolve_model(base_url: str, requested: str, api_key: str, insecure_tls: bool) -> str:
    if requested:
        return requested
    status, data = await http_get_json(base_url, "/v1/models", api_key=api_key, insecure_tls=insecure_tls)
    if status == 200 and isinstance(data, dict) and data.get("data"):
        return str(data["data"][0]["id"])
    raise SystemExit("error: --model not provided and /v1/models did not return a model id")


async def _cmd_run(args: argparse.Namespace) -> int:
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "")
    model = await _resolve_model(args.base_url, args.model, api_key, args.insecure_tls)
    concurrencies = _parse_int_list(args.concurrency)
    prompts = _parse_int_list(args.prompts)

    report: dict[str, Any] = {
        "metadata": {
            "label": args.label or model,
            "model": model,
            "base_url": args.base_url,
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "cold_start": None,
        "matrix": [],
        "parity": [],
    }

    if args.cold_start_cmd:
        print(f"[cold-start] running: {args.cold_start_cmd}", flush=True)
        cs = await run_cold_start(
            args.cold_start_cmd,
            args.base_url,
            model,
            health_path=args.health_path,
            api_key=api_key,
            startup_timeout_s=args.startup_timeout,
            insecure_tls=args.insecure_tls,
        )
        report["cold_start"] = asdict(cs)
        print(
            f"[cold-start] ok={cs.ok} health={cs.health_ms:.1f}ms first_token={cs.first_token_ms:.1f}ms",
            flush=True,
        )

    if not args.skip_matrix:
        for p_tok in prompts:
            for conc in concurrencies:
                print(
                    f"[matrix] C={conc} prompt={p_tok} max_out={args.max_tokens} ...",
                    flush=True,
                )
                pt = await run_matrix_point(
                    args.base_url,
                    model,
                    concurrency=conc,
                    target_prompt_tokens=p_tok,
                    max_output_tokens=args.max_tokens,
                    api_key=api_key,
                    test_prefix_cache=args.test_prefix_cache,
                    telemetry_enabled=not args.no_telemetry,
                    gpu_index=args.gpu_index,
                    telemetry_cmd=args.telemetry_cmd,
                    timeout_s=args.timeout,
                    insecure_tls=args.insecure_tls,
                )
                report["matrix"].append(asdict(pt))
                print(
                    f"  -> agg={pt.aggregate_tok_s:.1f} tok/s  decode_p50={pt.decode_tok_s_p50:.1f} tok/s  "
                    f"ttft_p50={pt.ttft_p50_ms:.1f}ms  tok/s/W={pt.tok_s_per_watt}",
                    flush=True,
                )

    if not args.skip_parity:
        print("[parity] running deterministic math + code + tool suite ...", flush=True)
        parity = await run_parity_suite(
            args.base_url,
            model,
            api_key=api_key,
            max_tokens=args.parity_max_tokens,
            timeout_s=args.timeout,
            insecure_tls=args.insecure_tls,
        )
        report["parity"] = [asdict(c) for c in parity]
        passed = sum(1 for c in parity if c.passed)
        print(f"[parity] {passed}/{len(parity)} passed", flush=True)

    md = render_markdown(report)
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        p = Path(args.out_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md + "\n", encoding="utf-8")
    print("\n" + md)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="chaos-llm-bench", description="Zero-dependency LLM benchmark & parity suite")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="Run throughput matrix, telemetry, cold-start, and parity checks")
    r.add_argument("--base-url", required=True, help="OpenAI-compatible server root URL (e.g. http://127.0.0.1:8000)")
    r.add_argument("--model", default="", help="Model ID (auto-detected from /v1/models if omitted)")
    r.add_argument("--api-key", default="", help="Bearer API key (or set OPENAI_API_KEY)")
    r.add_argument("--label", default="", help="Human label for report header and A/B diffs")
    r.add_argument("--concurrency", default="1,4,8", help="Comma-separated concurrency levels (default: 1,4,8)")
    r.add_argument("--prompts", default="512,4096,16384", help="Comma-separated prompt token targets")
    r.add_argument("--max-tokens", type=int, default=192, help="Output token budget per matrix request")
    r.add_argument("--parity-max-tokens", type=int, default=1024, help="Output token budget per parity case")
    r.add_argument("--test-prefix-cache", action="store_true", help="Reuse identical prompt prefix across concurrent calls")
    r.add_argument("--skip-matrix", action="store_true", help="Skip throughput matrix")
    r.add_argument("--skip-parity", action="store_true", help="Skip deterministic parity suite")
    r.add_argument("--cold-start-cmd", default="", help="Optional command to launch server and time cold start")
    r.add_argument("--health-path", default="/health", help="Health endpoint path for cold-start probe")
    r.add_argument("--startup-timeout", type=float, default=120.0, help="Cold-start timeout in seconds")
    r.add_argument("--gpu-index", type=int, default=0, help="GPU index for nvidia-smi telemetry")
    r.add_argument("--telemetry-cmd", default="", help="Custom JSON telemetry command (overrides nvidia-smi)")
    r.add_argument("--no-telemetry", action="store_true", help="Disable power/VRAM/RAM sampling")
    r.add_argument("--timeout", type=float, default=240.0, help="Per-request HTTP timeout in seconds")
    r.add_argument("--insecure-tls", action="store_true", help="Skip TLS certificate verification")
    r.add_argument("--out-json", default="", help="Write raw JSON results to path")
    r.add_argument("--out-md", default="", help="Write Markdown report to path")

    c = sub.add_parser("compare", help="Compare two JSON benchmark reports (baseline vs candidate)")
    c.add_argument("baseline", type=Path, help="Baseline JSON report")
    c.add_argument("candidate", type=Path, help="Candidate JSON report")
    c.add_argument("--out-md", default="", help="Optional path to write Markdown diff")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "compare":
        md = render_comparison(args.baseline, args.candidate)
        if args.out_md:
            Path(args.out_md).write_text(md + "\n", encoding="utf-8")
        print(md)
        return 0
    return asyncio.run(_cmd_run(args))


if __name__ == "__main__":
    sys.exit(main())
