"""JSON and Markdown report formatting + A/B comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def render_markdown(report: dict[str, Any]) -> str:
    meta = report.get("metadata", {})
    lines = [
        f"# chaos-llm-bench Report — `{meta.get('label') or meta.get('model', 'unknown')}`",
        "",
        f"- **Model:** `{meta.get('model', '')}`",
        f"- **Timestamp (UTC):** `{meta.get('timestamp_utc', '')}`",
        f"- **Base URL:** `{meta.get('base_url', '')}`",
        "",
    ]

    cold = report.get("cold_start")
    if cold:
        lines += [
            "## Cold Start",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| Health ready | {cold['health_ms']:.1f} ms |",
            f"| First token | {cold['first_token_ms']:.1f} ms |",
            f"| Total | {cold['total_ms']:.1f} ms |",
            f"| Status | {'PASS' if cold['ok'] else 'FAIL'} |",
            "",
        ]

    matrix = report.get("matrix") or []
    if matrix:
        lines += [
            "## Throughput & Latency Matrix",
            "",
            "| C | Prompt tok | Out tok | OK/Req | Agg tok/s | Decode p50 tok/s | TTFT p50 ms | TTFT p95 ms | TPOT p50 ms | Avg W | tok/s/W | Peak VRAM MiB | Peak RAM MiB |",
            "| ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in matrix:
            tel = row.get("telemetry") or {}
            avg_w = f"{tel['avg_power_w']:.1f}" if tel.get("avg_power_w") is not None else "-"
            tsw = f"{row['tok_s_per_watt']:.3f}" if row.get("tok_s_per_watt") is not None else "-"
            vram = f"{tel['peak_vram_mib']:.0f}" if tel.get("peak_vram_mib") is not None else "-"
            ram = f"{tel['peak_host_ram_mib']:.0f}" if tel.get("peak_host_ram_mib") is not None else "-"
            req_tot = row["ok_requests"] + row["failed_requests"]
            lines.append(
                f"| {row['concurrency']} | {row['avg_prompt_tokens']:.0f} ({row['target_prompt_tokens']}) "
                f"| {row['total_completion_tokens']} | {row['ok_requests']}/{req_tot} "
                f"| {row['aggregate_tok_s']:.2f} | {row['decode_tok_s_p50']:.2f} "
                f"| {row['ttft_p50_ms']:.1f} | {row['ttft_p95_ms']:.1f} | {row['tpot_p50_ms']:.2f} "
                f"| {avg_w} | {tsw} | {vram} | {ram} |"
            )
        lines.append("")

    parity = report.get("parity") or []
    if parity:
        passed = sum(1 for c in parity if c["passed"])
        loops = sum(1 for c in parity if c["loop_detected"])
        lines += [
            f"## Deterministic Parity ({passed}/{len(parity)} passed, {loops} loops)",
            "",
            "| Case | Cat | Result | Loop | TTFT ms | Tokens | Expected | Observed |",
            "| --- | --- | :---: | :---: | ---: | ---: | --- | --- |",
        ]
        for c in parity:
            obs = str(c["observed"]).replace("|", "\\|").replace("\n", " ")[:60]
            exp = str(c["expected"]).replace("|", "\\|")[:40]
            lines.append(
                f"| `{c['case_id']}` | {c['category']} | {'PASS' if c['passed'] else 'FAIL'} "
                f"| {'YES' if c['loop_detected'] else 'no'} | {c['ttft_ms']:.1f} "
                f"| {c['completion_tokens']} | `{exp}` | `{obs}` |"
            )
        lines.append("")

    return "\n".join(lines)


def render_comparison(base_path: Path, cand_path: Path) -> str:
    base = json.loads(base_path.read_text(encoding="utf-8"))
    cand = json.loads(cand_path.read_text(encoding="utf-8"))
    b_name = base.get("metadata", {}).get("label") or base_path.stem
    c_name = cand.get("metadata", {}).get("label") or cand_path.stem

    lines = [
        f"# A/B Comparison: `{b_name}` vs `{c_name}`",
        "",
    ]

    b_rows = {(r["concurrency"], r["target_prompt_tokens"]): r for r in (base.get("matrix") or [])}
    c_rows = {(r["concurrency"], r["target_prompt_tokens"]): r for r in (cand.get("matrix") or [])}
    keys = sorted(set(b_rows) & set(c_rows))
    if keys:
        lines += [
            "## Throughput & Latency Delta",
            "",
            "| C | Prompt | Agg tok/s (A -> B) | Delta | TTFT p50 ms (A -> B) | Delta | tok/s/W (A -> B) |",
            "| ---: | ---: | --- | ---: | --- | ---: | --- |",
        ]
        for k in keys:
            a, b = b_rows[k], c_rows[k]
            d_tok = ((b["aggregate_tok_s"] / a["aggregate_tok_s"]) - 1.0) * 100.0 if a["aggregate_tok_s"] > 0 else 0.0
            d_ttft = ((b["ttft_p50_ms"] / a["ttft_p50_ms"]) - 1.0) * 100.0 if a["ttft_p50_ms"] > 0 else 0.0
            tsw_a = f"{a['tok_s_per_watt']:.3f}" if a.get("tok_s_per_watt") else "-"
            tsw_b = f"{b['tok_s_per_watt']:.3f}" if b.get("tok_s_per_watt") else "-"
            lines.append(
                f"| {k[0]} | {k[1]} | {a['aggregate_tok_s']:.1f} -> {b['aggregate_tok_s']:.1f} | {d_tok:+.1f}% "
                f"| {a['ttft_p50_ms']:.1f} -> {b['ttft_p50_ms']:.1f} | {d_ttft:+.1f}% | {tsw_a} -> {tsw_b} |"
            )
        lines.append("")

    bp = base.get("parity") or []
    cp = cand.get("parity") or []
    if bp or cp:
        b_pass = sum(1 for x in bp if x["passed"])
        c_pass = sum(1 for x in cp if x["passed"])
        lines += [
            "## Parity Summary",
            "",
            f"- `{b_name}`: **{b_pass}/{len(bp)}** passed",
            f"- `{c_name}`: **{c_pass}/{len(cp)}** passed",
            "",
        ]
    return "\n".join(lines)
