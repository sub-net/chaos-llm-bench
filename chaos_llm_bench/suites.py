"""Benchmark suites: cold start, concurrency x context matrix, and deterministic parity."""

from __future__ import annotations

import asyncio
import json
import math
import re
import shlex
import subprocess
import time
from dataclasses import asdict, dataclass
from typing import Any

from .client import StreamResult, http_get_json, stream_chat_completion
from .telemetry import TelemetrySampler, TelemetrySummary


@dataclass
class MatrixPoint:
    concurrency: int
    target_prompt_tokens: int
    max_output_tokens: int
    ok_requests: int
    failed_requests: int
    wall_s: float
    avg_prompt_tokens: float
    total_completion_tokens: int
    aggregate_tok_s: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    decode_tok_s_p50: float
    tpot_p50_ms: float
    tok_s_per_watt: float | None
    telemetry: dict[str, Any]
    errors: list[str]


@dataclass
class ParityCaseResult:
    case_id: str
    category: str
    passed: bool
    loop_detected: bool
    ttft_ms: float
    completion_tokens: int
    expected: str
    observed: str
    error: str = ""


@dataclass
class ColdStartResult:
    command: str
    health_ms: float
    first_token_ms: float
    total_ms: float
    ok: bool
    error: str = ""


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def detect_repetition_loop(text: str, ngram_words: int = 8, min_repeats: int = 5) -> bool:
    """Flag degenerate repetition loops where an N-word span repeats >= min_repeats times."""
    words = text.split()
    if len(words) < ngram_words * min_repeats:
        return False
    counts: dict[tuple[str, ...], int] = {}
    for i in range(len(words) - ngram_words + 1):
        gram = tuple(words[i : i + ngram_words])
        c = counts.get(gram, 0) + 1
        if c >= min_repeats:
            return True
        counts[gram] = c
    return False


def build_unique_prompt(target_tokens: int, request_id: int, test_prefix_cache: bool = False) -> str:
    """Generate a deterministic ~target_tokens prompt.

    By default each request starts with a unique nonce so KV prefix caches do not inflate
    prefill speed; pass test_prefix_cache=True to reuse a shared prefix deliberately.
    """
    header = (
        "Shared telemetry archive for prefix-cache test.\n"
        if test_prefix_cache
        else f"Unique benchmark run nonce={request_id:06d} ts={time.time_ns()}.\n"
    )
    tail = (
        "\nUsing only the log records above, write a concise 120-word technical summary "
        "covering throughput trends, thermal headroom, and memory bandwidth behavior."
    )
    # Natural English telemetry prose averages ~4.5 chars/token in modern BPE tokenizers.
    target_chars = max(int(target_tokens * 4.2) - len(header) - len(tail), 128)
    sentences = [
        "Thermal telemetry remained stable while the scheduler distributed batch prefills across active compute streams without stalling memory controllers.",
        "Kernel launch overhead stayed minimal during sustained decode steps because persistent ring buffers avoided repeated host synchronization barriers.",
        "Paged attention blocks maintained high cache hit rates under mixed concurrency while keeping total device memory utilization within planned limits.",
        "Power draw tracked memory bandwidth closely across sequential layers and returned to idle baseline shortly after stream completion.",
    ]
    lines: list[str] = [header]
    acc = len(header)
    row = 0
    while acc < target_chars:
        seed_val = (row * 17 + (0 if test_prefix_cache else request_id * 31)) % 997
        base = sentences[row % len(sentences)]
        line = f"Window {row} sample {seed_val}: {base}\n"
        lines.append(line)
        acc += len(line)
        row += 1
    lines.append(tail)
    return "".join(lines)


async def run_matrix_point(
    base_url: str,
    model: str,
    *,
    concurrency: int,
    target_prompt_tokens: int,
    max_output_tokens: int,
    api_key: str = "",
    test_prefix_cache: bool = False,
    telemetry_enabled: bool = True,
    gpu_index: int = 0,
    telemetry_cmd: str = "",
    timeout_s: float = 240.0,
    insecure_tls: bool = False,
) -> MatrixPoint:
    sampler = TelemetrySampler(
        enabled=telemetry_enabled,
        gpu_index=gpu_index,
        custom_cmd=telemetry_cmd,
    )

    async def _one(idx: int) -> StreamResult:
        prompt = build_unique_prompt(target_prompt_tokens, idx, test_prefix_cache)
        return await stream_chat_completion(
            base_url,
            model,
            [{"role": "user", "content": prompt}],
            api_key=api_key,
            max_tokens=max_output_tokens,
            temperature=0.0,
            seed=42 + idx,
            timeout_s=timeout_s,
            insecure_tls=insecure_tls,
        )

    sampler.start()
    t0 = time.perf_counter()
    results = await asyncio.gather(*(_one(i) for i in range(concurrency)))
    wall_s = max(time.perf_counter() - t0, 1e-6)
    tel: TelemetrySummary = sampler.stop()

    ok = [r for r in results if r.ok]
    bad = [r for r in results if not r.ok]
    total_out = sum(r.completion_tokens for r in ok)
    agg_tok_s = total_out / wall_s
    tok_s_per_w = (agg_tok_s / tel.avg_power_w) if (tel.avg_power_w and tel.avg_power_w > 0) else None

    return MatrixPoint(
        concurrency=concurrency,
        target_prompt_tokens=target_prompt_tokens,
        max_output_tokens=max_output_tokens,
        ok_requests=len(ok),
        failed_requests=len(bad),
        wall_s=round(wall_s, 3),
        avg_prompt_tokens=round(sum(r.prompt_tokens for r in ok) / len(ok), 1) if ok else 0.0,
        total_completion_tokens=total_out,
        aggregate_tok_s=round(agg_tok_s, 2),
        ttft_p50_ms=round(_percentile([r.ttft_ms for r in ok], 50), 2),
        ttft_p95_ms=round(_percentile([r.ttft_ms for r in ok], 95), 2),
        decode_tok_s_p50=round(_percentile([r.decode_tok_s for r in ok], 50), 2),
        tpot_p50_ms=round(_percentile([r.tpot_ms for r in ok], 50), 2),
        tok_s_per_watt=round(tok_s_per_w, 4) if tok_s_per_w is not None else None,
        telemetry=asdict(tel),
        errors=[r.error for r in bad[:5]],
    )


async def run_cold_start(
    command: str,
    base_url: str,
    model: str,
    *,
    health_path: str = "/health",
    api_key: str = "",
    startup_timeout_s: float = 120.0,
    insecure_tls: bool = False,
) -> ColdStartResult:
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        shlex.split(command),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    health_ms = 0.0
    try:
        deadline = t0 + startup_timeout_s
        while time.perf_counter() < deadline:
            if proc.poll() is not None:
                return ColdStartResult(
                    command=command,
                    health_ms=0.0,
                    first_token_ms=0.0,
                    total_ms=(time.perf_counter() - t0) * 1000.0,
                    ok=False,
                    error=f"launcher exited early with code {proc.returncode}",
                )
            try:
                status, _ = await http_get_json(
                    base_url, health_path, api_key=api_key, timeout_s=1.0, insecure_tls=insecure_tls
                )
                if status == 200:
                    health_ms = (time.perf_counter() - t0) * 1000.0
                    break
            except Exception:
                pass
            await asyncio.sleep(0.05)

        if health_ms == 0.0:
            return ColdStartResult(
                command=command,
                health_ms=0.0,
                first_token_ms=0.0,
                total_ms=(time.perf_counter() - t0) * 1000.0,
                ok=False,
                error=f"health check timed out after {startup_timeout_s}s",
            )

        res = await stream_chat_completion(
            base_url,
            model,
            [{"role": "user", "content": "Reply with the single word OK."}],
            api_key=api_key,
            max_tokens=16,
            temperature=0.0,
            seed=42,
            insecure_tls=insecure_tls,
        )
        t_end = time.perf_counter()
        return ColdStartResult(
            command=command,
            health_ms=round(health_ms, 2),
            first_token_ms=round(health_ms + res.ttft_ms, 2),
            total_ms=round((t_end - t0) * 1000.0, 2),
            ok=res.ok,
            error=res.error,
        )
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


MATH_CASES: list[tuple[str, str, str]] = [
    ("math_mul", "Compute 347 * 829. Output only the final integer.", "287663"),
    ("math_mod", "What is (2^15 + 1337) mod 97? Output only the final integer.", "58"),
    ("math_lcm", "What is the least common multiple of 42, 56, and 60? Output only the final integer.", "840"),
    ("math_seq", "Sum all integers from 1 to 200 inclusive. Output only the final integer.", "20100"),
    ("math_hex", "Convert hexadecimal 0x1B2A to decimal. Output only the final integer.", "6954"),
    ("math_rate", "A GPU generates 148 tokens/s at 370 W. What is 1000 * (148 / 370)? Output only the integer.", "400"),
]

CODE_CASES: list[tuple[str, str, str]] = [
    (
        "code_fib",
        "Write a Python function `fib(n)` returning the n-th Fibonacci number (fib(0)=0, fib(1)=1). "
        "Return only a fenced ```python``` block.",
        "assert fib(0) == 0 and fib(1) == 1 and fib(10) == 55 and fib(20) == 6765",
    ),
    (
        "code_rle",
        "Write a Python function `rle_encode(s: str) -> str` turning 'aaabbc' into 'a3b2c1' (empty -> ''). "
        "Return only a fenced ```python``` block.",
        "assert rle_encode('') == '' and rle_encode('aaabbc') == 'a3b2c1' and rle_encode('xyz') == 'x1y1z1'",
    ),
    (
        "code_merge",
        "Write a Python function `merge_intervals(iv)` merging overlapping [start, end] pairs and returning "
        "a sorted list of [start, end] lists. Return only a fenced ```python``` block.",
        "assert [list(x) for x in merge_intervals([[1,3],[2,6],[8,10],[15,18]])] == [[1,6],[8,10],[15,18]]",
    ),
    (
        "code_lru",
        "Write a Python function `is_balanced(s: str) -> bool` checking matching (), [], {} brackets. "
        "Return only a fenced ```python``` block.",
        "assert is_balanced('([{}])') and not is_balanced('([)]') and is_balanced('')",
    ),
]

TOOL_DEFS = [
    {
        "type": "function",
        "function": {
            "name": "get_gpu_metrics",
            "description": "Read current power, VRAM, and temperature for a GPU index.",
            "parameters": {
                "type": "object",
                "properties": {"gpu_index": {"type": "integer"}},
                "required": ["gpu_index"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_units",
            "description": "Convert a metric value between units.",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number"},
                    "from_unit": {"type": "string"},
                    "to_unit": {"type": "string"},
                },
                "required": ["value", "from_unit", "to_unit"],
            },
        },
    },
]

TOOL_CASES: list[tuple[str, str, str, dict[str, Any]]] = [
    (
        "tool_gpu0",
        "Check the current temperature and VRAM usage of GPU 0 using the available tool.",
        "get_gpu_metrics",
        {"gpu_index": 0},
    ),
    (
        "tool_gpu1",
        "Use the tool to read telemetry for GPU index 1.",
        "get_gpu_metrics",
        {"gpu_index": 1},
    ),
    (
        "tool_units",
        "Convert 32 gigabytes to mebibytes using the unit conversion tool.",
        "convert_units",
        {"value": 32},
    ),
    (
        "tool_watts",
        "Convert 450 watts to kilowatts using the convert_units tool.",
        "convert_units",
        {"value": 450},
    ),
]


def _extract_python_block(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return m.group(1) if m else text


def _eval_python_snippet(code: str, check_stmt: str) -> tuple[bool, str]:
    script = f"{code}\n\n{check_stmt}\n"
    try:
        proc = subprocess.run(
            ["python3", "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if proc.returncode == 0:
            return True, "assertions passed"
        return False, (proc.stderr or proc.stdout).strip()[:200]
    except Exception as exc:
        return False, str(exc)


def _last_integer(text: str) -> str:
    nums = re.findall(r"-?\d[\d,]*", text)
    return nums[-1].replace(",", "") if nums else ""


async def run_parity_suite(
    base_url: str,
    model: str,
    *,
    api_key: str = "",
    max_tokens: int = 512,
    timeout_s: float = 120.0,
    insecure_tls: bool = False,
) -> list[ParityCaseResult]:
    out: list[ParityCaseResult] = []

    for case_id, prompt, expected in MATH_CASES:
        res = await stream_chat_completion(
            base_url,
            model,
            [{"role": "user", "content": prompt}],
            api_key=api_key,
            max_tokens=max_tokens,
            temperature=0.0,
            seed=42,
            timeout_s=timeout_s,
            insecure_tls=insecure_tls,
        )
        obs = _last_integer(res.content)
        loop = detect_repetition_loop(res.content + " " + res.reasoning_content)
        out.append(
            ParityCaseResult(
                case_id=case_id,
                category="math",
                passed=res.ok and (obs == expected) and not loop,
                loop_detected=loop,
                ttft_ms=round(res.ttft_ms, 2),
                completion_tokens=res.completion_tokens,
                expected=expected,
                observed=obs or res.content.strip()[:60],
                error=res.error,
            )
        )

    for case_id, prompt, check_stmt in CODE_CASES:
        res = await stream_chat_completion(
            base_url,
            model,
            [{"role": "user", "content": prompt}],
            api_key=api_key,
            max_tokens=max_tokens,
            temperature=0.0,
            seed=42,
            timeout_s=timeout_s,
            insecure_tls=insecure_tls,
        )
        loop = detect_repetition_loop(res.content + " " + res.reasoning_content)
        if res.ok:
            ok_eval, msg = _eval_python_snippet(_extract_python_block(res.content), check_stmt)
        else:
            ok_eval, msg = False, res.error
        out.append(
            ParityCaseResult(
                case_id=case_id,
                category="code",
                passed=ok_eval and not loop,
                loop_detected=loop,
                ttft_ms=round(res.ttft_ms, 2),
                completion_tokens=res.completion_tokens,
                expected="assertions passed",
                observed=msg,
                error=res.error,
            )
        )

    for case_id, prompt, expected_fn, expected_args in TOOL_CASES:
        res = await stream_chat_completion(
            base_url,
            model,
            [{"role": "user", "content": prompt}],
            api_key=api_key,
            max_tokens=max_tokens,
            temperature=0.0,
            seed=42,
            tools=TOOL_DEFS,
            tool_choice="auto",
            timeout_s=timeout_s,
            insecure_tls=insecure_tls,
        )
        loop = detect_repetition_loop(res.content + " " + res.reasoning_content)
        passed = False
        obs = "no tool call"
        if res.ok and res.tool_calls:
            fn = res.tool_calls[0].get("function") or {}
            fn_name = fn.get("name", "")
            raw_args = fn.get("arguments", "{}")
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                args_match = all(
                    parsed_args.get(k) == v or str(parsed_args.get(k)) == str(v)
                    for k, v in expected_args.items()
                )
                passed = (fn_name == expected_fn) and args_match and not loop
                obs = f"{fn_name}({parsed_args})"
            except json.JSONDecodeError:
                obs = f"{fn_name}(invalid json: {raw_args[:60]})"
        out.append(
            ParityCaseResult(
                case_id=case_id,
                category="tool",
                passed=passed,
                loop_detected=loop,
                ttft_ms=round(res.ttft_ms, 2),
                completion_tokens=res.completion_tokens,
                expected=f"{expected_fn}({expected_args})",
                observed=obs,
                error=res.error,
            )
        )

    return out
