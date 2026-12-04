# chaos-llm-bench

Zero-dependency, MIT-licensed benchmark and deterministic parity kit for OpenAI-compatible LLM servers (`chaOS` unikernels, SGLang, vLLM, llama.cpp).

Uses Python 3.11+ standard library only (`asyncio`, `ssl`, `json`, `subprocess`).

## What It Measures

1. **Cold start** (`--cold-start-cmd`): launcher start to `/health` 200 and first generated token (`ms`).
2. **Throughput and latency matrix**: concurrency (`C=1..16`) across prompt lengths (`512` to `128K` tokens) with unique non-cacheable prompts by default (optional `--test-prefix-cache`). Reports aggregate `tok/s`, per-request decode p50 `tok/s`, TTFT p50/p95 (`ms`), and TPOT p50 (`ms`).
3. **Power and memory telemetry**: samples GPU power (`W`), VRAM (`MiB`), temperature (`°C`), and host RAM (`MiB`, for CPU-offloaded tables such as PLE) via `nvidia-smi` or a custom JSON hook (`--telemetry-cmd`) to report `tok/s/W`.
4. **Deterministic parity** (`temperature=0`, `seed=42`): 6 exact-ground-truth math tasks, 4 executed Python coding tasks, 4 OpenAI function-calling tasks, and an n-gram repetition-loop check.
5. **A/B diff**: `compare baseline.json candidate.json` produces a Markdown comparison table across matched matrix points and parity scores.

## Quick Start

```bash
# Run throughput matrix + deterministic parity against any OpenAI-compatible server
python3 bench.py run \
  --base-url http://127.0.0.1:8000 \
  --label baseline-sglang \
  --concurrency 1,4,8 \
  --prompts 512,4096,16384 \
  --out-json results/baseline.json \
  --out-md results/baseline.md

# Compare two runs (e.g. Linux SGLang vs chaOS Ring-0)
python3 bench.py compare results/baseline.json results/chaos.json
```

## Custom Telemetry Hook

Pass `--telemetry-cmd "your-telemetry-script"` printing one JSON object per call:

```json
{"power_w": 310.5, "vram_used_mib": 24800, "vram_total_mib": 32607, "temp_c": 61, "host_ram_used_mib": 21400}
```

## License

MIT — see [LICENSE](LICENSE).
