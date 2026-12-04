"""Hardware power, VRAM, and host RAM telemetry sampler (nvidia-smi / /proc/meminfo / custom hook)."""

from __future__ import annotations

import json
import shlex
import subprocess
import threading
import time
from dataclasses import dataclass


@dataclass
class TelemetrySample:
    ts: float
    power_w: float | None = None
    vram_used_mib: float | None = None
    vram_total_mib: float | None = None
    temp_c: float | None = None
    sm_clock_mhz: float | None = None
    host_ram_used_mib: float | None = None


@dataclass
class TelemetrySummary:
    samples: int = 0
    avg_power_w: float | None = None
    peak_power_w: float | None = None
    peak_vram_mib: float | None = None
    vram_total_mib: float | None = None
    peak_temp_c: float | None = None
    peak_host_ram_mib: float | None = None
    delta_host_ram_mib: float | None = None


def _read_host_ram_used_mib() -> float | None:
    try:
        vals: dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and parts[0] in ("MemTotal:", "MemAvailable:"):
                    vals[parts[0]] = int(parts[1])
        if "MemTotal:" in vals and "MemAvailable:" in vals:
            return (vals["MemTotal:"] - vals["MemAvailable:"]) / 1024.0
    except OSError:
        return None
    return None


def _sample_nvidia_smi(gpu_index: int) -> TelemetrySample:
    cmd = [
        "nvidia-smi",
        f"--id={gpu_index}",
        "--query-gpu=power.draw,memory.used,memory.total,temperature.gpu,clocks.current.sm",
        "--format=csv,noheader,nounits",
    ]
    sample = TelemetrySample(ts=time.monotonic(), host_ram_used_mib=_read_host_ram_used_mib())
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=2.0).strip()
        first = out.splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        if len(parts) >= 5:
            sample.power_w = float(parts[0]) if parts[0] not in ("N/A", "[N/A]", "") else None
            sample.vram_used_mib = float(parts[1]) if parts[1] not in ("N/A", "[N/A]", "") else None
            sample.vram_total_mib = float(parts[2]) if parts[2] not in ("N/A", "[N/A]", "") else None
            sample.temp_c = float(parts[3]) if parts[3] not in ("N/A", "[N/A]", "") else None
            sample.sm_clock_mhz = float(parts[4]) if parts[4] not in ("N/A", "[N/A]", "") else None
    except Exception:
        pass
    return sample


def _sample_custom(command: str) -> TelemetrySample:
    sample = TelemetrySample(ts=time.monotonic(), host_ram_used_mib=_read_host_ram_used_mib())
    try:
        out = subprocess.check_output(
            shlex.split(command), stderr=subprocess.DEVNULL, text=True, timeout=2.0
        ).strip()
        data = json.loads(out)
        for key in ("power_w", "vram_used_mib", "vram_total_mib", "temp_c", "sm_clock_mhz", "host_ram_used_mib"):
            if key in data and data[key] is not None:
                setattr(sample, key, float(data[key]))
    except Exception:
        pass
    return sample


class TelemetrySampler:
    """Background thread polling GPU power/VRAM and host RAM during a benchmark step."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        gpu_index: int = 0,
        interval_s: float = 0.25,
        custom_cmd: str = "",
    ) -> None:
        self.enabled = enabled
        self.gpu_index = gpu_index
        self.interval_s = max(interval_s, 0.05)
        self.custom_cmd = custom_cmd
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: list[TelemetrySample] = []

    def start(self) -> None:
        if not self.enabled:
            return
        self._samples.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            if self.custom_cmd:
                self._samples.append(_sample_custom(self.custom_cmd))
            else:
                self._samples.append(_sample_nvidia_smi(self.gpu_index))
            self._stop.wait(self.interval_s)

    def stop(self) -> TelemetrySummary:
        if not self.enabled:
            return TelemetrySummary()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if not self._samples:
            return TelemetrySummary()

        powers = [s.power_w for s in self._samples if s.power_w is not None]
        vrams = [s.vram_used_mib for s in self._samples if s.vram_used_mib is not None]
        totals = [s.vram_total_mib for s in self._samples if s.vram_total_mib is not None]
        temps = [s.temp_c for s in self._samples if s.temp_c is not None]
        rams = [s.host_ram_used_mib for s in self._samples if s.host_ram_used_mib is not None]

        return TelemetrySummary(
            samples=len(self._samples),
            avg_power_w=(sum(powers) / len(powers)) if powers else None,
            peak_power_w=max(powers) if powers else None,
            peak_vram_mib=max(vrams) if vrams else None,
            vram_total_mib=max(totals) if totals else None,
            peak_temp_c=max(temps) if temps else None,
            peak_host_ram_mib=max(rams) if rams else None,
            delta_host_ram_mib=(max(rams) - rams[0]) if len(rams) >= 2 else None,
        )
