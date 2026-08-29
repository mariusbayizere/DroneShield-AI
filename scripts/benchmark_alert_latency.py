#!/usr/bin/env python3
"""Measure CPU latency for the alert engine (project rule 3).

Times `AlertEngine.observe` -- band mapping, hysteresis bookkeeping and payload
construction -- on an already-fused threat. Fusion's own cost is measured
separately by the modality benchmarks; this is the marginal cost of turning a
fused score into an operator-facing alert.

Expect it to be small. It is measured rather than assumed because rule 3 says
every inference module needs a measured figure, and "obviously fast" is how
unmeasured latency claims start.

Usage:
    python scripts/benchmark_alert_latency.py
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.alert.engine import AlertEngine  # noqa: E402
from src.alert.levels import UNCALIBRATED_NOTICE  # noqa: E402
from src.common.schema import ModalityOutput  # noqa: E402
from src.fusion.context import NullContext  # noqa: E402
from src.fusion.engine import FusionEngine  # noqa: E402


def free_ram_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return float("nan")


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=5000)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--out", default="docs/alert_latency.json")
    args = parser.parse_args()

    fusion = FusionEngine(context_provider=NullContext())
    outputs = [ModalityOutput(modality=m, confidence=0.5, class_label="drone",
                              timestamp=0.0, latency_ms=1.0,
                              metadata={"presence_probability": 0.6})
               for m in ("rf", "acoustic", "visual")]
    fused = fusion.fuse(outputs)

    engine = AlertEngine()
    for _ in range(args.warmup):
        engine.observe(fused)
    engine.reset()

    samples = []
    for i in range(args.reps):
        start = time.perf_counter()
        engine.observe(fused, timestamp=float(i))
        samples.append((time.perf_counter() - start) * 1000.0)
        # Keep history bounded so the measurement is of `observe`, not of a
        # list growing to 5,000 entries.
        if len(engine.history) > 64:
            engine.history.clear()
    samples.sort()

    report = {
        "modality": "alert",
        "measures": "AlertEngine.observe on an already-fused threat "
                    "(band mapping + hysteresis + payload construction)",
        "reps": args.reps,
        "mean_ms": round(statistics.fmean(samples), 5),
        "median_ms": round(statistics.median(samples), 5),
        "p90_ms": round(samples[int(len(samples) * 0.90)], 5),
        "p99_ms": round(samples[int(len(samples) * 0.99)], 5),
        "max_ms": round(samples[-1], 5),
        "cpu": cpu_model(),
        "cpu_count": os.cpu_count(),
        "load_average_1min": round(os.getloadavg()[0], 2),
        "free_ram_gb": round(free_ram_gb(), 2),
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "calibration_status": UNCALIBRATED_NOTICE,
        "caveat": ("Upper bound, measured on the loaded dev box rather than the "
                   "i7/16GB target named in the project rules. This is the "
                   "MARGINAL cost of alerting on an already-fused score; the "
                   "detection and fusion costs are measured separately."),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    print(f"AlertEngine.observe over {args.reps} reps:")
    print(f"  mean   {report['mean_ms']:.5f} ms")
    print(f"  median {report['median_ms']:.5f} ms")
    print(f"  p99    {report['p99_ms']:.5f} ms")
    print(f"  load average {report['load_average_1min']}, "
          f"free RAM {report['free_ram_gb']} GB")
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
