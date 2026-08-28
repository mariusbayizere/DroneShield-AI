#!/usr/bin/env python3
"""Measure end-to-end acoustic inference latency on CPU (project rule 3).

Times the whole path a deployment pays for -- log-mel preprocessing plus the
CNN forward pass -- not just the forward, because preprocessing is a real
part of the budget on a CPU-only target.

Machine state (load average, free memory) is recorded alongside every result:
a latency measured on a loaded box is an upper bound, and the number must not
be quotable without its conditions.

Usage:
    python scripts/benchmark_acoustic_latency.py
    python scripts/benchmark_acoustic_latency.py --threads 1 2 4 --reps 300
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.acoustic.detector import AcousticDetector  # noqa: E402
from src.common.config import load_config  # noqa: E402


def machine_state() -> dict:
    """Load average and free memory, so a busy-box number says so."""
    state: dict = {"platform": platform.platform(), "cpu_count": os.cpu_count()}
    try:
        one, five, fifteen = os.getloadavg()
        state["loadavg"] = {"1min": round(one, 2), "5min": round(five, 2),
                            "15min": round(fifteen, 2)}
    except OSError:
        pass
    try:
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                key = line.split(":")[0]
                if key in ("MemTotal", "MemAvailable"):
                    info[key] = int(line.split()[1])
        state["mem_total_gb"] = round(info["MemTotal"] / 1024**2, 2)
        state["mem_available_gb"] = round(info["MemAvailable"] / 1024**2, 2)
    except (OSError, KeyError):
        pass
    return state


def time_detector(detector, waveform, reps: int, warmup: int) -> dict:
    for _ in range(warmup):
        detector.detect(waveform)
    samples = []
    for _ in range(reps):
        start = time.perf_counter()
        detector.detect(waveform)
        samples.append((time.perf_counter() - start) * 1000.0)
    samples.sort()
    return {
        "reps": reps,
        "mean_ms": round(statistics.fmean(samples), 3),
        "median_ms": round(statistics.median(samples), 3),
        "p95_ms": round(samples[int(0.95 * (len(samples) - 1))], 3),
        "min_ms": round(samples[0], 3),
        "max_ms": round(samples[-1], 3),
    }


def main() -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=cfg.acoustic.weights_path)
    parser.add_argument("--untrained", action="store_true",
                        help="benchmark a random-init model instead of the checkpoint")
    parser.add_argument("--reps", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--out", default="docs/acoustic_latency.json")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    if args.untrained or not checkpoint.exists():
        detector = AcousticDetector.untrained(cfg)
        source = "untrained_random_init"
    else:
        detector = AcousticDetector.from_checkpoint(checkpoint, cfg)
        source = str(checkpoint)
    print(f"Weights: {source}")
    print(f"Model  : {detector.model.num_parameters():,} parameters")
    print(f"Input  : {detector.window_samples} samples "
          f"({detector.window_samples / detector.sample_rate:.3f} s at "
          f"{detector.sample_rate} Hz) -> ({detector.n_mels}, frames)")

    rng = np.random.default_rng(args.seed)
    waveform = (rng.normal(0, 3000, detector.window_samples)).astype(np.int16)

    before = machine_state()
    print(f"\nMachine: load {before.get('loadavg', {}).get('1min')} | "
          f"{before.get('mem_available_gb')} GB available | {before.get('cpu_count')} cores")

    results = {}
    for threads in args.threads:
        torch.set_num_threads(threads)
        stats = time_detector(detector, waveform, args.reps, args.warmup)
        results[str(threads)] = stats
        print(f"  threads={threads}: mean {stats['mean_ms']:7.2f} ms  "
              f"median {stats['median_ms']:7.2f}  p95 {stats['p95_ms']:7.2f}")

    payload = {
        "weights": source,
        "note": "end-to-end: log-mel preprocessing + CNN forward, not forward alone",
        "model_parameters": detector.model.num_parameters(),
        "window_samples": detector.window_samples,
        "window_seconds": round(detector.window_samples / detector.sample_rate, 4),
        "n_mels": detector.n_mels,
        "n_fft": detector.n_fft,
        "hop_length": detector.hop_length,
        "machine_before": before,
        "machine_after": machine_state(),
        "by_threads": results,
        "caveat": (
            "Measured on the 4-core dev box, not the i7/16 GB target. "
            "Treat as an upper bound and re-measure on an idle target."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
