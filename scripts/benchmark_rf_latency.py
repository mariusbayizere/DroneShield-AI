#!/usr/bin/env python3
"""Measure CPU inference latency of the RF detector (project rule 3).

Times the *whole* path the fusion layer pays for — STFT preprocessing plus the
CNN forward pass — because on a CPU-only target preprocessing is a real part
of the budget, not a rounding error. Preprocess and forward are also timed
separately so it is clear which half dominates.

Latency does not depend on whether the weights are trained, so this runs with
a random-init detector when no checkpoint exists. The output records which
case it was; a benchmark with `weights: untrained_random_init` is still a
valid latency number but says nothing about accuracy.

Results are written to `docs/rf_latency.json`.

Usage:
    python scripts/benchmark_rf_latency.py
    python scripts/benchmark_rf_latency.py --checkpoint weights/rf_cnn.pt --reps 500
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_config  # noqa: E402
from src.rf.detector import RFDetector  # noqa: E402
from src.rf.preprocess import preprocess_window  # noqa: E402


def machine_state() -> dict:
    """Load average and free memory, so a number measured on a busy box says so.

    A latency figure is only meaningful alongside what else the CPU was doing;
    recording it here stops a contended measurement from later being quoted as
    the machine's real capability.
    """
    state: dict = {"cpu_count": os.cpu_count()}
    try:
        one, five, fifteen = os.getloadavg()
        state["load_average"] = {"1min": one, "5min": five, "15min": fifteen}
        state["contended"] = one > 0.7 * (os.cpu_count() or 1)
    except (OSError, AttributeError):
        pass
    try:
        with open("/proc/meminfo") as f:
            info = {
                line.split(":")[0]: int(line.split()[1])
                for line in f
                if line.split(":")[0] in ("MemTotal", "MemAvailable")
            }
        state["mem_total_gb"] = round(info["MemTotal"] / 1024**2, 2)
        state["mem_available_gb"] = round(info["MemAvailable"] / 1024**2, 2)
    except (OSError, KeyError, IndexError):
        pass
    return state


def percentile_stats(samples_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "mean_ms": float(arr.mean()),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "std_ms": float(arr.std()),
    }


def bench_threads(
    detector: RFDetector,
    pair: np.ndarray,
    reps: int,
    warmup: int,
    threads: int,
) -> dict:
    """Time end-to-end detect(), plus preprocess and forward in isolation."""
    torch.set_num_threads(threads)

    for _ in range(warmup):
        detector.detect(pair)

    end_to_end: list[float] = []
    for _ in range(reps):
        start = time.perf_counter()
        out = detector.detect(pair)
        end_to_end.append((time.perf_counter() - start) * 1000.0)

    stft = detector.stft
    preprocess_ms: list[float] = []
    for _ in range(reps):
        start = time.perf_counter()
        spec = preprocess_window(
            pair,
            n_fft=stft["n_fft"],
            hop_length=stft["hop_length"],
            window=stft.get("window", "hann"),
        )
        preprocess_ms.append((time.perf_counter() - start) * 1000.0)

    batch = spec.unsqueeze(0)
    forward_ms: list[float] = []
    with torch.inference_mode():
        for _ in range(reps):
            start = time.perf_counter()
            detector.model(batch)
            forward_ms.append((time.perf_counter() - start) * 1000.0)

    return {
        "threads": threads,
        "reps": reps,
        # The self-reported number is what ModalityOutput.latency_ms carries.
        "reported_latency_ms": out.latency_ms,
        "end_to_end": percentile_stats(end_to_end),
        "preprocess_only": percentile_stats(preprocess_ms),
        "forward_only": percentile_stats(forward_ms),
    }


def main() -> int:
    cfg = load_config()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=cfg.rf.weights_path)
    parser.add_argument("--reps", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument(
        "--threads",
        type=int,
        nargs="*",
        default=None,
        help="thread counts to test (default: 1 and the machine default)",
    )
    parser.add_argument("--out", default="docs/rf_latency.json")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if ckpt_path.exists():
        detector = RFDetector.from_checkpoint(ckpt_path)
        weights_note = str(ckpt_path)
    else:
        detector = RFDetector.untrained(cfg)
        weights_note = "untrained_random_init"
        print(f"NOTE: no checkpoint at {ckpt_path} -- benchmarking a random-init model.")
        print("      Latency is unaffected by training; accuracy is NOT measured here.\n")

    rng = np.random.default_rng(args.seed)
    pair = rng.normal(0.0, 1.0, size=(2, detector.window_samples)).astype(np.float32)

    default_threads = torch.get_num_threads()
    thread_counts = args.threads if args.threads else sorted({1, default_threads})

    print(f"Model      : {detector.model.num_parameters():,} trainable parameters")
    print(f"Weights    : {weights_note}")
    print(f"Input      : (2, {detector.window_samples}) raw samples "
          f"-> spectrogram (2, {detector.stft['n_fft'] // 2 + 1}, "
          f"{detector.stft.get('frames', '?')})")
    print(f"Reps       : {args.reps} (+{args.warmup} warmup) per thread count\n")

    runs = [
        bench_threads(detector, pair, args.reps, args.warmup, threads)
        for threads in thread_counts
    ]
    for run in runs:
        e2e = run["end_to_end"]
        print(
            f"threads={run['threads']:2d}  end-to-end mean {e2e['mean_ms']:7.2f} ms  "
            f"median {e2e['median_ms']:7.2f}  p95 {e2e['p95_ms']:7.2f}  "
            f"(preprocess {run['preprocess_only']['mean_ms']:6.2f} + "
            f"forward {run['forward_only']['mean_ms']:6.2f})"
        )

    window_seconds = detector.window_samples / float(cfg.rf.sample_rate_hz)
    state = machine_state()
    if state.get("contended"):
        print(
            f"\nWARNING: load average {state['load_average']['1min']:.2f} on "
            f"{state['cpu_count']} CPUs -- the machine is busy, so these "
            "latencies are an upper bound, not the target hardware's figure."
        )
    payload = {
        "measured_on": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "default_torch_threads": default_threads,
            **state,
        },
        "model": {
            "parameters": detector.model.num_parameters(),
            "weights": weights_note,
            "task": detector.task,
            "classes": detector.classes,
        },
        "input": {
            "window_samples": detector.window_samples,
            "sample_rate_hz": cfg.rf.sample_rate_hz,
            "window_seconds": window_seconds,
            "stft": detector.stft,
        },
        "runs": runs,
        "note": (
            "End-to-end covers STFT preprocessing plus the CNN forward pass, "
            "which is what ModalityOutput.latency_ms reports. Accuracy is not "
            "measured here -- see scripts/eval_rf.py."
        ),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nOne window covers {window_seconds * 1000:.3f} ms of RF at "
          f"{cfg.rf.sample_rate_hz / 1e6:.0f} MSPS")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
