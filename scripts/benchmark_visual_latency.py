#!/usr/bin/env python3
"""Measure CPU inference latency for the visual detector (project rule 3).

Times the full path `VisualDetector.detect` covers -- letterboxing,
normalisation, forward pass and NMS -- because that is what a deployment
actually pays, not the forward pass alone.

Reports per-thread-count results and records the machine's load average and
free RAM alongside them. Phase 1 learned this the hard way: numbers taken on
a loaded box varied 2x between runs and 4 threads came out slower than 2, so
a latency figure without the load it was taken under is not a measurement.

Usage:
    python scripts/benchmark_visual_latency.py
    python scripts/benchmark_visual_latency.py --weights weights/visual_yolov8n.pt --reps 100
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_config  # noqa: E402
from src.visual.detector import VisualDetector  # noqa: E402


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


def bench(detector: VisualDetector, image, reps: int, warmup: int) -> dict:
    for _ in range(warmup):
        detector.detect(image)
    samples = []
    for _ in range(reps):
        started = time.perf_counter()
        detector.detect(image)
        samples.append((time.perf_counter() - started) * 1000.0)
    samples.sort()
    return {
        "reps": reps,
        "mean_ms": round(statistics.fmean(samples), 2),
        "median_ms": round(statistics.median(samples), 2),
        "p90_ms": round(samples[int(len(samples) * 0.90)], 2),
        "min_ms": round(samples[0], 2),
        "max_ms": round(samples[-1], 2),
        "stdev_ms": round(statistics.pstdev(samples), 2),
    }


def main() -> int:
    cfg = load_config()
    visual = cfg.visual

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=None,
                        help="checkpoint to benchmark; default COCO-pretrained")
    parser.add_argument("--image", default=None,
                        help="image to time; default a synthetic frame")
    parser.add_argument("--imgsz", type=int, default=visual.input_size)
    parser.add_argument("--reps", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--out", default="docs/visual_latency.json")
    args = parser.parse_args()

    import torch

    if args.weights and Path(args.weights).exists():
        detector = VisualDetector.from_checkpoint(args.weights)
        weights_note = args.weights
    else:
        detector = VisualDetector.pretrained()
        weights_note = (
            "coco_pretrained_not_finetuned -- LATENCY ONLY. COCO has no drone "
            "class, so this configuration detects nothing meaningful; the timing "
            "is still representative because cost does not depend on the weights."
        )
    detector.imgsz = args.imgsz

    if args.image:
        image = str(args.image)
    else:
        rng = np.random.default_rng(0)
        image = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)

    results = {}
    for n_threads in args.threads:
        torch.set_num_threads(n_threads)
        print(f"threads={n_threads} ...", flush=True)
        results[str(n_threads)] = bench(detector, image, args.reps, args.warmup)
        results[str(n_threads)]["load_average_1min"] = round(os.getloadavg()[0], 2)
        results[str(n_threads)]["free_ram_gb"] = round(free_ram_gb(), 2)
        print(f"  {results[str(n_threads)]['mean_ms']} ms mean / "
              f"{results[str(n_threads)]['median_ms']} ms median", flush=True)

    report = {
        "modality": "visual",
        "weights": weights_note,
        "imgsz": args.imgsz,
        "input_shape": (list(image.shape) if isinstance(image, np.ndarray) else args.image),
        "cpu": cpu_model(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "by_threads": results,
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "caveat": (
            "Upper bound. Measured on the loaded dev box, not the i7/16GB target "
            "named in the project rules; see load_average_1min per row. Re-measure "
            "on an idle target before quoting."
        ),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n-> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
