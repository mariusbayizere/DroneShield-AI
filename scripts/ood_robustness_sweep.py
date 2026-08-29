#!/usr/bin/env python3
"""Out-of-distribution robustness sweep -> docs/ood_robustness.json.

# SIMULATION DATA -- not field validated

Trains the trivial baseline on the default generator and tests it on datasets
built with DIFFERENT simulator parameters, one factor at a time, to see whether
classification depends on the exact settings.

This tests robustness **within the simulated world only**. Passing it would not
imply real-world validity; failing it means the situation is worse than that,
not different in kind.

Each factor is also re-run with `--scale-invariant` features (distances divided
by the site's protected radius) to separate fragility that is fixable from
fragility that is not.

Usage:
    python scripts/ood_robustness_sweep.py
    python scripts/ood_robustness_sweep.py --n-per-class 100   # faster
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

#: Each entry shifts exactly ONE group of parameters away from the training
#: generator (protected 200 / approach 800 / 120 s / noise 2.0 / dropout 0.05 /
#: variability 1.0).
FACTORS = {
    "noise": ["--position-noise-m", "6.0", "--dropout-rate", "0.20"],
    "variability": ["--variability", "1.8"],
    "geometry": ["--protected-radius-m", "320", "--approach-radius-m", "1200"],
    "duration": ["--duration-s", "60"],
    "all": ["--protected-radius-m", "320", "--approach-radius-m", "1200",
            "--duration-s", "90", "--position-noise-m", "5.0",
            "--dropout-rate", "0.15", "--variability", "1.6",
            "--wind-mps", "3.0", "-2.0", "0.0"],
}


def run(command: list[str]) -> None:
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{' '.join(command)} failed:\n{result.stderr[-2000:]}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/sim/trajectories")
    parser.add_argument("--n-per-class", type=int, default=200)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--out", default="docs/ood_robustness.json")
    args = parser.parse_args()

    started = time.perf_counter()
    results = {}
    with tempfile.TemporaryDirectory(prefix="ood_sweep_") as workspace:
        for name, extra in FACTORS.items():
            target = Path(workspace) / name
            print(f"[{time.strftime('%T')}] generating '{name}' shift ...", flush=True)
            run([sys.executable, "scripts/generate_trajectories.py",
                 "--n-per-class", str(args.n_per_class), "--seed", str(args.seed),
                 "--out", str(target), *extra])

            row = {"shift": " ".join(extra)}
            for label, flags in (("absolute", []), ("scale_invariant",
                                                    ["--scale-invariant"])):
                report = Path(workspace) / f"{name}_{label}.json"
                run([sys.executable, "scripts/trajectory_separability.py",
                     "--data", args.data, "--ood-data", str(target),
                     "--out", str(report), *flags])
                payload = json.loads(report.read_text())["out_of_distribution"]
                row[label] = {
                    "in_distribution_accuracy": payload["in_distribution_accuracy"],
                    "ood_accuracy": payload["ood_accuracy"],
                    "accuracy_drop": payload["accuracy_drop"],
                }
            results[name] = row
            print(f"  {name}: absolute {row['absolute']['ood_accuracy']:.4f}  "
                  f"scale-invariant {row['scale_invariant']['ood_accuracy']:.4f}",
                  flush=True)

    in_distribution = next(iter(results.values()))["absolute"][
        "in_distribution_accuracy"]
    payload = {
        "validation_status": "SIMULATION DATA - not field validated",
        "what_this_tests": (
            "Whether the trivial baseline's separability depends on the exact "
            "simulator parameters. This is robustness WITHIN the simulated "
            "world only -- it says nothing about real drone behaviour."
        ),
        "trained_on": args.data,
        "in_distribution_accuracy": in_distribution,
        "chance_accuracy": 0.25,
        "n_per_class": args.n_per_class,
        "seed": args.seed,
        "factors": results,
        "wall_clock_s": round(time.perf_counter() - started, 1),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
