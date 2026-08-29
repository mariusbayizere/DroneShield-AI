#!/usr/bin/env python3
"""Monte Carlo fusion estimate under stated correlation assumptions.

# ⚠️ SIMULATION -- grounded in real per-modality confidence distributions, but
# the events themselves are SYNTHETICALLY PAIRED, not real synchronized
# recordings.

That label is the whole point, so read it precisely:

* **Real**: the per-modality presence-probability distributions. They come from
  each detector's own held-out test set (`extract_presence_distributions.py`)
  -- these are the scores the trained models actually produced.
* **Synthetic**: every "event". RF, acoustic and visual were evaluated on
  three unrelated corpora with different drones, sites and clocks. Pairing a
  DroneRF window with a DADS clip and a DUT image and calling the trio one
  event is an invention of this script.
* **Assumed**: the correlation structure between the three modalities' errors.
  This is the crux (see below).

## What this method CAN tell you

Whether fusion is *plausible* to help, and roughly how much, **conditional on
an assumed error-correlation structure.** It turns "we can't say anything"
into "here is what follows from each assumption", which is strictly more
informative -- provided the conditional is never dropped.

## What it CANNOT tell you

**The real answer.** Fusion's benefit depends almost entirely on how the three
sensors' errors correlate, and *that correlation is unmeasurable without
synchronized field data*. Independent errors are the best case for fusion --
this is exactly the regime where combining sensors helps most. Real sensors
share failure causes (the drone is far away; it is behind a tree; it is
raining; it is a bird) that push errors together, and correlated errors erode
the benefit. **This script cannot tell you which regime you are in.** Choosing
the optimistic one and reporting a single number would be the exact
self-deception the rest of this project is built to avoid.

## Method

For each simulated event with a known truth label:

1. Draw a latent Gaussian vector with an equicorrelation matrix (rho on every
   off-diagonal), so a single knob spans independent (rho=0) to strongly
   coupled (rho=0.9) errors.
2. Map each latent to a uniform via the normal CDF (a Gaussian copula), then
   through the **empirical inverse CDF of that modality's real presence
   distribution for the true class**. So marginals are exactly the measured
   ones, and only the dependence between them is assumed.
3. Fuse with the real `FusionEngine`.
4. Score fused detection against each single modality, sweeping the decision
   threshold, and compare at each one's own best operating point.

Usage:
    python scripts/fusion_monte_carlo.py
    python scripts/fusion_monte_carlo.py --events 20000 --rho 0.0 0.3 0.6 0.9
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.schema import ModalityOutput  # noqa: E402
from src.fusion.context import NullContext  # noqa: E402
from src.fusion.engine import FusionEngine  # noqa: E402

MODALITIES = ("rf", "acoustic", "visual")

LABEL = ("SIMULATION - grounded in real per-modality confidence distributions, "
         "but events are synthetically paired, not real synchronized recordings")


def empirical_quantile(samples: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Inverse CDF of an empirical sample, evaluated at uniforms `u`.

    Keeps each modality's marginal exactly as measured; only the dependence
    between modalities is imposed by the copula.
    """
    if samples.size == 0:
        raise ValueError("cannot sample from an empty distribution")
    return np.quantile(samples, np.clip(u, 0.0, 1.0), method="linear")


def gaussian_copula_uniforms(n: int, dim: int, rho: float,
                             rng: np.random.Generator) -> np.ndarray:
    """`n x dim` uniforms with equicorrelation `rho` between every pair."""
    if not -1.0 / (dim - 1) < rho < 1.0:
        raise ValueError(f"rho={rho} outside the valid range for dim={dim}")
    cov = np.full((dim, dim), rho, dtype=np.float64)
    np.fill_diagonal(cov, 1.0)
    latent = rng.multivariate_normal(np.zeros(dim), cov, size=n, method="cholesky")
    # Normal CDF -> uniform margins.
    from math import sqrt
    return 0.5 * (1.0 + np.vectorize(_erf)(latent / sqrt(2.0)))


def _erf(x: float) -> float:
    from math import erf
    return erf(x)


def best_threshold_metrics(scores: np.ndarray, truth: np.ndarray,
                           thresholds: np.ndarray) -> dict:
    """Sweep thresholds, return the operating point with the best F1."""
    best = {"f1": -1.0}
    for t in thresholds:
        predicted = scores >= t
        tp = int(np.sum(predicted & (truth == 1)))
        fp = int(np.sum(predicted & (truth == 0)))
        fn = int(np.sum(~predicted & (truth == 1)))
        tn = int(np.sum(~predicted & (truth == 0)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if f1 > best["f1"]:
            best = {
                "threshold": float(t), "f1": float(f1),
                "precision": float(precision), "recall": float(recall),
                "accuracy": float((tp + tn) / len(truth)),
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            }
    return best


def roc_auc(scores: np.ndarray, truth: np.ndarray) -> float:
    """AUC via the rank (Mann-Whitney) identity. numpy only."""
    positives, negatives = scores[truth == 1], scores[truth == 0]
    if positives.size == 0 or negatives.size == 0:
        return float("nan")
    order = np.argsort(np.concatenate([positives, negatives]), kind="mergesort")
    ranks = np.empty(order.size, dtype=np.float64)
    ranks[order] = np.arange(1, order.size + 1)
    # Average ranks within ties so the statistic stays correct for ties.
    combined = np.concatenate([positives, negatives])
    _, inverse, counts = np.unique(combined, return_inverse=True, return_counts=True)
    sums = np.zeros(counts.size)
    np.add.at(sums, inverse, ranks)
    ranks = (sums / counts)[inverse]
    rank_sum = ranks[: positives.size].sum()
    return float((rank_sum - positives.size * (positives.size + 1) / 2)
                 / (positives.size * negatives.size))


def simulate(distributions: dict, rho: float, n_events: int, prevalence: float,
             engine: FusionEngine, rng: np.random.Generator,
             visual_negative_assumption: str) -> dict:
    truth = (rng.random(n_events) < prevalence).astype(int)
    uniforms = gaussian_copula_uniforms(n_events, len(MODALITIES), rho, rng)

    scores = {}
    for index, name in enumerate(MODALITIES):
        column = np.empty(n_events)
        for label, mask in (("drone_present", truth == 1), ("no_drone", truth == 0)):
            if not mask.any():
                continue
            samples = np.asarray(distributions[name]["samples"][label], dtype=np.float64)
            if samples.size == 0:
                # Only reachable for visual/no_drone -- DUT has no negatives.
                samples = synthetic_visual_negatives(
                    visual_negative_assumption, int(mask.sum()), rng)
            column[mask] = empirical_quantile(samples, uniforms[mask, index])
        scores[name] = column

    fused = np.empty(n_events)
    for i in range(n_events):
        outputs = [
            ModalityOutput(
                modality=name, confidence=0.5, class_label="drone",
                timestamp=float(i), latency_ms=1.0,
                metadata={"presence_probability": float(np.clip(scores[name][i], 0, 1))},
            )
            for name in MODALITIES
        ]
        fused[i] = engine.fuse(outputs).threat_score

    thresholds = np.linspace(0.0, 1.0, 201)
    per_modality = {
        name: {**best_threshold_metrics(scores[name], truth, thresholds),
               "roc_auc": roc_auc(scores[name], truth)}
        for name in MODALITIES
    }
    fused_metrics = {**best_threshold_metrics(fused, truth, thresholds),
                     "roc_auc": roc_auc(fused, truth)}

    best_single = max(per_modality, key=lambda k: per_modality[k]["f1"])
    return {
        "rho": rho,
        "n_events": n_events,
        "prevalence": prevalence,
        "per_modality": per_modality,
        "fused": fused_metrics,
        "best_single_modality": best_single,
        "best_single_f1": per_modality[best_single]["f1"],
        "fusion_f1_gain_over_best_single": (
            fused_metrics["f1"] - per_modality[best_single]["f1"]),
        "best_single_auc": per_modality[best_single]["roc_auc"],
        "fusion_auc_gain_over_best_single": (
            fused_metrics["roc_auc"] - per_modality[best_single]["roc_auc"]),
    }


def synthetic_visual_negatives(assumption: str, n: int,
                               rng: np.random.Generator) -> np.ndarray:
    """Stand-in for the visual no-drone distribution DUT does not contain.

    THIS IS AN ASSUMPTION, NOT DATA. Every result computed with it inherits
    that. The three settings bracket plausible camera false-positive behaviour.
    """
    if assumption == "optimistic":      # camera almost never fires on empty sky
        return np.clip(rng.beta(0.4, 12.0, size=n), 0.0, 1.0)
    if assumption == "moderate":        # occasional spurious box
        return np.clip(rng.beta(0.8, 6.0, size=n), 0.0, 1.0)
    if assumption == "pessimistic":     # fires on birds, clutter, glare
        return np.clip(rng.beta(1.5, 3.0, size=n), 0.0, 1.0)
    raise ValueError(f"unknown assumption {assumption!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distributions", default="docs/presence_distributions.json")
    parser.add_argument("--events", type=int, default=20000)
    parser.add_argument("--rho", type=float, nargs="+", default=[0.0, 0.3, 0.6, 0.9])
    parser.add_argument("--prevalence", type=float, default=0.5)
    parser.add_argument("--visual-negatives", default="moderate",
                        choices=["optimistic", "moderate", "pessimistic"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="docs/fusion_monte_carlo.json")
    args = parser.parse_args()

    path = Path(args.distributions)
    if not path.exists():
        print(f"ERROR: {path} not found -- run "
              "scripts/extract_presence_distributions.py first")
        return 1
    distributions = json.loads(path.read_text())["modalities"]

    engine = FusionEngine(context_provider=NullContext())
    rng = np.random.default_rng(args.seed)

    visual_negatives_are_real = bool(
        distributions["visual"]["samples"]["no_drone"])

    runs = [
        simulate(distributions, rho, args.events, args.prevalence, engine, rng,
                 args.visual_negatives)
        for rho in args.rho
    ]

    print(f"\n{'='*74}")
    print("MONTE CARLO FUSION ESTIMATE UNDER STATED ASSUMPTIONS")
    print(f"{'='*74}")
    print(f"{LABEL}\n")
    print(f"events per run : {args.events}   prevalence: {args.prevalence}")
    print(f"marginals      : REAL, from each detector's own held-out test set")
    print(f"pairing        : SYNTHETIC -- three unrelated corpora")
    print(f"correlation    : ASSUMED -- swept below, not measured")
    if not visual_negatives_are_real:
        print(f"visual no-drone: ASSUMED ({args.visual_negatives}) -- DUT test "
              f"has 0 drone-free images")
    print()
    header = f"{'rho':>5} {'best single':>12} {'single F1':>10} {'fused F1':>9} {'F1 gain':>9} {'AUC gain':>9}"
    print(header); print("-" * len(header))
    for run in runs:
        print(f"{run['rho']:>5.2f} {run['best_single_modality']:>12} "
              f"{run['best_single_f1']:>10.4f} {run['fused']['f1']:>9.4f} "
              f"{run['fusion_f1_gain_over_best_single']:>+9.4f} "
              f"{run['fusion_auc_gain_over_best_single']:>+9.4f}")

    print("\nHOW TO STATE THIS:")
    for run in runs:
        print(f"  If sensor errors are correlated at rho={run['rho']:.2f}, fusion "
              f"changes F1 over the best single sensor "
              f"({run['best_single_modality']}) by "
              f"{run['fusion_f1_gain_over_best_single']:+.4f}.")
    print("\nWhich rho is real is UNKNOWN and unmeasurable without synchronized")
    print("field data. Do not quote one row as 'the' fusion result.")

    payload = {
        "validation_status": LABEL,
        "what_is_real": "the per-modality presence distributions (each "
                        "detector's own held-out test set)",
        "what_is_synthetic": "the events -- RF, acoustic and visual come from "
                             "three unrelated corpora and were paired by this "
                             "script",
        "what_is_assumed": "the error-correlation structure between modalities, "
                           "swept over rho rather than measured"
                           + ("" if visual_negatives_are_real else
                              f"; AND the entire visual no-drone distribution "
                              f"('{args.visual_negatives}'), because DUT's test "
                              f"split contains no drone-free images"),
        "cannot_conclude": "which rho reflects reality. Independent errors "
                           "(rho=0) are the BEST case for fusion; real sensors "
                           "share failure causes (distance, occlusion, weather, "
                           "birds) that correlate their errors. This method "
                           "cannot identify the true regime.",
        "config": {
            "events": args.events, "prevalence": args.prevalence,
            "rho_swept": args.rho, "seed": args.seed,
            "visual_negative_assumption": (
                "REAL DATA" if visual_negatives_are_real else args.visual_negatives),
            "fusion_weights": engine.weights,
        },
        "runs": runs,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
