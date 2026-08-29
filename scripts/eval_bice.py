#!/usr/bin/env python3
"""BICE vs the trivial baseline, on identical splits and under identical shifts.

# ⚠️ SIMULATION DATA -- not field validated
# ⚠️ GROUND RULE 12: BICE accuracy is NEVER reported standalone.

## The question this answers

Phase 5 measured a trivial 8-feature baseline at **1.0000** in-distribution, so
BICE cannot beat it there -- that is a ceiling, not a contest. But those 8
features are per-flight **summary statistics** that discard temporal order
entirely, while BICE sees the sequence.

So: **does temporal structure survive a distribution shift better than summary
statistics do?** Both models are trained on the same flights, evaluated on the
same windows, and then run against the same shifted datasets Phase 5 used. If
temporal structure buys robustness, BICE degrades less. It may not, and that is
a publishable finding either way.

To keep the comparison honest, the baseline is given **exactly the same input
information**: it is fit on the 8 summary features of the same 30 s windows,
not of the whole flight, so neither model sees data the other does not.

Usage:
    python scripts/eval_bice.py
    python scripts/eval_bice.py --ood data/sim/bice/ood_noise data/sim/bice/ood_geometry
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bice.dataset import BICEWindowDataset  # noqa: E402
from src.bice.model import BICEModel  # noqa: E402
from src.common.baseline import SoftmaxRegression, standardize  # noqa: E402
from src.common.metrics import classification_report  # noqa: E402
from src.sim.features import feature_matrix  # noqa: E402
from src.sim.patterns import INTENT_CLASSES  # noqa: E402

SIMULATION_NOTICE = "SIMULATION DATA - not field validated"


def window_arrays(dataset: BICEWindowDataset, indices: list[int]):
    """Raw observed/valid slices for a set of windows -- the baseline's input."""
    observed, valid = [], []
    for i in indices:
        flight, start = dataset.index[i]
        stop = start + dataset.window_steps
        observed.append(dataset.observed[flight, start:stop])
        valid.append(dataset.valid[flight, start:stop])
    return np.stack(observed), np.stack(valid)


def baseline_features(dataset: BICEWindowDataset, indices: list[int]) -> np.ndarray:
    """The Phase 5 trivial features, scale-invariant, on the SAME windows."""
    observed, valid = window_arrays(dataset, indices)
    return feature_matrix(observed, valid, dataset.dt,
                          length_scale=dataset.protected_radius_m)


@torch.inference_mode()
def bice_predict(model, dataset, indices, batch_size=32):
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size)
    predictions, truth = [], []
    squared = np.zeros(len(dataset.horizons_s))
    count = 0
    for sequences, labels, targets in loader:
        logits, displacement, _ = model(sequences)
        predictions.extend(logits.argmax(dim=-1).tolist())
        truth.extend(labels.tolist())
        error = (displacement - targets).numpy()
        squared += np.sum(np.sum(error ** 2, axis=2), axis=0)
        count += len(sequences)
    rmse = {f"{int(h)}s": float(np.sqrt(squared[i] / max(count, 1)))
            for i, h in enumerate(dataset.horizons_s)}
    return np.array(predictions), np.array(truth), rmse



def constant_velocity_baseline(dataset: BICEWindowDataset,
                               indices: list[int]) -> tuple[dict, dict]:
    """Extrapolate the last observed velocity forward. The trivial predictor.

    Ground rule 12's logic applies to the trajectory head too: an RMSE in
    metres means nothing on its own. A drone at ~10 m/s covers ~1,200 m in
    120 s, so "800 m error" could be excellent or useless depending on what a
    trivial method achieves.

    This is that trivial method -- assume the aircraft keeps doing exactly what
    it was doing. It uses the NOISY track, like the model, so neither gets an
    advantage. Returns (rmse_by_horizon, per-horizon straight-line distance
    actually travelled, for scale).
    """
    squared = np.zeros(len(dataset.horizons_s))
    travelled = np.zeros(len(dataset.horizons_s))
    stationary_squared = np.zeros(len(dataset.horizons_s))
    count = 0
    stride = max(1, int(round(1.0 / dataset.dt)))  # 1 s velocity baseline

    for i in indices:
        flight, start = dataset.index[i]
        stop = start + dataset.window_steps
        track = dataset.observed[flight, start:stop]
        valid = dataset.valid[flight, start:stop]
        finite = track[valid & np.isfinite(track).all(axis=1)]
        if len(finite) <= stride:
            continue
        velocity = (finite[-1] - finite[-1 - stride]) / (stride * dataset.dt)

        anchor = dataset.positions[flight, stop - 1]
        for h, horizon_steps in enumerate(dataset.horizon_steps):
            truth = dataset.positions[flight, stop - 1 + horizon_steps] - anchor
            predicted = velocity * horizon_steps * dataset.dt
            squared[h] += float(np.sum((predicted - truth) ** 2))
            stationary_squared[h] += float(np.sum(truth ** 2))
            travelled[h] += float(np.linalg.norm(truth))
        count += 1

    rmse = {f"{int(h)}s": float(np.sqrt(squared[i] / max(count, 1)))
            for i, h in enumerate(dataset.horizons_s)}
    mean_travelled = {f"{int(h)}s": float(travelled[i] / max(count, 1))
                      for i, h in enumerate(dataset.horizons_s)}
    # The even more trivial predictor: "it stays put", i.e. zero displacement.
    # Its RMSE is sqrt(mean(||truth||^2)), which is the right scale reference --
    # mean distance travelled is a mean of norms and is NOT comparable to an
    # RMSE. If a model cannot beat "stays put", it has learned nothing useful
    # about motion, and that has to be visible rather than inferred.
    stationary = {f"{int(h)}s": float(np.sqrt(stationary_squared[i] / max(count, 1)))
                  for i, h in enumerate(dataset.horizons_s)}
    return rmse, mean_travelled, stationary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="weights/bice.pt")
    parser.add_argument("--ood", nargs="*", default=[
        "data/sim/bice/ood_noise", "data/sim/bice/ood_variability",
        "data/sim/bice/ood_geometry", "data/sim/bice/ood_all"])
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--out", default="docs/bice_eval.json")
    args = parser.parse_args()

    torch.set_num_threads(args.num_threads)
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"ERROR: {checkpoint_path} not found -- run scripts/train_bice.py")
        return 1
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    model = BICEModel(**checkpoint["hyperparameters"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    horizons = tuple(checkpoint["horizons_s"])
    dataset = BICEWindowDataset(checkpoint["data"],
                                window_steps=checkpoint["window_steps"],
                                stride_steps=checkpoint["stride_steps"],
                                horizons_s=horizons)
    flights = dataset.window_flights()
    splits = {k: np.array(v) for k, v in checkpoint["splits"].items()}
    windows = {name: np.flatnonzero(np.isin(flights, ids)).tolist()
               for name, ids in splits.items()}

    print(f"*** {SIMULATION_NOTICE} ***")
    print("*** GROUND RULE 12: BICE accuracy is never reported standalone ***\n")

    # --- fit the trivial baseline on the SAME training windows -----------
    train_features = baseline_features(dataset, windows["train"])
    train_labels = dataset.window_labels()[windows["train"]]
    x_train, mean, std = standardize(train_features)
    baseline = SoftmaxRegression(n_classes=len(INTENT_CLASSES), epochs=3000,
                                 seed=0).fit(x_train, train_labels)

    def score_baseline(target_dataset, indices):
        features = baseline_features(target_dataset, indices)
        scaled, _, _ = standardize(features, mean, std)
        truth = target_dataset.window_labels()[indices]
        return classification_report(truth.tolist(),
                                     baseline.predict(scaled).tolist(),
                                     INTENT_CLASSES)

    # --- in-distribution test split --------------------------------------
    started = time.perf_counter()
    bice_pred, bice_truth, rmse = bice_predict(model, dataset, windows["test"])
    bice_report = classification_report(bice_truth.tolist(), bice_pred.tolist(),
                                        INTENT_CLASSES)
    baseline_report = score_baseline(dataset, windows["test"])
    inference_s = time.perf_counter() - started

    bice_acc = bice_report["accuracy"]
    base_acc = baseline_report["accuracy"]
    print("--- in-distribution (held-out test flights) ---")
    print(f"  BICE: {bice_acc:.4f}, trivial baseline: {base_acc:.4f}, "
          f"lift: {bice_acc - base_acc:+.4f} points")
    print(f"  ({len(windows['test'])} windows from {len(splits['test'])} flights)")
    cv_rmse, travelled, stationary_rmse = constant_velocity_baseline(
        dataset, windows["test"])
    print("\n  trajectory prediction (a DIFFERENT task -- NOT subject to the "
          "zero-headroom finding):")
    print(f"    {'horizon':>8} {'BICE':>10} {'const-vel':>10} {'stays put':>11} "
          f"{'beats both?':>12}")
    for horizon in rmse:
        beats = ("yes" if rmse[horizon] < min(cv_rmse[horizon],
                                              stationary_rmse[horizon]) else "NO")
        print(f"    {'+' + horizon:>8} {rmse[horizon]:>9.1f}m "
              f"{cv_rmse[horizon]:>9.1f}m {stationary_rmse[horizon]:>10.1f}m "
              f"{beats:>12}")

    # --- distribution shift ----------------------------------------------
    print("\n--- under distribution shift (the actual research question) ---")
    print(f"  {'shift':<14} {'BICE':>8} {'baseline':>9} {'lift':>8}  "
          f"{'BICE drop':>10} {'base drop':>10}")
    print("  " + "-" * 66)
    ood_results = {}
    for path in args.ood:
        root = Path(path)
        if not (root / "trajectories.npz").exists():
            print(f"  {root.name}: MISSING, skipped")
            continue
        shifted = BICEWindowDataset(root, window_steps=checkpoint["window_steps"],
                                    stride_steps=checkpoint["stride_steps"],
                                    horizons_s=horizons)
        indices = list(range(len(shifted)))
        pred, truth, shifted_rmse = bice_predict(model, shifted, indices)
        shifted_bice = classification_report(truth.tolist(), pred.tolist(),
                                             INTENT_CLASSES)
        shifted_base = score_baseline(shifted, indices)

        name = root.name.replace("ood_", "")
        ood_results[name] = {
            "dataset": str(root),
            "bice_accuracy": shifted_bice["accuracy"],
            "baseline_accuracy": shifted_base["accuracy"],
            "lift": shifted_bice["accuracy"] - shifted_base["accuracy"],
            "bice_drop_from_in_distribution": bice_acc - shifted_bice["accuracy"],
            "baseline_drop_from_in_distribution": base_acc - shifted_base["accuracy"],
            "bice_macro_f1": shifted_bice["macro"]["f1"],
            "baseline_macro_f1": shifted_base["macro"]["f1"],
            "bice_trajectory_rmse_m": shifted_rmse,
            "n_windows": len(indices),
        }
        r = ood_results[name]
        print(f"  {name:<14} {r['bice_accuracy']:>8.4f} {r['baseline_accuracy']:>9.4f} "
              f"{r['lift']:>+8.4f}  {r['bice_drop_from_in_distribution']:>+10.4f} "
              f"{r['baseline_drop_from_in_distribution']:>+10.4f}")

    # --- the verdict, stated for us --------------------------------------
    if ood_results:
        mean_bice_drop = float(np.mean([r["bice_drop_from_in_distribution"]
                                        for r in ood_results.values()]))
        mean_base_drop = float(np.mean([r["baseline_drop_from_in_distribution"]
                                        for r in ood_results.values()]))
        advantage = mean_base_drop - mean_bice_drop
        if advantage > 0.05:
            verdict = (
                f"Temporal structure IS more robust: averaged over the shifts, "
                f"BICE degrades {mean_bice_drop:.4f} against the baseline's "
                f"{mean_base_drop:.4f}, an advantage of {advantage:.4f} points. "
                f"Note the absolute levels though -- BOTH degrade heavily, so "
                f"this is a relative advantage under shift, not robustness."
            )
        elif advantage < -0.05:
            verdict = (
                f"Temporal structure is LESS robust here: BICE degrades "
                f"{mean_bice_drop:.4f} against the baseline's {mean_base_drop:.4f}. "
                f"The sequence model buys nothing under shift and costs "
                f"robustness. Reported as measured."
            )
        else:
            verdict = (
                f"NO measurable robustness advantage either way: BICE degrades "
                f"{mean_bice_drop:.4f}, the baseline {mean_base_drop:.4f}, a "
                f"difference of {advantage:+.4f} points. Temporal structure "
                f"provides no benefit over summary statistics on this data, "
                f"in-distribution or under shift."
            )
        print(f"\nVERDICT: {verdict}")
    else:
        mean_bice_drop = mean_base_drop = advantage = float("nan")
        verdict = "No OOD datasets available."

    payload = {
        "validation_status": SIMULATION_NOTICE,
        "reporting_rule": (
            "GROUND RULE 12: quote BICE accuracy ONLY with the trivial baseline "
            "and the lift. The lift is the result; the accuracy is not."
        ),
        "research_question": (
            "The baseline scores 1.0000 in-distribution, so BICE cannot beat it "
            "there. The question is whether temporal structure survives "
            "distribution shift better than per-flight summary statistics."
        ),
        "checkpoint": str(checkpoint_path),
        "model_parameters": model.count_parameters(),
        "in_distribution": {
            "bice_accuracy": bice_acc,
            "baseline_accuracy": base_acc,
            "lift": bice_acc - base_acc,
            "bice_macro_f1": bice_report["macro"]["f1"],
            "baseline_macro_f1": baseline_report["macro"]["f1"],
            "bice_per_class": bice_report["per_class"],
            "bice_confusion_matrix": bice_report["confusion_matrix"],
            "n_test_windows": len(windows["test"]),
            "n_test_flights": len(splits["test"]),
            "trajectory_rmse_m": rmse,
            "trajectory_constant_velocity_rmse_m": cv_rmse,
            "trajectory_stationary_rmse_m": stationary_rmse,
            "trajectory_beats_both_baselines": {
                k: bool(rmse[k] < min(cv_rmse[k], stationary_rmse[k])) for k in rmse},
            "trajectory_improvement_over_constant_velocity_m": {
                k: cv_rmse[k] - rmse[k] for k in rmse},
            "mean_distance_actually_travelled_m": travelled,
            "trajectory_note": (
                "RMSE in metres is meaningless alone -- ground rule 12's logic "
                "applies here too. Read it against BOTH trivial predictors: "
                "constant velocity (it keeps doing what it was doing) and "
                "stationary (it stays put). Note mean_distance_actually_"
                "travelled_m is a mean of norms and is NOT comparable to an "
                "RMSE; the stationary RMSE is the correct scale reference."
            ),
        },
        "out_of_distribution": ood_results,
        "mean_bice_drop": mean_bice_drop,
        "mean_baseline_drop": mean_base_drop,
        "robustness_advantage_points": advantage,
        "verdict": verdict,
        "inference_wall_clock_s": round(inference_s, 1),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
