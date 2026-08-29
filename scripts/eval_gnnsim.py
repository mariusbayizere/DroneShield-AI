#!/usr/bin/env python3
"""GNN-SIM vs the trivial baseline, on identical splits and identical shifts.

# ⚠️ SIMULATION DATA -- not field validated (project rule 2)

A trivial 11-feature baseline already scores 0.9933 on this data, so GNN-SIM
has under a point of in-distribution headroom. The question worth asking is
Phase 6's: **do the graph and temporal structure survive a distribution shift
better than swarm-level summary statistics?** The baseline collapses the whole
scenario into 11 numbers; the GNN sees per-frame drone graphs.

Both are trained on the same scenarios and tested on the same shifted datasets.

Usage:
    python scripts/eval_gnnsim.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.baseline import SoftmaxRegression, standardize  # noqa: E402
from src.common.metrics import classification_report  # noqa: E402
from src.gnnsim.dataset import SwarmGraphDataset, collate_graphs  # noqa: E402
from src.gnnsim.features import feature_matrix  # noqa: E402
from src.gnnsim.model import GNNSIMModel  # noqa: E402
from src.gnnsim.swarm import SIMULATION_NOTICE, SWARM_CLASSES  # noqa: E402


def baseline_features(root: Path, ids: np.ndarray | None = None):
    manifest = json.loads((root / "manifest.json").read_text())
    with np.load(root / "swarms.npz") as data:
        observed, valid, labels = data["observed"], data["valid"], data["labels"]
    if ids is not None:
        observed, valid, labels = observed[ids], valid[ids], labels[ids]
    dt = 1.0 / manifest["scenario"]["sample_rate_hz"]
    features = feature_matrix(observed, valid, dt,
                              manifest["scenario"]["protected_radius_m"],
                              manifest["edge_radius_m"])
    return features, labels


@torch.inference_mode()
def gnn_predict(model, dataset, batch_size=8):
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate_graphs)
    predictions, truth = [], []
    for x, edge_index, edge_attr, labels in loader:
        logits = model(x, edge_index, edge_attr, len(labels), dataset.n_frames)
        predictions.extend(logits.argmax(dim=-1).tolist())
        truth.extend(labels.tolist())
    return np.array(predictions), np.array(truth)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="weights/gnnsim.pt")
    parser.add_argument("--ood", nargs="*", default=[
        "data/sim/swarms/ood_jitter", "data/sim/swarms/ood_noise",
        "data/sim/swarms/ood_geometry", "data/sim/swarms/ood_all"])
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--out", default="docs/gnnsim_eval.json")
    args = parser.parse_args()

    torch.set_num_threads(args.num_threads)
    path = Path(args.checkpoint)
    if not path.exists():
        print(f"ERROR: {path} not found -- run scripts/train_gnnsim.py")
        return 1
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = GNNSIMModel(**checkpoint["hyperparameters"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    root = Path(checkpoint["data"])
    train_ids = np.array(checkpoint["splits"]["train"])
    test_ids = np.array(checkpoint["splits"]["test"])

    print(f"*** {SIMULATION_NOTICE} ***")
    print("*** trivial 11-feature baseline = 0.9933; never quote GNN-SIM "
          "alone ***\n")

    # Trivial baseline fit on the SAME training scenarios.
    x_train, y_train = baseline_features(root, train_ids)
    x_train, mean, std = standardize(x_train)
    baseline = SoftmaxRegression(n_classes=len(SWARM_CLASSES), epochs=3000,
                                 seed=0).fit(x_train, y_train)

    def score_baseline(data_root, ids=None):
        features, labels = baseline_features(data_root, ids)
        scaled, _, _ = standardize(features, mean, std)
        return classification_report(labels.tolist(),
                                     baseline.predict(scaled).tolist(),
                                     SWARM_CLASSES)

    test_set = SwarmGraphDataset(root, checkpoint["frame_rate_hz"],
                                 scenario_ids=test_ids)
    predictions, truth = gnn_predict(model, test_set)
    gnn_report = classification_report(truth.tolist(), predictions.tolist(),
                                       SWARM_CLASSES)
    base_report = score_baseline(root, test_ids)
    gnn_acc, base_acc = gnn_report["accuracy"], base_report["accuracy"]

    print("--- in-distribution (held-out scenarios) ---")
    print(f"  GNN-SIM: {gnn_acc:.4f}, trivial baseline: {base_acc:.4f}, "
          f"lift: {gnn_acc - base_acc:+.4f} points  ({len(test_ids)} scenarios)")

    print("\n--- under distribution shift ---")
    print(f"  {'shift':<12} {'GNN-SIM':>9} {'baseline':>9} {'lift':>8}  "
          f"{'GNN drop':>9} {'base drop':>10}")
    print("  " + "-" * 62)
    ood_results = {}
    for shift_path in args.ood:
        shift_root = Path(shift_path)
        if not (shift_root / "swarms.npz").exists():
            print(f"  {shift_root.name}: MISSING, skipped")
            continue
        shifted = SwarmGraphDataset(shift_root, checkpoint["frame_rate_hz"])
        pred, tru = gnn_predict(model, shifted)
        shifted_gnn = classification_report(tru.tolist(), pred.tolist(),
                                            SWARM_CLASSES)
        shifted_base = score_baseline(shift_root)
        name = shift_root.name.replace("ood_", "")
        ood_results[name] = {
            "dataset": str(shift_root),
            "gnn_accuracy": shifted_gnn["accuracy"],
            "baseline_accuracy": shifted_base["accuracy"],
            "lift": shifted_gnn["accuracy"] - shifted_base["accuracy"],
            "gnn_drop_from_in_distribution": gnn_acc - shifted_gnn["accuracy"],
            "baseline_drop_from_in_distribution": base_acc - shifted_base["accuracy"],
            "n_scenarios": len(shifted),
        }
        r = ood_results[name]
        print(f"  {name:<12} {r['gnn_accuracy']:>9.4f} {r['baseline_accuracy']:>9.4f} "
              f"{r['lift']:>+8.4f}  {r['gnn_drop_from_in_distribution']:>+9.4f} "
              f"{r['baseline_drop_from_in_distribution']:>+10.4f}")

    if ood_results:
        gnn_drop = float(np.mean([r["gnn_drop_from_in_distribution"]
                                  for r in ood_results.values()]))
        base_drop = float(np.mean([r["baseline_drop_from_in_distribution"]
                                   for r in ood_results.values()]))
        advantage = base_drop - gnn_drop
        if advantage > 0.05:
            verdict = (f"Graph + temporal structure IS more robust: GNN-SIM "
                       f"degrades {gnn_drop:.4f} against the baseline's "
                       f"{base_drop:.4f}, advantage {advantage:.4f} points. "
                       f"Check the absolute levels too.")
        elif advantage < -0.05:
            verdict = (f"Graph + temporal structure is LESS robust: GNN-SIM "
                       f"degrades {gnn_drop:.4f} against the baseline's "
                       f"{base_drop:.4f}. It buys nothing under shift and costs "
                       f"robustness. Reported as measured.")
        else:
            verdict = (f"NO measurable robustness advantage: GNN-SIM degrades "
                       f"{gnn_drop:.4f}, baseline {base_drop:.4f}, difference "
                       f"{advantage:+.4f}. The graph representation provides no "
                       f"benefit over swarm summary statistics on this data.")
        print(f"\nVERDICT: {verdict}")
    else:
        gnn_drop = base_drop = advantage = float("nan")
        verdict = "No OOD datasets available."

    payload = {
        "validation_status": SIMULATION_NOTICE,
        "reporting_rule": ("Quote GNN-SIM accuracy ONLY beside the trivial "
                           "11-feature baseline and the lift between them."),
        "research_question": ("The baseline scores ~0.99 in-distribution, so "
                              "GNN-SIM has under a point of headroom. The "
                              "question is whether graph + temporal structure "
                              "survives distribution shift better than "
                              "swarm-level summary statistics."),
        "checkpoint": str(path),
        "model_parameters": model.count_parameters(),
        "in_distribution": {
            "gnn_accuracy": gnn_acc, "baseline_accuracy": base_acc,
            "lift": gnn_acc - base_acc,
            "gnn_macro_f1": gnn_report["macro"]["f1"],
            "baseline_macro_f1": base_report["macro"]["f1"],
            "gnn_per_class": gnn_report["per_class"],
            "gnn_confusion_matrix": gnn_report["confusion_matrix"],
            "n_test_scenarios": int(len(test_ids)),
        },
        "out_of_distribution": ood_results,
        "mean_gnn_drop": gnn_drop, "mean_baseline_drop": base_drop,
        "robustness_advantage_points": advantage,
        "verdict": verdict,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
