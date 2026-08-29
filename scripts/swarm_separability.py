#!/usr/bin/env python3
"""How trivially separable are the swarm archetypes? Ask BEFORE training a GNN.

# ⚠️ SIMULATION DATA -- not field validated

Phase 5 and Phase 6 both hinged on this question, so Phase 7 asks it first. An
11-feature multinomial logistic regression on cheap swarm summary statistics is
fit to the generated scenarios, and its accuracy is the number every GNN-SIM
figure must be quoted against -- the ground rule 12 pattern extended to this
module.

Optionally tests robustness to a generator-parameter shift with `--ood-data`,
the same check Phase 5 introduced.

Usage:
    python scripts/swarm_separability.py
    python scripts/swarm_separability.py --ood-data data/sim/swarms/ood_jitter
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.baseline import SoftmaxRegression, standardize, stratified_split  # noqa: E402
from src.common.metrics import classification_report, format_report  # noqa: E402
from src.gnnsim.features import FEATURE_NAMES, feature_matrix  # noqa: E402
from src.gnnsim.swarm import SIMULATION_NOTICE, SWARM_CLASSES  # noqa: E402


def load(root: Path):
    manifest = json.loads((root / "manifest.json").read_text())
    with np.load(root / "swarms.npz") as data:
        return manifest, data["observed"], data["valid"], data["labels"]


def features_for(root: Path):
    manifest, observed, valid, labels = load(root)
    dt = 1.0 / manifest["scenario"]["sample_rate_hz"]
    return (feature_matrix(observed, valid, dt,
                           manifest["scenario"]["protected_radius_m"],
                           manifest["edge_radius_m"]),
            labels, manifest)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/sim/swarms/train")
    parser.add_argument("--ood-data", default=None)
    parser.add_argument("--test-fraction", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="docs/swarm_separability.json")
    args = parser.parse_args()

    root = Path(args.data)
    if not (root / "swarms.npz").exists():
        print(f"ERROR: {root} not found -- run scripts/generate_swarms.py first")
        return 1

    features, labels, manifest = features_for(root)
    train_idx, test_idx = stratified_split(labels, args.test_fraction, args.seed)
    x_train, mean, std = standardize(features[train_idx])
    x_test, _, _ = standardize(features[test_idx], mean, std)

    model = SoftmaxRegression(n_classes=len(SWARM_CLASSES), epochs=args.epochs,
                              seed=args.seed).fit(x_train, labels[train_idx])
    report = classification_report(labels[test_idx].tolist(),
                                   model.predict(x_test).tolist(), SWARM_CLASSES)

    single = {}
    for i, name in enumerate(FEATURE_NAMES):
        lone = SoftmaxRegression(n_classes=len(SWARM_CLASSES), epochs=800,
                                 seed=args.seed).fit(x_train[:, [i]],
                                                     labels[train_idx])
        single[name] = float(np.mean(lone.predict(x_test[:, [i]])
                                     == labels[test_idx]))

    print(f"*** {SIMULATION_NOTICE} ***\n")
    print(f"{len(labels)} scenarios, {len(train_idx)} train / {len(test_idx)} test")
    print(f"features ({len(FEATURE_NAMES)}): {', '.join(FEATURE_NAMES)}\n")
    print(format_report(report))
    print(f"\nsingle-feature accuracy (chance = {1/len(SWARM_CLASSES):.3f}):")
    for name, accuracy in sorted(single.items(), key=lambda kv: -kv[1]):
        print(f"  {name:28} {accuracy:.4f}")

    accuracy = report["accuracy"]
    ood = None
    if args.ood_data:
        ood_features, ood_labels, ood_manifest = features_for(Path(args.ood_data))
        ood_x, _, _ = standardize(ood_features, mean, std)
        ood_report = classification_report(ood_labels.tolist(),
                                           model.predict(ood_x).tolist(),
                                           SWARM_CLASSES)
        ood = {
            "ood_dataset": args.ood_data,
            "in_distribution_accuracy": accuracy,
            "ood_accuracy": ood_report["accuracy"],
            "accuracy_drop": accuracy - ood_report["accuracy"],
            "ood_generator_settings": {
                "scenario": ood_manifest["scenario"],
                "swarm_config": ood_manifest["swarm_config"],
                "observation_model": ood_manifest["observation_model"],
            },
        }
        print(f"\n--- out-of-distribution ---")
        print(f"  in-dist {accuracy:.4f} -> OOD {ood_report['accuracy']:.4f} "
              f"(drop {ood['accuracy_drop']:+.4f})")

    verdict = (
        "ARCHETYPES ARE TRIVIALLY SEPARABLE. A graph network on this data is "
        "mostly re-deriving these 11 features. Any GNN-SIM accuracy MUST be "
        "quoted beside this number."
        if accuracy >= 0.90 else
        "Archetypes are NOT trivially separable at this level -- a learned "
        "model has real room to contribute. Still quote this baseline beside it."
    )
    print(f"\nBASELINE ACCURACY: {accuracy:.4f}\n{verdict}")

    payload = {
        "validation_status": SIMULATION_NOTICE,
        "archetype_caveat": manifest["archetype_caveat"],
        "purpose": "trivial-baseline separability of the swarm coordination "
                   "archetypes, measured BEFORE any GNN is trained",
        "classes": SWARM_CLASSES,
        "features": FEATURE_NAMES,
        "n_scenarios": int(len(labels)),
        "baseline_accuracy": accuracy,
        "baseline_macro_f1": report["macro"]["f1"],
        "per_class": report["per_class"],
        "confusion_matrix": report["confusion_matrix"],
        "single_feature_accuracy": single,
        "chance_accuracy": 1.0 / len(SWARM_CLASSES),
        "out_of_distribution": ood,
        "verdict": verdict,
        "reporting_rule": (
            "Any GNN-SIM accuracy on this dataset must be reported next to this "
            "baseline and the lift between them, per ground rule 12's pattern."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
