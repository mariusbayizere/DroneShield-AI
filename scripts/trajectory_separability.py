#!/usr/bin/env python3
"""How trivially separable are the intent archetypes? Ask before training.

# ⚠️ SIMULATION DATA -- not field validated

Phase 2 established that a headline number is uninterpretable until something
trivial has been run against it. This applies that discipline **before** the
model exists rather than after: it fits an 8-feature multinomial logistic
regression to the generated trajectories and reports what it scores.

Why that matters. The intent classes are archetypes someone wrote down, so a
classifier trained on them is learning to invert this generator. If eight
obvious geometric features already separate the classes near-perfectly, then
Phase 6's BICE accuracy is measuring generator separability, and any headline
BICE number MUST be quoted next to this one.

Usage:
    python scripts/trajectory_separability.py
    python scripts/trajectory_separability.py --data data/sim/trajectories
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
from src.sim.features import FEATURE_NAMES, feature_matrix  # noqa: E402
from src.sim.patterns import INTENT_CLASSES, SIMULATION_NOTICE  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/sim/trajectories")
    parser.add_argument("--test-fraction", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--out", default="docs/trajectory_separability.json")
    args = parser.parse_args()

    root = Path(args.data)
    if not (root / "trajectories.npz").exists():
        print(f"ERROR: {root}/trajectories.npz not found -- run "
              "scripts/generate_trajectories.py first")
        return 1

    manifest = json.loads((root / "manifest.json").read_text())
    dt = 1.0 / manifest["scenario"]["sample_rate_hz"]
    with np.load(root / "trajectories.npz") as data:
        observed, valid, labels = data["observed"], data["valid"], data["labels"]

    features = feature_matrix(observed, valid, dt)
    train_idx, test_idx = stratified_split(labels, args.test_fraction, args.seed)
    x_train, mean, std = standardize(features[train_idx])
    x_test, _, _ = standardize(features[test_idx], mean, std)

    model = SoftmaxRegression(n_classes=len(INTENT_CLASSES), epochs=args.epochs,
                              seed=args.seed).fit(x_train, labels[train_idx])
    predictions = model.predict(x_test)
    report = classification_report(labels[test_idx].tolist(),
                                   predictions.tolist(), INTENT_CLASSES)

    # Single-feature probes: which lone number carries the most signal?
    single = {}
    for i, name in enumerate(FEATURE_NAMES):
        lone = SoftmaxRegression(n_classes=len(INTENT_CLASSES), epochs=800,
                                 seed=args.seed).fit(
            x_train[:, [i]], labels[train_idx])
        single[name] = float(np.mean(
            lone.predict(x_test[:, [i]]) == labels[test_idx]))

    print(f"*** {SIMULATION_NOTICE} ***\n")
    print(f"{len(labels)} trajectories, {len(train_idx)} train / {len(test_idx)} test")
    print(f"features ({len(FEATURE_NAMES)}): {', '.join(FEATURE_NAMES)}\n")
    print(format_report(report))
    print("\nsingle-feature accuracy (chance = "
          f"{1.0 / len(INTENT_CLASSES):.3f}):")
    for name, accuracy in sorted(single.items(), key=lambda kv: -kv[1]):
        print(f"  {name:32} {accuracy:.4f}")

    accuracy = report["accuracy"]
    verdict = (
        "ARCHETYPES ARE TRIVIALLY SEPARABLE. A learned model on this data is "
        "mostly re-deriving these eight features. Any Phase 6 BICE accuracy "
        "MUST be quoted beside this number."
        if accuracy >= 0.90 else
        "Archetypes are not trivially separable at this level; a learned model "
        "has real room to contribute. Still quote this baseline beside it."
    )
    print(f"\nBASELINE ACCURACY: {accuracy:.4f}\n{verdict}")

    payload = {
        "validation_status": SIMULATION_NOTICE,
        "purpose": "trivial-baseline separability of the intent archetypes, "
                   "measured BEFORE any model is trained on them",
        "archetype_caveat": manifest["archetype_caveat"],
        "classes": INTENT_CLASSES,
        "features": FEATURE_NAMES,
        "n_trajectories": int(len(labels)),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "baseline_accuracy": accuracy,
        "baseline_macro_f1": report["macro"]["f1"],
        "per_class": report["per_class"],
        "confusion_matrix": report["confusion_matrix"],
        "single_feature_accuracy": single,
        "chance_accuracy": 1.0 / len(INTENT_CLASSES),
        "verdict": verdict,
        "reporting_rule": (
            "Any Phase 6 BICE accuracy on this dataset must be reported next to "
            "this baseline. The gap between them is BICE's real contribution; "
            "the absolute number is not."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
