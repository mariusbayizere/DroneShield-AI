#!/usr/bin/env python3
"""Train BICE (BiLSTM + temporal attention) on simulated trajectories.

# ⚠️ SIMULATION DATA -- not field validated
# ⚠️ GROUND RULE 12: BICE accuracy is NEVER reported standalone. Every figure
#    must carry the trivial baseline and the lift beside it.

Phase 5 measured a trivial 8-feature baseline at **1.0000** on this data, so
BICE cannot beat it in-distribution -- that is the ceiling. This trains the
model anyway, because the question worth asking is whether temporal structure
buys ROBUSTNESS that per-flight summary statistics do not. `eval_bice.py`
answers it by running both under the same distribution shifts.

Windows are split **by flight, never by window**: several 30 s windows come
from one 240 s flight and share its aircraft, drift signature and behaviour
parameters.

Usage:
    python scripts/train_bice.py
    python scripts/train_bice.py --epochs 20 --batch-size 32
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

from src.bice.dataset import BICEWindowDataset, split_flights  # noqa: E402
from src.bice.model import BICEModel, joint_loss  # noqa: E402
from src.common.config import load_config  # noqa: E402
from src.common.metrics import classification_report, format_report  # noqa: E402
from src.common.training import save_checkpoint  # noqa: E402
from src.sim.patterns import INTENT_CLASSES  # noqa: E402


@torch.inference_mode()
def evaluate(model, loader, horizons_s) -> dict:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    squared = np.zeros(len(horizons_s))
    count = 0
    for sequences, labels, targets in loader:
        logits, displacement, _ = model(sequences)
        y_pred.extend(logits.argmax(dim=-1).tolist())
        y_true.extend(labels.tolist())
        error = (displacement - targets).numpy()
        squared += np.sum(np.sum(error ** 2, axis=2), axis=0)
        count += len(sequences)
    report = classification_report(y_true, y_pred, INTENT_CLASSES)
    report["trajectory_rmse_m"] = {
        f"{int(h)}s": float(np.sqrt(squared[i] / max(count, 1)))
        for i, h in enumerate(horizons_s)
    }
    return report


def main() -> int:
    cfg = load_config()
    bice = cfg.bice
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/sim/bice/train")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--stride-steps", type=int, default=int(bice.window_steps))
    parser.add_argument("--lambda-traj", type=float, default=float(bice.lambda_traj))
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="weights/bice.pt")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.num_threads)
    horizons = tuple(float(h) for h in bice.horizons_s)

    full = BICEWindowDataset(args.data, window_steps=int(bice.window_steps),
                             stride_steps=args.stride_steps, horizons_s=horizons)
    splits = split_flights(len(full.labels), full.labels, seed=args.seed)
    flights = full.window_flights()
    subsets = {name: Subset(full, np.flatnonzero(np.isin(flights, ids)).tolist())
               for name, ids in splits.items()}

    print("*** SIMULATION DATA - not field validated ***")
    print("*** GROUND RULE 12: never report BICE accuracy without the trivial "
          "baseline and the lift ***\n")
    print(f"classes  : {INTENT_CLASSES}")
    print(f"flights  : train {len(splits['train'])} / val {len(splits['val'])} "
          f"/ test {len(splits['test'])}  (split BY FLIGHT)")
    for name, subset in subsets.items():
        print(f"  {name:5}: {len(subset):5d} windows")

    loaders = {name: DataLoader(subset, batch_size=args.batch_size,
                                shuffle=(name == "train"))
               for name, subset in subsets.items()}

    model = BICEModel(input_size=10, hidden_size=int(bice.hidden_size),
                      num_layers=int(bice.num_layers),
                      num_classes=len(INTENT_CLASSES),
                      attention_heads=int(bice.attention_heads),
                      n_horizons=len(horizons))
    print(f"\nBICE: {model.count_parameters():,} parameters "
          f"(BiLSTM {bice.hidden_size}x{bice.num_layers} bidirectional, "
          f"{bice.attention_heads}-head attention)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    history = []
    best_f1 = -1.0
    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_start = time.perf_counter()
        totals = {"loss": 0.0, "classification_loss": 0.0, "trajectory_loss": 0.0}
        batches = 0
        for sequences, labels, targets in loaders["train"]:
            optimizer.zero_grad()
            logits, displacement, _ = model(sequences)
            loss, parts = joint_loss(logits, displacement, labels, targets,
                                     lambda_traj=args.lambda_traj)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            for k in totals:
                totals[k] += parts[k]
            batches += 1

        val = evaluate(model, loaders["val"], horizons)
        row = {
            "epoch": epoch,
            **{k: v / max(batches, 1) for k, v in totals.items()},
            "val_accuracy": val["accuracy"],
            "val_macro_f1": val["macro"]["f1"],
            "val_trajectory_rmse_m": val["trajectory_rmse_m"],
            "seconds": round(time.perf_counter() - epoch_start, 1),
        }
        history.append(row)
        print(f"epoch {epoch:2d}/{args.epochs}  loss {row['loss']:.4f} "
              f"(cls {row['classification_loss']:.4f} traj {row['trajectory_loss']:.4f})  "
              f"val acc {row['val_accuracy']:.4f} F1 {row['val_macro_f1']:.4f}  "
              f"RMSE {val['trajectory_rmse_m']['120s']:.1f} m @120s  "
              f"[{row['seconds']:.0f}s]", flush=True)

        if val["macro"]["f1"] > best_f1:
            best_f1 = val["macro"]["f1"]
            save_checkpoint(
                Path(args.out),
                {
                    "state_dict": model.state_dict(),
                    "hyperparameters": {
                        "input_size": 10, "hidden_size": int(bice.hidden_size),
                        "num_layers": int(bice.num_layers),
                        "num_classes": len(INTENT_CLASSES),
                        "attention_heads": int(bice.attention_heads),
                        "n_horizons": len(horizons),
                    },
                    "classes": INTENT_CLASSES,
                    "horizons_s": list(horizons),
                    "window_steps": int(bice.window_steps),
                    "stride_steps": args.stride_steps,
                    "data": args.data,
                    "splits": {k: v.tolist() for k, v in splits.items()},
                    "split_unit": "flight (never window)",
                    "history": history,
                    "best_epoch": epoch,
                    "validation_status": "SIMULATION DATA - not field validated",
                    "reporting_rule": (
                        "GROUND RULE 12: never quote BICE accuracy without the "
                        "trivial baseline and the lift beside it."
                    ),
                    "training_complete": False,
                },
            )

    elapsed = time.perf_counter() - started
    checkpoint = torch.load(args.out, map_location="cpu", weights_only=False)
    checkpoint["training_complete"] = True
    checkpoint["wall_clock_s"] = round(elapsed, 1)
    save_checkpoint(Path(args.out), checkpoint)

    model.load_state_dict(checkpoint["state_dict"])
    test = evaluate(model, loaders["test"], horizons)
    print(f"\n--- held-out test (best epoch {checkpoint['best_epoch']}) ---")
    print(format_report(test))
    print("\ntrajectory RMSE (metres):")
    for horizon, rmse in test["trajectory_rmse_m"].items():
        print(f"  +{horizon:>5}: {rmse:8.2f} m")
    print(f"\nTrained in {elapsed / 60:.1f} min -> {args.out}")
    print("\nRun scripts/eval_bice.py next -- it reports BICE against the trivial "
          "baseline on identical splits, and under distribution shift.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
