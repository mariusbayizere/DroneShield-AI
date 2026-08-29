#!/usr/bin/env python3
"""Train GNN-SIM (GAT + LSTM) on simulated swarm scenarios.

# ⚠️ SIMULATION DATA -- not field validated (project rule 2)
# ⚠️ A trivial 11-feature baseline already scores 0.9933 on this data.
#    GNN-SIM accuracy must ALWAYS be quoted beside it, with the lift.

Usage:
    python scripts/train_gnnsim.py
    python scripts/train_gnnsim.py --epochs 12 --batch-size 8
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.baseline import stratified_split  # noqa: E402
from src.common.config import load_config  # noqa: E402
from src.common.metrics import classification_report, format_report  # noqa: E402
from src.common.training import save_checkpoint  # noqa: E402
from src.gnnsim.dataset import SwarmGraphDataset, collate_graphs  # noqa: E402
from src.gnnsim.model import GNNSIMModel  # noqa: E402
from src.gnnsim.swarm import SIMULATION_NOTICE, SWARM_CLASSES  # noqa: E402


@torch.inference_mode()
def evaluate(model, loader, n_frames) -> dict:
    model.eval()
    y_true, y_pred = [], []
    for x, edge_index, edge_attr, labels in loader:
        logits = model(x, edge_index, edge_attr, len(labels), n_frames)
        y_pred.extend(logits.argmax(dim=-1).tolist())
        y_true.extend(labels.tolist())
    return classification_report(y_true, y_pred, SWARM_CLASSES)


def main() -> int:
    cfg = load_config()
    gnn = cfg.gnnsim
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/sim/swarms/train")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--frame-rate-hz", type=float, default=1.0)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="weights/gnnsim.pt")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.num_threads)

    full = SwarmGraphDataset(args.data, frame_rate_hz=args.frame_rate_hz)
    splits = stratified_split(full.labels, test_fraction=0.2, seed=args.seed)
    train_ids, holdout = splits
    # Carve a validation set out of the training scenarios, still stratified.
    inner_train, val_ids = stratified_split(full.labels[train_ids],
                                            test_fraction=0.15, seed=args.seed)
    train_ids, val_ids = train_ids[inner_train], train_ids[val_ids]

    subsets = {
        "train": SwarmGraphDataset(args.data, args.frame_rate_hz,
                                   scenario_ids=train_ids),
        "val": SwarmGraphDataset(args.data, args.frame_rate_hz,
                                 scenario_ids=val_ids),
        "test": SwarmGraphDataset(args.data, args.frame_rate_hz,
                                  scenario_ids=holdout),
    }

    print(f"*** {SIMULATION_NOTICE} ***")
    print("*** trivial 11-feature baseline scores 0.9933 -- quote GNN-SIM "
          "against it, never alone ***\n")
    print(f"classes  : {SWARM_CLASSES}")
    for name, subset in subsets.items():
        print(f"  {name:5}: {len(subset):4d} scenarios")

    loaders = {name: DataLoader(subset, batch_size=args.batch_size,
                                shuffle=(name == "train"),
                                collate_fn=collate_graphs)
               for name, subset in subsets.items()}

    model = GNNSIMModel(input_dim=10, gat_layers=int(gnn.gat_layers),
                        gat_heads=int(gnn.gat_heads),
                        lstm_hidden=int(gnn.lstm_hidden_size),
                        num_classes=len(SWARM_CLASSES), n_drones=full.n_drones)
    print(f"\nGNN-SIM: {model.count_parameters():,} parameters "
          f"({gnn.gat_layers} GAT layers x {gnn.gat_heads} heads, "
          f"LSTM {gnn.lstm_hidden_size}, edge radius {gnn.edge_radius_m} m)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()
    history, best_f1 = [], -1.0
    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_start = time.perf_counter()
        total, batches = 0.0, 0
        for x, edge_index, edge_attr, labels in loaders["train"]:
            optimizer.zero_grad()
            logits = model(x, edge_index, edge_attr, len(labels), full.n_frames)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach())
            batches += 1

        val = evaluate(model, loaders["val"], full.n_frames)
        row = {"epoch": epoch, "loss": total / max(batches, 1),
               "val_accuracy": val["accuracy"], "val_macro_f1": val["macro"]["f1"],
               "seconds": round(time.perf_counter() - epoch_start, 1)}
        history.append(row)
        print(f"epoch {epoch:2d}/{args.epochs}  loss {row['loss']:.4f}  "
              f"val acc {row['val_accuracy']:.4f} F1 {row['val_macro_f1']:.4f}  "
              f"[{row['seconds']:.0f}s]", flush=True)

        if val["macro"]["f1"] > best_f1:
            best_f1 = val["macro"]["f1"]
            save_checkpoint(Path(args.out), {
                "state_dict": model.state_dict(),
                "hyperparameters": {
                    "input_dim": 10, "gat_layers": int(gnn.gat_layers),
                    "gat_heads": int(gnn.gat_heads),
                    "lstm_hidden": int(gnn.lstm_hidden_size),
                    "num_classes": len(SWARM_CLASSES), "n_drones": full.n_drones,
                },
                "classes": SWARM_CLASSES, "data": args.data,
                "frame_rate_hz": args.frame_rate_hz,
                "splits": {"train": train_ids.tolist(), "val": val_ids.tolist(),
                           "test": holdout.tolist()},
                "history": history, "best_epoch": epoch,
                "validation_status": SIMULATION_NOTICE,
                "reporting_rule": ("Quote GNN-SIM accuracy ONLY beside the "
                                   "trivial baseline and the lift."),
                "training_complete": False,
            })

    elapsed = time.perf_counter() - started
    checkpoint = torch.load(args.out, map_location="cpu", weights_only=False)
    checkpoint["training_complete"] = True
    checkpoint["wall_clock_s"] = round(elapsed, 1)
    save_checkpoint(Path(args.out), checkpoint)
    model.load_state_dict(checkpoint["state_dict"])

    test = evaluate(model, loaders["test"], full.n_frames)
    print(f"\n--- held-out test (best epoch {checkpoint['best_epoch']}) ---")
    print(format_report(test))
    print(f"\nTrained in {elapsed / 60:.1f} min -> {args.out}")
    print("\nRun scripts/eval_gnnsim.py next -- GNN-SIM against the trivial "
          "baseline on identical splits and under distribution shift.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
