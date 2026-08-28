#!/usr/bin/env python3
"""Train the acoustic CNN on prepared DADS windows (Layer 2).

Run `scripts/fetch_dads.py` then `scripts/prepare_acoustic.py` first.

Splits are grouped by **row group**, never by clip. DADS carries no source
recording id, and clips adjacent in the file are very likely segments of one
recording, so a per-clip split would leak near-duplicates into test. This is
a heuristic and is reported as one.

Model selection uses validation **macro F1**, and the best state is written
to disk the moment it improves -- Phase 1's first run held it in memory until
the final epoch and a late crash would have cost the whole run.

Usage:
    python scripts/train_acoustic.py
    python scripts/train_acoustic.py --epochs 25 --lr 1e-4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.acoustic.dataset import (  # noqa: E402
    MANIFEST_NAME,
    AcousticWindowDataset,
    split_groups,
)
from src.acoustic.model import AcousticCNN  # noqa: E402
from src.common.config import load_config  # noqa: E402
from src.common.metrics import classification_report, format_report  # noqa: E402
from src.common.training import (  # noqa: E402
    CLASS_WEIGHT_MODES,
    class_weights_for,
    resolve_weight_mode,
    save_checkpoint,
)


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, classes: list[str]) -> dict:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    for specs, targets in loader:
        y_pred.extend(model(specs).argmax(dim=-1).tolist())
        y_true.extend(targets.tolist())
    return classification_report(y_true, y_pred, classes)


def main() -> int:
    cfg = load_config()
    acoustic = cfg.acoustic
    ds_cfg, mel, train_cfg = acoustic.dataset, acoustic.log_mel, acoustic.train

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(Path(ds_cfg.processed_dir) / MANIFEST_NAME))
    parser.add_argument("--epochs", type=int, default=train_cfg.epochs)
    parser.add_argument("--batch-size", type=int, default=train_cfg.batch_size)
    parser.add_argument("--lr", type=float, default=train_cfg.lr)
    parser.add_argument("--lr-schedule", default=train_cfg.lr_schedule, choices=["none", "cosine"])
    parser.add_argument("--lr-min", type=float, default=train_cfg.lr_min)
    parser.add_argument("--weight-decay", type=float, default=train_cfg.weight_decay)
    parser.add_argument("--num-workers", type=int, default=train_cfg.num_workers)
    parser.add_argument("--class-weighting", default=None, choices=list(CLASS_WEIGHT_MODES))
    parser.add_argument("--val-fraction", type=float, default=ds_cfg.val_fraction)
    parser.add_argument("--test-fraction", type=float, default=ds_cfg.test_fraction)
    parser.add_argument("--seed", type=int, default=ds_cfg.seed)
    parser.add_argument("--out", default=acoustic.weights_path)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--num-threads", type=int, default=None)
    args = parser.parse_args()

    if args.num_threads:
        torch.set_num_threads(args.num_threads)
    torch.manual_seed(args.seed)

    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text())
    classes = list(manifest["classes"])
    group_ids = manifest["group_ids"]
    with np.load(manifest_path.parent / "windows.npz", mmap_mode="r") as data:
        labels = data["labels"].tolist()

    splits = split_groups(group_ids, labels, args.val_fraction, args.test_fraction, args.seed)

    def build(name: str) -> AcousticWindowDataset:
        return AcousticWindowDataset(
            manifest_path,
            sample_rate=acoustic.sample_rate_hz,
            n_fft=mel.n_fft,
            hop_length=mel.hop_length,
            n_mels=mel.n_mels,
            stft_window=mel.window,
            group_ids=splits[name],
        )

    datasets = {name: build(name) for name in ("train", "val", "test") if splits[name]}
    print(f"Task: binary presence   classes: {classes}")
    for name, dataset in datasets.items():
        print(f"  {name:5}: {len(splits[name]):2d} groups, {len(dataset):5d} windows  "
              f"{dataset.label_counts()}")

    loaders = {
        name: DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=(name == "train"),
            num_workers=args.num_workers,
            drop_last=False,
        )
        for name, dataset in datasets.items()
    }

    model = AcousticCNN(
        num_classes=len(classes),
        in_channels=1,
        conv_filters=list(acoustic.model.conv_filters),
        kernel_size=acoustic.model.kernel_size,
        dropout=acoustic.model.dropout,
    )
    print(f"Model: {model.num_parameters():,} trainable parameters")

    weight_mode = args.class_weighting or resolve_weight_mode(train_cfg.class_weighting)
    weights = class_weights_for(datasets["train"].label_counts(), classes, weight_mode)
    if weights is None:
        print(f"Class weighting: {weight_mode}")
    else:
        shown = "  ".join(f"{c}={w:.3f}" for c, w in zip(classes, weights.tolist()))
        print(f"Class weighting: {weight_mode}  ({shown})")

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = None
    if args.lr_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=args.lr_min
        )
        print(f"LR schedule: cosine {args.lr:g} -> {args.lr_min:g} over {args.epochs} epochs")

    mlflow = mlflow_run = None
    if not args.no_mlflow:
        try:
            import mlflow as mlflow_module

            from src.common.tracking import configure_mlflow

            configure_mlflow(cfg)
            mlflow = mlflow_module
            mlflow_run = mlflow.start_run(run_name=args.run_name or "acoustic_binary")
            mlflow.log_params({
                "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
                "lr_schedule": args.lr_schedule, "class_weighting": weight_mode,
                "seed": args.seed, "n_mels": mel.n_mels, "n_fft": mel.n_fft,
                "hop_length": mel.hop_length, "window_samples": manifest["window_samples"],
                "train_windows": len(datasets["train"]),
                "model_parameters": model.num_parameters(),
                "windows_per_clip": manifest.get("windows_per_clip"),
            })
        except Exception as exc:  # tracking must never take training down
            print(f"WARNING: MLflow logging disabled ({type(exc).__name__}: {exc})")
            mlflow = None

    def checkpoint_payload(state_dict, best_epoch, history, test_report, seconds, complete):
        return {
            "state_dict": state_dict,
            "hyperparameters": model.hyperparameters(),
            "classes": classes,
            "task": "binary_presence",
            "log_mel": {
                "sample_rate": acoustic.sample_rate_hz,
                "n_fft": mel.n_fft,
                "hop_length": mel.hop_length,
                "n_mels": mel.n_mels,
                "window": mel.window,
                "window_samples": manifest["window_samples"],
            },
            "splits": splits,
            "manifest": str(manifest_path.resolve()),
            "source_raw_dir": manifest.get("source_raw_dir", "unknown"),
            "best_epoch": best_epoch,
            "history": history,
            "test_report": test_report,
            "train_seconds": seconds,
            "training_complete": complete,
            "class_weighting": weight_mode,
            "lr": args.lr,
            "lr_schedule": args.lr_schedule,
            "grouping": manifest.get("grouping"),
        }

    best_f1, best_state, best_epoch = -1.0, None, -1
    history: list[dict] = []
    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, correct, seen = 0.0, 0, 0
        for specs, targets in loaders["train"]:
            optimizer.zero_grad()
            logits = model(specs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * targets.size(0)
            correct += int((logits.argmax(dim=-1) == targets).sum())
            seen += targets.size(0)

        record = {
            "epoch": epoch,
            "train_loss": total_loss / max(seen, 1),
            "train_accuracy": correct / max(seen, 1),
            "lr": optimizer.param_groups[0]["lr"],
        }
        selection = record["train_accuracy"]
        if "val" in loaders:
            report = evaluate(model, loaders["val"], classes)
            record["val_accuracy"] = report["accuracy"]
            record["val_macro_f1"] = report["macro"]["f1"]
            record["val_balanced_accuracy"] = report["balanced_accuracy"]
            selection = report["macro"]["f1"]
        history.append(record)

        if selection > best_f1:
            best_f1, best_epoch = selection, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            save_checkpoint(
                args.out,
                checkpoint_payload(best_state, best_epoch, history, None,
                                   time.perf_counter() - started, complete=False),
            )

        message = (f"epoch {epoch:3d}/{args.epochs}  loss {record['train_loss']:.4f}  "
                   f"train_acc {record['train_accuracy']:.4f}")
        if "val_macro_f1" in record:
            message += (f"  val_acc {record['val_accuracy']:.4f}"
                        f"  val_macro_f1 {record['val_macro_f1']:.4f}")
        print(message, flush=True)

        if mlflow is not None:
            mlflow.log_metrics({k: v for k, v in record.items() if k != "epoch"}, step=epoch)
        if scheduler is not None:
            scheduler.step()

    train_seconds = time.perf_counter() - started
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"\nBest epoch: {best_epoch} (val macro F1 {best_f1:.4f}) in {train_seconds:.1f}s")

    test_report = None
    if "test" in loaders:
        test_report = evaluate(model, loaders["test"], classes)
        print("\nHeld-out test split (grouped by row group):")
        print(format_report(test_report))
        if mlflow is not None:
            mlflow.log_metrics({
                "test_accuracy": test_report["accuracy"],
                "test_macro_f1": test_report["macro"]["f1"],
                "test_balanced_accuracy": test_report["balanced_accuracy"],
            })

    save_checkpoint(
        args.out,
        checkpoint_payload(model.state_dict(), best_epoch, history, test_report,
                           train_seconds, complete=True),
    )
    print(f"\nSaved checkpoint -> {args.out}")
    if mlflow_run is not None and mlflow is not None:
        mlflow.end_run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
