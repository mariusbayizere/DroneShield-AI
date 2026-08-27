#!/usr/bin/env python3
"""Train the RF spectrogram CNN on prepared DroneRF windows.

Run `scripts/prepare_dronerf.py` first. Splits are grouped by *segment*, not
by window (see `src/rf/dataset.py:split_segments`) — windows cut from the same
0.25 s recording are near-duplicates, and splitting them randomly would leak
training data into validation/test and inflate every reported number.

Model selection uses validation **macro F1**, not accuracy: DroneRF is
imbalanced (Phantom is 21 of 227 segments) and accuracy would let the model
ignore the rare classes.

The checkpoint stores the exact split, class list, and STFT settings used, so
`scripts/eval_rf.py` re-evaluates the same held-out segments rather than
re-deriving a split and hoping it matches.

Usage:
    python scripts/train_rf.py
    python scripts/train_rf.py --task flight_mode --epochs 30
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

from src.common.config import load_config  # noqa: E402
from src.rf.dataset import MANIFEST_NAME, RFWindowDataset, split_segments  # noqa: E402
from src.rf.labels import label_for_bui, order_labels  # noqa: E402
from src.rf.metrics import classification_report, format_report  # noqa: E402
from src.rf.model import RFSpectrogramCNN  # noqa: E402


def build_datasets(manifest_path: Path, task: str, cfg, args):
    """Split segments and build the train/val/test datasets over one class list."""
    with open(manifest_path) as f:
        manifest = json.load(f)

    segment_ids = [entry["segment_id"] for entry in manifest["segments"]]
    labels = [label_for_bui(entry["bui"], task) for entry in manifest["segments"]]
    classes = order_labels(set(labels), task)
    if len(classes) < 2:
        raise SystemExit(
            f"only one class ({classes}) present under task '{task}' -- "
            "nothing to classify; prepare more of the dataset"
        )

    splits = split_segments(
        segment_ids, labels, args.val_fraction, args.test_fraction, args.seed
    )
    stft = manifest["stft"]
    datasets = {}
    for name, ids in splits.items():
        if not ids:
            print(f"WARNING: '{name}' split is empty")
            continue
        datasets[name] = RFWindowDataset(
            manifest_path,
            task=task,
            n_fft=stft["n_fft"],
            hop_length=stft["hop_length"],
            stft_window=stft.get("window", "hann"),
            segment_ids=ids,
            classes=classes,
        )
    return datasets, splits, classes, stft, manifest


CLASS_WEIGHT_MODES = ("none", "inverse", "sqrt")


def class_weights_for(
    dataset: RFWindowDataset, classes: list[str], mode: str = "inverse"
) -> torch.Tensor | None:
    """Class weights for the loss, normalized to mean 1.

    ``inverse`` is plain inverse-frequency. On DroneRF that gives Phantom
    (448 train windows) ~3.9x Bebop's (1,728) weight, which is strong enough
    that a small logit shift flips the rare classes wholesale -- the first
    real run oscillated between predicting almost-all-Bebop and almost-all-
    Phantom while train loss fell monotonically.

    ``sqrt`` takes the square root of the inverse frequency, which keeps the
    ordering (rare classes still count for more) but compresses the ratio to
    ~2.0x, trading some rare-class recall for a loss surface that does not
    swing the decision boundary every epoch.
    """
    if mode == "none":
        return None
    if mode not in CLASS_WEIGHT_MODES:
        raise ValueError(f"class weighting mode must be one of {CLASS_WEIGHT_MODES}, got {mode!r}")
    counts = dataset.label_counts()
    freq = np.array([max(counts.get(name, 0), 1) for name in classes], dtype=np.float64)
    weights = freq.sum() / (len(classes) * freq)
    if mode == "sqrt":
        weights = np.sqrt(weights)
    return torch.tensor(weights / weights.mean(), dtype=torch.float32)


def resolve_weight_mode(configured) -> str:
    """Accept the legacy boolean config as well as the named modes."""
    if isinstance(configured, bool):
        return "inverse" if configured else "none"
    return str(configured)


def save_checkpoint(path: Path, payload: dict) -> None:
    """Write a checkpoint atomically.

    Training runs for hours on the CPU target, so a crash or an unclean
    shutdown mid-write must not leave a truncated .pt behind that later loads
    as garbage -- write to a sibling temp file and rename, which is atomic on
    the same filesystem.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, classes: list[str]) -> dict:
    """Run the model over a loader and return a full metric report."""
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    for specs, targets in loader:
        logits = model(specs)
        y_pred.extend(logits.argmax(dim=-1).tolist())
        y_true.extend(targets.tolist())
    return classification_report(y_true, y_pred, classes)


def main() -> int:
    cfg = load_config()
    ds_cfg = cfg.rf.dataset
    train_cfg = cfg.rf.train

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(Path(ds_cfg.processed_dir) / MANIFEST_NAME))
    parser.add_argument("--task", default=ds_cfg.task, choices=["binary", "drone_type", "flight_mode"])
    parser.add_argument("--epochs", type=int, default=train_cfg.epochs)
    parser.add_argument("--batch-size", type=int, default=train_cfg.batch_size)
    parser.add_argument("--lr", type=float, default=train_cfg.lr)
    parser.add_argument("--weight-decay", type=float, default=train_cfg.weight_decay)
    parser.add_argument("--num-workers", type=int, default=train_cfg.num_workers)
    parser.add_argument("--val-fraction", type=float, default=ds_cfg.val_fraction)
    parser.add_argument("--test-fraction", type=float, default=ds_cfg.test_fraction)
    parser.add_argument("--seed", type=int, default=ds_cfg.seed)
    parser.add_argument("--out", default=cfg.rf.weights_path)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--no-mlflow", action="store_true", help="skip MLflow logging")
    parser.add_argument("--num-threads", type=int, default=None, help="torch CPU threads")
    parser.add_argument(
        "--class-weighting",
        default=None,
        choices=list(CLASS_WEIGHT_MODES),
        help="loss class weighting (default: from config)",
    )
    parser.add_argument(
        "--lr-schedule",
        default="none",
        choices=["none", "cosine"],
        help="cosine anneals lr -> --lr-min over the run",
    )
    parser.add_argument("--lr-min", type=float, default=1e-5, help="final lr for --lr-schedule cosine")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        print(f"ERROR: manifest not found: {manifest_path}")
        print("Run scripts/prepare_dronerf.py first -- see docs/phase1_rf.md")
        return 1

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.num_threads:
        torch.set_num_threads(args.num_threads)

    datasets, splits, classes, stft, manifest = build_datasets(manifest_path, args.task, cfg, args)
    if "train" not in datasets:
        print("ERROR: empty training split")
        return 1

    print(f"Task: {args.task}   classes: {classes}")
    for name in ("train", "val", "test"):
        if name in datasets:
            counts = datasets[name].label_counts()
            print(
                f"  {name:5s}: {len(splits[name]):3d} segments, "
                f"{len(datasets[name]):5d} windows  {counts}"
            )

    loaders = {
        name: DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=(name == "train"),
            num_workers=args.num_workers,
            drop_last=False,
        )
        for name, ds in datasets.items()
    }

    model = RFSpectrogramCNN(
        num_classes=len(classes),
        conv_filters=list(cfg.rf.model.conv_filters),
        kernel_size=cfg.rf.model.kernel_size,
        dropout=cfg.rf.model.dropout,
    )
    print(f"Model: {model.num_parameters():,} trainable parameters")

    weight_mode = args.class_weighting or resolve_weight_mode(train_cfg.class_weighting)
    weights = class_weights_for(datasets["train"], classes, weight_mode)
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

    run_name = args.run_name or f"rf_{args.task}"
    mlflow_run = None
    mlflow = None
    if not args.no_mlflow:
        try:
            import mlflow as mlflow_module

            from src.common.tracking import configure_mlflow

            configure_mlflow(cfg)
            mlflow = mlflow_module
            mlflow_run = mlflow.start_run(run_name=run_name)
            mlflow.log_params(
                {
                    "task": args.task,
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "weight_decay": args.weight_decay,
                    "seed": args.seed,
                    "n_classes": len(classes),
                    "window_samples": manifest["window_samples"],
                    "n_fft": stft["n_fft"],
                    "hop_length": stft["hop_length"],
                    "class_weighting": weight_mode,
                    "lr_schedule": args.lr_schedule,
                    "lr_min": args.lr_min if args.lr_schedule != "none" else None,
                    "train_windows": len(datasets["train"]),
                    "source_raw_dir": manifest.get("source_raw_dir", "unknown"),
                    "model_parameters": model.num_parameters(),
                }
            )
        except Exception as exc:  # tracking must never take training down
            print(f"WARNING: MLflow logging disabled ({type(exc).__name__}: {exc})")
            mlflow = None

    best_f1 = -1.0
    best_state = None
    best_epoch = -1
    history = []
    started = time.perf_counter()

    def checkpoint_payload(
        *, state_dict, best_epoch, history, test_report, train_seconds, complete
    ) -> dict:
        """Everything eval_rf.py needs, plus provenance.

        ``complete`` is False for the per-epoch snapshots written mid-run, so
        a checkpoint left behind by an interrupted run is self-identifying
        rather than silently passing as a finished result.
        """
        return {
            "state_dict": state_dict,
            "hyperparameters": model.hyperparameters(),
            "classes": classes,
            "task": args.task,
            "stft": {**stft, "window_samples": manifest["window_samples"]},
            "splits": splits,
            "manifest": str(manifest_path.resolve()),
            "source_raw_dir": manifest.get("source_raw_dir", "unknown"),
            "best_epoch": best_epoch,
            "history": history,
            "test_report": test_report,
            "train_seconds": train_seconds,
            "training_complete": complete,
            "class_weighting": weight_mode,
            "lr": args.lr,
            "lr_schedule": args.lr_schedule,
        }

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        correct = 0
        seen = 0
        for specs, targets in loaders["train"]:
            optimizer.zero_grad()
            logits = model(specs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.detach())
            n_batches += 1
            correct += int((logits.argmax(dim=-1) == targets).sum())
            seen += int(targets.numel())

        train_loss = epoch_loss / max(n_batches, 1)
        train_acc = correct / max(seen, 1)
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "lr": optimizer.param_groups[0]["lr"],
        }

        if "val" in loaders:
            val_report = evaluate(model, loaders["val"], classes)
            record["val_accuracy"] = val_report["accuracy"]
            record["val_macro_f1"] = val_report["macro"]["f1"]
            record["val_balanced_accuracy"] = val_report["balanced_accuracy"]
            selection_score = val_report["macro"]["f1"]
        else:
            selection_score = train_acc  # no val split: fall back, and say so
        history.append(record)

        if selection_score > best_f1:
            best_f1 = selection_score
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            # Persist immediately. The first real run held the best state in
            # memory only and wrote it after all 15 epochs, so a crash at
            # epoch 14 would have discarded ~2 hours of compute. The file is
            # rewritten only when the model actually improves, and carries
            # everything eval_rf.py needs, so an interrupted run still leaves
            # a usable (if early) checkpoint.
            save_checkpoint(
                Path(args.out),
                checkpoint_payload(
                    state_dict=best_state,
                    best_epoch=best_epoch,
                    history=history,
                    test_report=None,
                    train_seconds=time.perf_counter() - started,
                    complete=False,
                ),
            )

        msg = f"epoch {epoch:3d}/{args.epochs}  loss {train_loss:.4f}  train_acc {train_acc:.4f}"
        if "val_macro_f1" in record:
            msg += f"  val_acc {record['val_accuracy']:.4f}  val_macro_f1 {record['val_macro_f1']:.4f}"
        print(msg)

        if mlflow is not None:
            mlflow.log_metrics({k: v for k, v in record.items() if k != "epoch"}, step=epoch)

        if scheduler is not None:
            scheduler.step()

    train_seconds = time.perf_counter() - started
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"\nBest epoch: {best_epoch} (selection score {best_f1:.4f}) in {train_seconds:.1f}s")

    test_report = None
    if "test" in loaders:
        test_report = evaluate(model, loaders["test"], classes)
        print("\nHeld-out test split (segment-grouped):")
        print(format_report(test_report))
        if mlflow is not None:
            mlflow.log_metrics(
                {
                    "test_accuracy": test_report["accuracy"],
                    "test_macro_f1": test_report["macro"]["f1"],
                    "test_balanced_accuracy": test_report["balanced_accuracy"],
                }
            )

    out_path = Path(args.out)
    save_checkpoint(
        out_path,
        checkpoint_payload(
            state_dict=model.state_dict(),
            best_epoch=best_epoch,
            history=history,
            test_report=test_report,
            train_seconds=train_seconds,
            complete=True,
        ),
    )
    print(f"\nSaved checkpoint -> {out_path}")

    if mlflow_run is not None and mlflow is not None:
        mlflow.end_run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
