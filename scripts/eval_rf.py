#!/usr/bin/env python3
"""Evaluate a trained RF checkpoint on its held-out DroneRF segments.

This is the checked-in eval script behind any RF number reported in the
README (project rule 1). It does not re-derive a split: it reads the exact
segment ids stored in the checkpoint by `scripts/train_rf.py`, so the test set
is the same one the model never saw, whatever the config says today.

Reports accuracy, balanced accuracy, macro/weighted precision-recall-F1,
per-class metrics, and the confusion matrix, and writes them to
`docs/rf_eval_<task>.json`.

Usage:
    python scripts/eval_rf.py
    python scripts/eval_rf.py --checkpoint weights/rf_cnn.pt --split test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_config  # noqa: E402
from src.rf.dataset import RFWindowDataset  # noqa: E402
from src.rf.metrics import (  # noqa: E402
    binary_presence_report,
    classification_report,
    format_binary_report,
    format_confusion_matrix,
    format_report,
    segment_vote_report,
)
from src.rf.model import RFSpectrogramCNN  # noqa: E402


@torch.inference_mode()
def collect_predictions(model, loader) -> tuple[list[int], list[int]]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    for specs, targets in loader:
        y_pred.extend(model(specs).argmax(dim=-1).tolist())
        y_true.extend(targets.tolist())
    return y_true, y_pred


def main() -> int:
    cfg = load_config()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=cfg.rf.weights_path)
    parser.add_argument("--manifest", default=None, help="override the manifest in the checkpoint")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--batch-size", type=int, default=cfg.rf.train.batch_size)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--out", default=None, help="output JSON path")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"ERROR: checkpoint not found: {ckpt_path}")
        print("Train one first: python scripts/train_rf.py")
        return 1

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    classes = ckpt["classes"]
    task = ckpt["task"]
    stft = ckpt["stft"]
    manifest_path = Path(args.manifest or ckpt["manifest"])
    if not manifest_path.exists():
        print(f"ERROR: manifest not found: {manifest_path}")
        print("Pass --manifest if the prepared data moved.")
        return 1

    segment_ids = ckpt["splits"].get(args.split, [])
    if not segment_ids:
        print(f"ERROR: checkpoint has no '{args.split}' segments recorded")
        return 1

    dataset = RFWindowDataset(
        manifest_path,
        task=task,
        n_fft=stft["n_fft"],
        hop_length=stft["hop_length"],
        stft_window=stft.get("window", "hann"),
        segment_ids=segment_ids,
        classes=classes,
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    model = RFSpectrogramCNN(**ckpt["hyperparameters"])
    model.load_state_dict(ckpt["state_dict"])

    print(f"Checkpoint : {ckpt_path}")
    print(f"Task       : {task}   classes: {classes}")
    print(f"Split      : {args.split} -- {len(segment_ids)} segments, {len(dataset)} windows")
    print(f"Raw source : {ckpt.get('source_raw_dir', 'unknown')}")
    print()

    y_true, y_pred = collect_predictions(model, loader)
    report = classification_report(y_true, y_pred, classes)
    report["meta"] = {
        "checkpoint": str(ckpt_path.resolve()),
        "manifest": str(manifest_path.resolve()),
        "source_raw_dir": ckpt.get("source_raw_dir", "unknown"),
        "split": args.split,
        "task": task,
        "n_segments": len(segment_ids),
        "n_windows": len(dataset),
        "best_epoch": ckpt.get("best_epoch"),
        "grouping": "split by segment, not by window (no window-level leakage)",
    }

    # Detection and identification are different jobs; reporting only the
    # 4-class number hides a working capability behind a failing one.
    binary = binary_presence_report(y_true, y_pred, classes)
    if binary is not None:
        report["binary_presence"] = binary

    # Same predictions, grouped back into the recordings they came from --
    # the unit an operator actually sees. Requires shuffle=False above.
    votes = segment_vote_report(y_true, y_pred, dataset.window_segment_ids(), classes)
    report["segment_vote"] = votes

    print(format_report(report))
    print()
    print(format_confusion_matrix(report))
    if binary is not None:
        print()
        print(format_binary_report(binary))

    print()
    print(
        f"Per-segment majority vote ({votes['n_segments']} segments, "
        f"{votes['windows_per_segment']} windows each, {votes['n_ties']} ties):"
    )
    print(f"  accuracy          {votes['accuracy']:.4f}")
    print(f"  balanced accuracy {votes['balanced_accuracy']:.4f}")
    print(f"  macro F1          {votes['macro']['f1']:.4f}")

    out_path = Path(args.out) if args.out else Path("docs") / f"rf_eval_{task}_{args.split}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nWrote {out_path}")

    if not args.no_mlflow:
        try:
            import mlflow

            from src.common.tracking import configure_mlflow

            configure_mlflow(cfg)
            with mlflow.start_run(run_name=f"rf_eval_{task}_{args.split}"):
                mlflow.log_params({"task": task, "split": args.split, "checkpoint": str(ckpt_path)})
                mlflow.log_metrics(
                    {
                        f"{args.split}_accuracy": report["accuracy"],
                        f"{args.split}_balanced_accuracy": report["balanced_accuracy"],
                        f"{args.split}_macro_f1": report["macro"]["f1"],
                        f"{args.split}_weighted_f1": report["weighted"]["f1"],
                    }
                )
                mlflow.log_artifact(str(out_path))
        except Exception as exc:
            print(f"WARNING: MLflow logging skipped ({type(exc).__name__}: {exc})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
