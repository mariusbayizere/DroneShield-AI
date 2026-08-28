#!/usr/bin/env python3
"""Evaluate a trained acoustic checkpoint on its held-out DADS row groups.

The checked-in eval script behind any acoustic number reported in the README
(project rule 1). It does not re-derive a split: it reads the exact group ids
stored in the checkpoint by `scripts/train_acoustic.py`, so the test set is
the one the model never saw, whatever the config says today.

Usage:
    python scripts/eval_acoustic.py
    python scripts/eval_acoustic.py --checkpoint weights/acoustic_cnn.pt --split test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.acoustic.dataset import AcousticWindowDataset  # noqa: E402
from src.acoustic.model import AcousticCNN  # noqa: E402
from src.common.config import load_config  # noqa: E402
from src.common.metrics import (  # noqa: E402
    classification_report,
    format_confusion_matrix,
    format_report,
)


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
    parser.add_argument("--checkpoint", default=cfg.acoustic.weights_path)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--batch-size", type=int, default=cfg.acoustic.train.batch_size)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--out", default=None)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    ckpt = torch.load(ckpt_path, weights_only=False, map_location="cpu")
    if not ckpt.get("training_complete", True):
        print("WARNING: checkpoint is from an interrupted run (training_complete=False)")

    classes = list(ckpt["classes"])
    mel = ckpt["log_mel"]
    manifest_path = Path(args.manifest or ckpt["manifest"])
    group_ids = ckpt["splits"][args.split]

    dataset = AcousticWindowDataset(
        manifest_path,
        sample_rate=mel["sample_rate"],
        n_fft=mel["n_fft"],
        hop_length=mel["hop_length"],
        n_mels=mel["n_mels"],
        stft_window=mel.get("window", "hann"),
        group_ids=group_ids,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers)

    model = AcousticCNN(**ckpt["hyperparameters"])
    model.load_state_dict(ckpt["state_dict"])

    print(f"Checkpoint : {ckpt_path}")
    print(f"Task       : {ckpt.get('task')}   classes: {classes}")
    print(f"Split      : {args.split} -- {len(group_ids)} row groups, {len(dataset)} windows")
    print(f"Raw source : {ckpt.get('source_raw_dir', 'unknown')}")
    print(f"Grouping   : {ckpt.get('grouping', 'unknown')}")
    print()

    y_true, y_pred = collect_predictions(model, loader)
    report = classification_report(y_true, y_pred, classes)
    report["meta"] = {
        "checkpoint": str(ckpt_path.resolve()),
        "manifest": str(manifest_path.resolve()),
        "source_raw_dir": ckpt.get("source_raw_dir", "unknown"),
        "split": args.split,
        "task": ckpt.get("task"),
        "n_groups": len(group_ids),
        "n_windows": len(dataset),
        "best_epoch": ckpt.get("best_epoch"),
        "windows_per_clip": 1,
        "grouping": ckpt.get("grouping"),
        "dataset_note": "SUBSET of DADS (row groups fetched over HTTP range), not the full corpus",
    }

    print(format_report(report))
    print()
    print(format_confusion_matrix(report))

    out_path = Path(args.out) if args.out else Path("docs") / "acoustic_eval_test.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nWrote {out_path}")

    if not args.no_mlflow:
        try:
            import mlflow

            from src.common.tracking import configure_mlflow

            configure_mlflow(cfg)
            with mlflow.start_run(run_name=f"acoustic_eval_{args.split}"):
                mlflow.log_metrics({
                    f"{args.split}_accuracy": report["accuracy"],
                    f"{args.split}_macro_f1": report["macro"]["f1"],
                    f"{args.split}_balanced_accuracy": report["balanced_accuracy"],
                })
        except Exception as exc:
            print(f"WARNING: MLflow logging skipped ({type(exc).__name__}: {exc})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
