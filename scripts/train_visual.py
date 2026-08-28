#!/usr/bin/env python3
"""Fine-tune YOLOv8n on DUT Anti-UAV for drone detection (Layer 3).

Run `scripts/fetch_dut_antiuav.py` then `scripts/prepare_dut.py` first.

Starts from COCO-pretrained YOLOv8n and fine-tunes. COCO has no drone class,
so the pretrained head contributes nothing directly -- the transfer is in the
backbone's low-level features. The resulting checkpoint is a real drone
detector; the COCO starting point is recorded in the run summary so no one
later mistakes a benchmark on un-finetuned weights for a trained result.

**Resolution is not a free knob on this dataset.** DUT drones are small: the
median training box is 13.9 px across at imgsz 640, and 81% of boxes fall
under COCO's 32 px "small object" threshold. Halving to 320 to buy CPU speed
would put the median drone at 7 px -- at or below YOLOv8's finest (stride-8)
feature-map cell, which is where small objects stop being representable at
all. So 640 is the default and any lower value is a deliberate,
documented degradation, not a tuning choice. `--imgsz` warns when lowered.

CPU-only by project rule 3. This is slow; `--fraction` runs a timed pilot on
a subset so the per-epoch cost is measured before committing to a full run.

Usage:
    python scripts/train_visual.py --fraction 0.05 --epochs 1   # timing pilot
    python scripts/train_visual.py --epochs 40
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_config  # noqa: E402

# YOLOv8's finest feature map has stride 8; an object smaller than one cell
# cannot be localised by it. Used to warn when --imgsz is set too low.
FINEST_STRIDE = 8
MEDIAN_BOX_FRACTION = 0.0217  # sqrt(median normalized box area), measured on train


def load_average() -> float:
    return os.getloadavg()[0]


def free_ram_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return float("nan")


def warn_if_resolution_destroys_small_objects(imgsz: int) -> str | None:
    """Return a warning if the median drone stops being representable."""
    median_px = MEDIAN_BOX_FRACTION * imgsz
    if median_px < FINEST_STRIDE:
        return (
            f"imgsz={imgsz} puts the median DUT drone at {median_px:.1f}px, below the "
            f"stride-{FINEST_STRIDE} feature cell. Small-object recall will collapse; "
            f"this is a degradation, not a speed tuning."
        )
    if median_px < 2 * FINEST_STRIDE:
        return (
            f"imgsz={imgsz} puts the median DUT drone at {median_px:.1f}px, under two "
            f"stride-{FINEST_STRIDE} cells. Expect materially worse small-object recall."
        )
    return None


def build_val_subset(root: Path, n: int, seed: int) -> tuple[Path, dict]:
    """Materialise a fixed subset of the val split, plus a data.yaml using it.

    Full validation costs 13.9 min/epoch on this CPU (2,600 images), which is
    ~10% of a run's wall clock spent on a model-selection signal that does not
    need that precision. This builds a deterministic subset for per-epoch
    validation only.

    The **final reported evaluation still runs on the full, untouched test
    split** via `eval_visual.py`, so no published number comes from the
    subset -- it only chooses which epoch's checkpoint to keep.

    Files are hardlinked, not copied: same bytes, no extra disk, and no chance
    of a divergent second copy of the dataset.
    """
    import random

    images_dir = root / "images" / "val"
    labels_dir = root / "labels" / "val"
    stems = sorted(p.stem for p in images_dir.glob("*.jpg"))
    if n >= len(stems):
        return root / "data.yaml", {"val_subset": None,
                                    "reason": f"n={n} >= {len(stems)} val images"}

    chosen = sorted(random.Random(seed).sample(stems, n))
    subset_images = root / "images" / f"val_subset{n}"
    subset_labels = root / "labels" / f"val_subset{n}"
    for directory in (subset_images, subset_labels):
        directory.mkdir(parents=True, exist_ok=True)
        # Rebuild from scratch so a changed seed can never leave stale members.
        for stale in directory.iterdir():
            stale.unlink()

    for stem in chosen:
        for source, destination in (
            (images_dir / f"{stem}.jpg", subset_images / f"{stem}.jpg"),
            (labels_dir / f"{stem}.txt", subset_labels / f"{stem}.txt"),
        ):
            try:
                os.link(source, destination)
            except OSError:  # cross-device or a filesystem without hardlinks
                destination.write_bytes(source.read_bytes())

    yaml_path = root / f"data_valsubset{n}.yaml"
    yaml_path.write_text(
        "# Training-time data config: full train split, SUBSET val split.\n"
        "# Generated by scripts/train_visual.py --val-subset. The full val and\n"
        "# test splits are untouched; final numbers come from data.yaml.\n"
        f"path: {root.resolve()}\n"
        "train: images/train\n"
        f"val: images/val_subset{n}\n"
        "test: images/test\n"
        "names:\n"
        "  0: UAV\n"
    )
    return yaml_path, {"val_subset": n, "val_subset_seed": seed,
                       "val_subset_yaml": str(yaml_path),
                       "note": "per-epoch model selection only; final eval uses full test"}


def main() -> int:
    cfg = load_config()
    visual = cfg.visual

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed/dut_antiuav/data.yaml")
    parser.add_argument("--model", default=f"{visual.model_name}.pt",
                        help="starting weights; COCO-pretrained by default")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=visual.input_size)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--fraction", type=float, default=1.0,
                        help="fraction of the train split to use (timing pilots)")
    # Absolute: ultralytics resolves a relative `project` against its own
    # settings `runs_dir` (~/.pyenv/runs/detect here), not the CWD, which put
    # run output outside the repo and outside .gitignore.
    parser.add_argument("--project",
                        default=str(Path(__file__).resolve().parents[1] / "runs" / "visual"))
    parser.add_argument("--name", default=None)
    parser.add_argument("--out", default=visual.weights_path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--close-mosaic", type=int, default=3,
                        help="disable mosaic augmentation for the final N epochs. "
                             "Ultralytics defaults this to 10, which at a 10-epoch "
                             "budget disables mosaic for the ENTIRE run; 3 keeps it "
                             "active for the first 7 epochs.")
    parser.add_argument("--val-subset", type=int, default=0,
                        help="validate each epoch on N val images instead of all "
                             "2,600 (0 = full). Final eval always uses the full "
                             "test split.")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--num-threads", type=int, default=None)
    args = parser.parse_args()

    warning = warn_if_resolution_destroys_small_objects(args.imgsz)
    if warning:
        print(f"WARNING: {warning}", flush=True)

    run_name = args.name or f"yolov8n_dut_{time.strftime('%m%d_%H%M')}"

    # Let ultralytics' own MLflow callback log into the project's single local
    # store (rule 5: use the maintained integration rather than reimplementing
    # per-epoch logging). Configured by env var, which is what it reads.
    if not args.no_mlflow:
        os.environ["MLFLOW_TRACKING_URI"] = cfg.project.mlflow_tracking_uri
        os.environ["MLFLOW_EXPERIMENT_NAME"] = cfg.project.mlflow_experiment
        os.environ["MLFLOW_RUN"] = run_name
    else:
        from ultralytics import settings as ultra_settings

        ultra_settings.update({"mlflow": False})

    import torch
    from ultralytics import YOLO

    if args.num_threads:
        torch.set_num_threads(args.num_threads)

    print(f"model      : {args.model} (COCO-pretrained unless a run checkpoint)")
    print(f"data       : {args.data}")
    print(f"imgsz      : {args.imgsz}   batch: {args.batch}   epochs: {args.epochs}")
    print(f"fraction   : {args.fraction}   device: cpu   threads: {torch.get_num_threads()}")
    print(f"load avg   : {load_average():.2f}   free RAM: {free_ram_gb():.1f} GB")

    data_path = args.data
    subset_info: dict = {"val_subset": None}
    if args.val_subset:
        data_path, subset_info = build_val_subset(
            Path(args.data).parent, args.val_subset, args.seed)
        print(f"val subset : {subset_info}")

    model = YOLO(args.model)
    started = time.perf_counter()
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        patience=args.patience,
        fraction=args.fraction,
        close_mosaic=args.close_mosaic,
        device="cpu",
        # AMP is a no-op on CPU, and the check downloads an extra model.
        amp=False,
        seed=args.seed,
        project=args.project,
        name=run_name,
        exist_ok=True,
        plots=True,
        val=True,
    )
    elapsed = time.perf_counter() - started

    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if best.exists():
        # Same atomic discipline as the RF/acoustic checkpoints: a crash here
        # must not leave a truncated .pt that later loads as garbage.
        temp = out_path.with_name(out_path.name + ".partial")
        temp.write_bytes(best.read_bytes())
        temp.replace(out_path)
        print(f"best weights -> {out_path}")

    summary = {
        "model_start": args.model,
        "starting_weights": "coco_pretrained" if args.model.endswith(
            f"{visual.model_name}.pt") else args.model,
        "data": args.data,
        "data_used_for_training": str(data_path),
        "validation": subset_info,
        "epochs_requested": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "fraction": args.fraction,
        "close_mosaic": args.close_mosaic,
        "mosaic_active_epochs": max(args.epochs - args.close_mosaic, 0),
        "device": "cpu",
        "torch_threads": torch.get_num_threads(),
        "seed": args.seed,
        "wall_clock_s": round(elapsed, 1),
        "wall_clock_per_epoch_s": round(elapsed / max(args.epochs, 1), 1),
        "save_dir": str(save_dir),
        "best_weights": str(out_path) if best.exists() else None,
        "resolution_warning": warning,
        "load_average_at_start": round(load_average(), 2),
        "free_ram_gb": round(free_ram_gb(), 2),
        "note": (
            "CPU-only training on a 4-core dev box under load; wall-clock is an "
            "upper bound and not a property of the model."
        ),
    }
    (save_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nTrained in {elapsed/60:.1f} min -> {save_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
