#!/usr/bin/env python3
"""Evaluate the fine-tuned YOLOv8n drone detector on the DUT test split.

Reports three things, deliberately:

1. **Detection quality** -- AP50 and mAP50-95, computed by `src/visual/metrics.py`,
   plus ultralytics' own mAP as an independent cross-check of that code.
2. **A trivial baseline on the same split and the same metric code**: a
   constant box at the dataset's median position and size, predicted on every
   image. Phase 2 established that a headline number is uninterpretable until
   something trivial has been run against it (the acoustic 0.981 vs. the
   0.9325 four-feature baseline), so detection gets the same treatment.
3. **Image-level presence**, the signal fusion actually consumes -- and the
   reason that number must be read with care:

   *** DUT Anti-UAV HAS NO DRONE-FREE TEST IMAGES. ***

   Every one of the 2,200 test images contains at least one drone (manifest:
   `images_without_boxes` = 0 for val and test, 3 for train). So image-level
   *recall* is measurable, and the image-level *false-alarm rate is not* --
   "always answer drone" scores 100% on this split. Box-level precision does
   measure spurious boxes, but only within images that do contain a drone; it
   is not a background false-positive rate. Any claim about this layer's
   false-alarm behaviour needs drone-free imagery that this dataset does not
   contain.

Usage:
    python scripts/eval_visual.py
    python scripts/eval_visual.py --weights weights/visual_yolov8n.pt --split test
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_config  # noqa: E402
from src.visual.metrics import average_precision, mean_average_precision  # noqa: E402

# Predictions are collected at a very low confidence so the precision-recall
# curve is complete; AP is a ranking metric and truncating it at the operating
# threshold would silently understate it.
SWEEP_CONF = 0.001


def load_ground_truth(images_dir: Path, labels_dir: Path) -> tuple[dict, dict]:
    """Read YOLO labels back into pixel xyxy boxes, keyed by image stem."""
    from PIL import Image

    truth: dict[str, np.ndarray] = {}
    sizes: dict[str, tuple[int, int]] = {}
    for image_path in sorted(images_dir.glob("*.jpg")):
        stem = image_path.stem
        with Image.open(image_path) as handle:  # header only, no decode
            width, height = handle.size
        sizes[stem] = (width, height)
        boxes = []
        label_path = labels_dir / f"{stem}.txt"
        if label_path.exists():
            for line in label_path.read_text().split("\n"):
                fields = line.split()
                if len(fields) != 5:
                    continue
                _, cx, cy, w, h = (float(v) for v in fields)
                boxes.append([
                    (cx - w / 2) * width, (cy - h / 2) * height,
                    (cx + w / 2) * width, (cy + h / 2) * height,
                ])
        truth[stem] = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return truth, sizes


def constant_box_baseline(truth: dict, sizes: dict) -> list[dict]:
    """One box per image, at the median normalized position and size.

    The detection analogue of "predict the majority class": it uses the
    dataset's own statistics and no image content whatsoever. Whatever the
    trained model scores has to be read against this.
    """
    centres_x, centres_y, widths, heights = [], [], [], []
    for stem, boxes in truth.items():
        width, height = sizes[stem]
        for x1, y1, x2, y2 in boxes:
            centres_x.append((x1 + x2) / 2 / width)
            centres_y.append((y1 + y2) / 2 / height)
            widths.append((x2 - x1) / width)
            heights.append((y2 - y1) / height)
    cx, cy = float(np.median(centres_x)), float(np.median(centres_y))
    bw, bh = float(np.median(widths)), float(np.median(heights))

    predictions = []
    for stem in truth:
        width, height = sizes[stem]
        predictions.append({
            "image": stem,
            "box": [(cx - bw / 2) * width, (cy - bh / 2) * height,
                    (cx + bw / 2) * width, (cy + bh / 2) * height],
            "score": 1.0,
        })
    return predictions, {"cx": cx, "cy": cy, "w": bw, "h": bh}


def main() -> int:
    cfg = load_config()
    visual = cfg.visual

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=visual.weights_path)
    parser.add_argument("--data", default="data/processed/dut_antiuav/data.yaml")
    parser.add_argument("--root", default="data/processed/dut_antiuav")
    parser.add_argument("--split", default="test")
    parser.add_argument("--imgsz", type=int, default=visual.input_size)
    parser.add_argument("--conf-threshold", type=float, default=visual.conf_threshold,
                        help="operating threshold for the image-level presence report")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--out", default=None)
    parser.add_argument("--limit", type=int, default=None,
                        help="evaluate only the first N images (smoke tests)")
    parser.add_argument("--num-threads", type=int, default=None)
    parser.add_argument("--no-crosscheck", action="store_true",
                        help="skip ultralytics' own mAP pass (it always scores the "
                             "full split and dominates a smoke test)")
    args = parser.parse_args()

    weights_path = Path(args.weights)
    if not weights_path.exists():
        print(f"ERROR: {weights_path} not found -- run scripts/train_visual.py first")
        return 1

    import torch
    from ultralytics import YOLO

    if args.num_threads:
        torch.set_num_threads(args.num_threads)

    root = Path(args.root)
    images_dir, labels_dir = root / "images" / args.split, root / "labels" / args.split
    truth, sizes = load_ground_truth(images_dir, labels_dir)
    stems = sorted(truth)
    if args.limit:
        stems = stems[: args.limit]
        truth = {s: truth[s] for s in stems}
        sizes = {s: sizes[s] for s in stems}

    n_images = len(stems)
    n_boxes = int(sum(len(v) for v in truth.values()))
    n_empty = sum(1 for v in truth.values() if len(v) == 0)
    print(f"{args.split}: {n_images} images, {n_boxes} boxes, "
          f"{n_empty} drone-free images")

    model = YOLO(str(weights_path))

    # --- model predictions over the split -------------------------------
    predictions: list[dict] = []
    image_level: list[tuple[str, float]] = []
    started = time.perf_counter()
    for start in range(0, n_images, args.batch):
        chunk = stems[start : start + args.batch]
        paths = [str(images_dir / f"{s}.jpg") for s in chunk]
        results = model.predict(paths, imgsz=args.imgsz, conf=SWEEP_CONF,
                                device="cpu", verbose=False)
        for stem, result in zip(chunk, results):
            best = 0.0
            for xyxy, score in zip(result.boxes.xyxy.tolist(),
                                   result.boxes.conf.tolist()):
                predictions.append({"image": stem, "box": xyxy, "score": float(score)})
                best = max(best, float(score))
            image_level.append((stem, best))
        if start and start % (args.batch * 25) == 0:
            print(f"  {start}/{n_images} images "
                  f"({time.perf_counter()-started:.0f}s)", flush=True)
    inference_s = time.perf_counter() - started

    ap50 = average_precision(predictions, truth, 0.5)
    map_all = mean_average_precision(predictions, truth)

    # --- trivial baseline, same metric code ------------------------------
    baseline_predictions, baseline_box = constant_box_baseline(truth, sizes)
    baseline_ap50 = average_precision(baseline_predictions, truth, 0.5)
    baseline_map = mean_average_precision(baseline_predictions, truth)

    # --- image-level presence at the operating threshold -----------------
    fired = [stem for stem, best in image_level if best >= args.conf_threshold]
    positives = [s for s in stems if len(truth[s]) > 0]
    negatives = [s for s in stems if len(truth[s]) == 0]
    hits = sum(1 for s in positives if s in set(fired))
    presence = {
        "conf_threshold": args.conf_threshold,
        "n_positive_images": len(positives),
        "n_negative_images": len(negatives),
        "images_firing": len(fired),
        "recall": hits / len(positives) if positives else float("nan"),
        "false_alarm_rate": (
            sum(1 for s in negatives if s in set(fired)) / len(negatives)
            if negatives else None
        ),
        "always_say_drone_recall": 1.0,
        "caveat": (
            "DUT has no drone-free images in val/test, so image-level recall is "
            "measurable but the false-alarm rate is NOT: 'always answer drone' "
            "scores identically. Do not quote image-level accuracy for this layer."
        ),
    }

    # --- ultralytics' own mAP, as a cross-check on our metric code -------
    ultralytics_map = None
    try:
        if args.no_crosscheck:
            raise RuntimeError("skipped by --no-crosscheck")
        metrics = model.val(data=args.data, split=args.split, imgsz=args.imgsz,
                            device="cpu", verbose=False, plots=False)
        ultralytics_map = {
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
        }
    except Exception as exc:  # a cross-check failing must not lose the result
        ultralytics_map = {"error": f"{type(exc).__name__}: {exc}"}

    report = {
        "weights": str(weights_path),
        "split": args.split,
        "imgsz": args.imgsz,
        "n_images": n_images,
        "n_boxes": n_boxes,
        "n_drone_free_images": n_empty,
        "model": {
            "ap50": ap50["ap"],
            "map50_95": map_all["map50_95"],
            "precision_at_full_recall_sweep": ap50["precision"],
            "recall_at_full_recall_sweep": ap50["recall"],
            "true_positives": ap50.get("true_positives"),
            "false_positives": ap50.get("false_positives"),
            "n_predictions": ap50["n_predictions"],
        },
        "trivial_baseline_constant_box": {
            "box_normalized": baseline_box,
            "ap50": baseline_ap50["ap"],
            "map50_95": baseline_map["map50_95"],
            "description": (
                "one median-sized box at the median location on every image; "
                "uses dataset statistics only, never the image"
            ),
        },
        "gain_over_baseline_ap50": ap50["ap"] - baseline_ap50["ap"],
        "image_level_presence": presence,
        "ultralytics_crosscheck": ultralytics_map,
        "inference_wall_clock_s": round(inference_s, 1),
        "reporting_rule": (
            "Quote AP50 together with the constant-box baseline AP50, and never "
            "quote image-level presence accuracy -- the split has no negatives."
        ),
    }

    out_path = Path(args.out or f"docs/visual_eval_{args.split}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))

    print(f"\nAP50            : {ap50['ap']:.4f}")
    print(f"mAP50-95        : {map_all['map50_95']:.4f}")
    print(f"baseline AP50   : {baseline_ap50['ap']:.4f}  (constant box)")
    print(f"gain over triv. : {report['gain_over_baseline_ap50']:+.4f}")
    print(f"image recall    : {presence['recall']:.4f}  "
          f"(no negatives in split -- false-alarm rate NOT measurable)")
    if isinstance(ultralytics_map, dict) and "map50" in ultralytics_map:
        print(f"ultralytics mAP50: {ultralytics_map['map50']:.4f} (cross-check)")
    print(f"-> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
