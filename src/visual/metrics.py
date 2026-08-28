"""Detection metrics: IoU, greedy matching, and average precision.

Hand-rolled in numpy for the same reason `src/common/metrics.py` is: sklearn
is not on the approved dependency list (project rule 8), and torchmetrics
would be a new dependency for one number.

The point of having our own is comparability. Ultralytics reports mAP for the
trained model, but a trivial baseline has to be scored by *identical* code or
the comparison means nothing -- the same trap the acoustic phase hit, where a
headline number only became interpretable once a trivial baseline was run on
the same split. `eval_visual.py` reports both this AP and ultralytics' own so
the two can be cross-checked.

Convention throughout: boxes are `[x1, y1, x2, y2]` in pixels.
"""

from __future__ import annotations

import numpy as np


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between two sets of xyxy boxes -> (len(a), len(b))."""
    boxes_a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    boxes_b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)))

    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    intersection = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = np.clip(boxes_a[:, 2] - boxes_a[:, 0], 0, None) * \
        np.clip(boxes_a[:, 3] - boxes_a[:, 1], 0, None)
    area_b = np.clip(boxes_b[:, 2] - boxes_b[:, 0], 0, None) * \
        np.clip(boxes_b[:, 3] - boxes_b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - intersection
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, intersection / union, 0.0)


def average_precision(
    predictions: list[dict],
    ground_truth: dict[str, np.ndarray],
    iou_threshold: float = 0.5,
) -> dict:
    """Single-class average precision, COCO-style 101-point interpolation.

    Args:
        predictions: one dict per predicted box, with keys `image`, `box`
            (xyxy) and `score`.
        ground_truth: image id -> array of xyxy ground-truth boxes.
        iou_threshold: IoU at which a prediction counts as a hit.

    Each ground-truth box may be matched at most once; extra predictions on an
    already-matched object are false positives, which is what stops a model
    from inflating recall by spraying boxes at one drone.
    """
    n_truth = int(sum(len(v) for v in ground_truth.values()))
    if n_truth == 0:
        return {"ap": float("nan"), "precision": float("nan"),
                "recall": float("nan"), "n_truth": 0, "n_predictions": len(predictions)}
    if not predictions:
        return {"ap": 0.0, "precision": 0.0, "recall": 0.0,
                "n_truth": n_truth, "n_predictions": 0}

    order = np.argsort([-p["score"] for p in predictions])
    matched: dict[str, np.ndarray] = {
        k: np.zeros(len(v), dtype=bool) for k, v in ground_truth.items()
    }
    true_positive = np.zeros(len(order))
    false_positive = np.zeros(len(order))

    for rank, index in enumerate(order):
        prediction = predictions[index]
        truth = ground_truth.get(prediction["image"])
        if truth is None or len(truth) == 0:
            false_positive[rank] = 1
            continue
        ious = iou_matrix(np.asarray(prediction["box"])[None, :], truth)[0]
        # Only unmatched ground truth is available to claim.
        available = ~matched[prediction["image"]]
        ious = np.where(available, ious, -1.0)
        best = int(np.argmax(ious))
        if ious[best] >= iou_threshold:
            matched[prediction["image"]][best] = True
            true_positive[rank] = 1
        else:
            false_positive[rank] = 1

    cumulative_tp = np.cumsum(true_positive)
    cumulative_fp = np.cumsum(false_positive)
    recall = cumulative_tp / n_truth
    precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1e-12)

    # 101-point interpolated AP (the COCO definition).
    recall_levels = np.linspace(0.0, 1.0, 101)
    interpolated = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.searchsorted(recall, recall_levels, side="left")
    sampled = np.where(indices < len(interpolated), interpolated[np.clip(
        indices, 0, len(interpolated) - 1)], 0.0)

    return {
        "ap": float(sampled.mean()),
        "precision": float(precision[-1]),
        "recall": float(recall[-1]),
        "n_truth": n_truth,
        "n_predictions": len(predictions),
        "true_positives": int(cumulative_tp[-1]),
        "false_positives": int(cumulative_fp[-1]),
    }


def mean_average_precision(
    predictions: list[dict],
    ground_truth: dict[str, np.ndarray],
    thresholds: np.ndarray | None = None,
) -> dict:
    """AP averaged over IoU thresholds -- the `mAP50-95` of the literature."""
    if thresholds is None:
        thresholds = np.arange(0.5, 1.0, 0.05)
    per_threshold = {
        f"ap{int(round(t * 100))}": average_precision(predictions, ground_truth, t)["ap"]
        for t in thresholds
    }
    values = [v for v in per_threshold.values() if not np.isnan(v)]
    return {
        "map50_95": float(np.mean(values)) if values else float("nan"),
        "per_threshold": per_threshold,
    }
