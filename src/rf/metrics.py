"""Classification metrics (numpy only).

Deliberately not scikit-learn: it is not on the project's pre-approved
dependency list, and confusion matrix / precision / recall / F1 is a small
amount of well-understood arithmetic. Keeping it in-repo also means the exact
definition behind every reported number is checked in next to the number.

Conventions:
    - Precision, recall, and F1 are 0.0 (not NaN) for a class with no
      predictions or no support, so a class that the model never predicts
      drags the macro average down instead of silently vanishing from it.
    - "macro" averages over classes unweighted; "weighted" weights by support.
    - `balanced_accuracy` is the macro average of per-class recall, which is
      the honest headline number on an imbalanced set like DroneRF.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], n_classes: int) -> np.ndarray:
    """Rows are true classes, columns are predicted classes."""
    true = np.asarray(y_true, dtype=np.int64)
    pred = np.asarray(y_pred, dtype=np.int64)
    if true.shape != pred.shape:
        raise ValueError(f"y_true {true.shape} and y_pred {pred.shape} differ in length")
    if true.size and (true.max(initial=0) >= n_classes or pred.max(initial=0) >= n_classes):
        raise ValueError(f"class index out of range for n_classes={n_classes}")

    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(matrix, (true, pred), 1)
    return matrix


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Elementwise divide, yielding 0.0 where the denominator is 0."""
    out = np.zeros_like(numerator, dtype=np.float64)
    mask = denominator > 0
    out[mask] = numerator[mask] / denominator[mask]
    return out


def classification_report(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    classes: Sequence[str],
) -> dict:
    """Full metric bundle for a set of predictions.

    Returns a JSON-serializable dict with overall accuracy, balanced
    accuracy, macro/weighted P-R-F1, per-class metrics with support, and the
    raw confusion matrix.
    """
    n_classes = len(classes)
    matrix = confusion_matrix(y_true, y_pred, n_classes)

    true_positive = np.diag(matrix).astype(np.float64)
    predicted = matrix.sum(axis=0).astype(np.float64)
    support = matrix.sum(axis=1).astype(np.float64)
    total = float(matrix.sum())

    precision = _safe_divide(true_positive, predicted)
    recall = _safe_divide(true_positive, support)
    f1 = _safe_divide(2 * precision * recall, precision + recall)

    weights = _safe_divide(support, np.full_like(support, total)) if total else support * 0.0
    present = support > 0

    return {
        "n_samples": int(total),
        "accuracy": float(true_positive.sum() / total) if total else 0.0,
        # Macro recall over classes that actually occur in this split.
        "balanced_accuracy": float(recall[present].mean()) if present.any() else 0.0,
        "macro": {
            "precision": float(precision.mean()),
            "recall": float(recall.mean()),
            "f1": float(f1.mean()),
        },
        "weighted": {
            "precision": float((precision * weights).sum()),
            "recall": float((recall * weights).sum()),
            "f1": float((f1 * weights).sum()),
        },
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(classes)
        },
        "confusion_matrix": matrix.tolist(),
        "classes": list(classes),
    }


def binary_presence_report(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    classes: Sequence[str],
    negative_label: str = "no_drone",
) -> dict | None:
    """Collapse a multi-class result to "is a drone present at all".

    Detection and identification are different jobs with different error
    costs, and DroneRF makes the first much easier than the second: on the
    real data the model separates drone from background almost perfectly
    while confusing Bebop with AR. Averaging those into one 4-class accuracy
    hides a working capability behind a failing one, so this reports the
    detection question on its own.

    ``positive = any drone class``, so a Bebop window called AR still counts
    as a correct detection -- that is the point.

    Returns None if `negative_label` is not among `classes` (nothing to
    collapse against).
    """
    if negative_label not in classes:
        return None
    negative_index = list(classes).index(negative_label)

    true_positive = false_positive = true_negative = false_negative = 0
    for actual, predicted in zip(y_true, y_pred):
        actual_drone = actual != negative_index
        predicted_drone = predicted != negative_index
        if actual_drone and predicted_drone:
            true_positive += 1
        elif actual_drone and not predicted_drone:
            false_negative += 1
        elif not actual_drone and predicted_drone:
            false_positive += 1
        else:
            true_negative += 1

    total = true_positive + false_positive + true_negative + false_negative
    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else 0.0
    recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    specificity = true_negative / (true_negative + false_positive) if (true_negative + false_positive) else 0.0

    return {
        "positive_class": "drone (any type)",
        "negative_class": negative_label,
        "accuracy": (true_positive + true_negative) / total if total else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "balanced_accuracy": (recall + specificity) / 2,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
        "n_samples": total,
    }


def format_binary_report(report: dict) -> str:
    """Human-readable block for `binary_presence_report`."""
    lines = [
        f"Binary presence detection (positive = {report['positive_class']}):",
        f"  accuracy          {report['accuracy']:.4f}",
        f"  precision         {report['precision']:.4f}",
        f"  recall            {report['recall']:.4f}   (drones detected)",
        f"  F1                {report['f1']:.4f}",
        f"  specificity       {report['specificity']:.4f}   (background rejected)",
        f"  balanced accuracy {report['balanced_accuracy']:.4f}",
        f"  TP {report['true_positive']}  FP {report['false_positive']}"
        f"  TN {report['true_negative']}  FN {report['false_negative']}",
    ]
    return "\n".join(lines)


def segment_vote_report(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    segment_ids: Sequence[str],
    classes: Sequence[str],
) -> dict:
    """Majority-vote each segment's windows into one prediction per segment.

    Per-window accuracy answers "can the model classify a 0.8 ms slice",
    which is not the operational question -- a sensor sees a whole recording
    and needs one answer for it. Windows from one segment are near-duplicates
    of each other, so a per-window score also understates what a real
    deployment could do: 48 weak, correlated votes still beat one.

    This is *not* a second model and adds no training. It reports the same
    predictions grouped by recording, so it must be read as a different
    question about the same model, not a better score for the same question.

    Ties are broken toward the lowest class index (deterministic), and the
    tie count is returned so a result resting on coin-flips is visible rather
    than hidden.

    Returns a `classification_report` over segments, plus `n_segments`,
    `n_ties`, and `windows_per_segment`.
    """
    if not (len(y_true) == len(y_pred) == len(segment_ids)):
        raise ValueError("y_true, y_pred and segment_ids must be the same length")

    votes: dict[str, np.ndarray] = {}
    truth: dict[str, int] = {}
    counts: dict[str, int] = defaultdict(int)
    for actual, predicted, segment in zip(y_true, y_pred, segment_ids):
        if segment not in votes:
            votes[segment] = np.zeros(len(classes), dtype=np.int64)
            truth[segment] = int(actual)
        votes[segment][int(predicted)] += 1
        counts[segment] += 1

    order = list(votes)
    segment_pred = []
    n_ties = 0
    for segment in order:
        tally = votes[segment]
        winner = int(tally.argmax())
        if int((tally == tally[winner]).sum()) > 1:
            n_ties += 1
        segment_pred.append(winner)
    segment_true = [truth[segment] for segment in order]

    report = classification_report(segment_true, segment_pred, classes)
    report["n_segments"] = len(order)
    report["n_ties"] = n_ties
    report["windows_per_segment"] = sorted(set(counts.values()))
    return report


def format_report(report: dict) -> str:
    """Render a `classification_report` result as a fixed-width text table."""
    classes = report["classes"]
    width = max([len(name) for name in classes] + [len("class")])
    lines = [
        f"{'class'.ljust(width)}  {'prec':>6} {'recall':>7} {'f1':>6} {'support':>8}",
        "-" * (width + 31),
    ]
    for name in classes:
        row = report["per_class"][name]
        lines.append(
            f"{name.ljust(width)}  {row['precision']:6.3f} {row['recall']:7.3f} "
            f"{row['f1']:6.3f} {row['support']:8d}"
        )
    lines.append("-" * (width + 31))
    lines.append(
        f"{'macro'.ljust(width)}  {report['macro']['precision']:6.3f} "
        f"{report['macro']['recall']:7.3f} {report['macro']['f1']:6.3f} "
        f"{report['n_samples']:8d}"
    )
    lines.append(
        f"{'weighted'.ljust(width)}  {report['weighted']['precision']:6.3f} "
        f"{report['weighted']['recall']:7.3f} {report['weighted']['f1']:6.3f} "
        f"{report['n_samples']:8d}"
    )
    lines.append("")
    lines.append(f"accuracy          {report['accuracy']:.4f}")
    lines.append(f"balanced accuracy {report['balanced_accuracy']:.4f}")
    return "\n".join(lines)


def format_confusion_matrix(report: dict) -> str:
    """Render the confusion matrix with class labels (rows = true)."""
    classes = report["classes"]
    matrix = report["confusion_matrix"]
    width = max(len(name) for name in classes)
    cell = max(6, max((len(str(v)) for row in matrix for v in row), default=1) + 1)
    header = " " * (width + 2) + "".join(f"{i:>{cell}}" for i in range(len(classes)))
    lines = ["rows = true, cols = predicted (by class index)", header]
    for i, name in enumerate(classes):
        lines.append(
            f"{name.ljust(width)} {i:>1} " + "".join(f"{v:>{cell}}" for v in matrix[i])
        )
    return "\n".join(lines)
