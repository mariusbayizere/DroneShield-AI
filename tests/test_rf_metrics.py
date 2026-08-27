"""Classification metrics (src/rf/metrics.py), checked against hand math."""

from __future__ import annotations

import numpy as np
import pytest

from src.rf.metrics import (
    classification_report,
    confusion_matrix,
    format_confusion_matrix,
    format_report,
)

CLASSES = ["no_drone", "bebop", "phantom"]


def test_confusion_matrix_rows_are_true_classes():
    y_true = [0, 0, 1, 1, 2]
    y_pred = [0, 1, 1, 1, 0]
    matrix = confusion_matrix(y_true, y_pred, 3)
    assert matrix.tolist() == [
        [1, 1, 0],  # true 0: one correct, one called 1
        [0, 2, 0],  # true 1: both correct
        [1, 0, 0],  # true 2: called 0
    ]
    assert matrix.sum() == len(y_true)


def test_perfect_predictions_score_one():
    y = [0, 1, 2, 0, 1, 2]
    report = classification_report(y, y, CLASSES)
    assert report["accuracy"] == pytest.approx(1.0)
    assert report["balanced_accuracy"] == pytest.approx(1.0)
    assert report["macro"]["f1"] == pytest.approx(1.0)


def test_metrics_match_hand_computed_values():
    # class 0: TP=1, FP=1, FN=1 -> P=0.5, R=0.5, F1=0.5
    # class 1: TP=2, FP=1, FN=0 -> P=2/3, R=1.0, F1=0.8
    # class 2: TP=0, FP=0, FN=1 -> P=0,   R=0,   F1=0
    report = classification_report([0, 0, 1, 1, 2], [0, 1, 1, 1, 0], CLASSES)

    assert report["accuracy"] == pytest.approx(3 / 5)
    assert report["per_class"]["no_drone"]["precision"] == pytest.approx(0.5)
    assert report["per_class"]["no_drone"]["f1"] == pytest.approx(0.5)
    assert report["per_class"]["bebop"]["precision"] == pytest.approx(2 / 3)
    assert report["per_class"]["bebop"]["recall"] == pytest.approx(1.0)
    assert report["per_class"]["bebop"]["f1"] == pytest.approx(0.8)
    assert report["macro"]["f1"] == pytest.approx((0.5 + 0.8 + 0.0) / 3)
    assert report["balanced_accuracy"] == pytest.approx((0.5 + 1.0 + 0.0) / 3)


def test_never_predicted_class_scores_zero_not_nan():
    """A class the model ignores must drag macro F1 down, not vanish from it."""
    report = classification_report([0, 0, 2], [0, 0, 0], CLASSES)
    assert report["per_class"]["phantom"]["precision"] == 0.0
    assert report["per_class"]["phantom"]["recall"] == 0.0
    assert np.isfinite(report["macro"]["f1"])
    assert report["macro"]["f1"] < 1.0


def test_balanced_accuracy_exposes_majority_class_collapse():
    """Predicting only the majority class looks good on accuracy, bad here."""
    y_true = [0] * 90 + [1] * 10
    y_pred = [0] * 100
    report = classification_report(y_true, y_pred, ["no_drone", "bebop"])
    assert report["accuracy"] == pytest.approx(0.9)
    assert report["balanced_accuracy"] == pytest.approx(0.5)


def test_support_counts_and_totals():
    report = classification_report([0, 0, 1, 2, 2], [0, 0, 1, 2, 2], CLASSES)
    assert report["n_samples"] == 5
    assert report["per_class"]["no_drone"]["support"] == 2
    assert report["per_class"]["phantom"]["support"] == 2
    assert sum(c["support"] for c in report["per_class"].values()) == 5


def test_weighted_average_tracks_support():
    report = classification_report([0] * 9 + [1], [0] * 9 + [0], ["no_drone", "bebop"])
    assert report["weighted"]["recall"] == pytest.approx(0.9)
    assert report["macro"]["recall"] == pytest.approx(0.5)


def test_report_is_json_serializable():
    import json

    report = classification_report([0, 1, 2], [0, 1, 2], CLASSES)
    assert json.loads(json.dumps(report))["classes"] == CLASSES


def test_mismatched_lengths_rejected():
    with pytest.raises(ValueError, match="differ in length"):
        confusion_matrix([0, 1], [0], 2)


def test_out_of_range_class_index_rejected():
    with pytest.raises(ValueError, match="out of range"):
        confusion_matrix([0, 5], [0, 1], 2)


def test_formatters_render_every_class():
    report = classification_report([0, 1, 2], [0, 1, 1], CLASSES)
    text = format_report(report)
    for name in CLASSES:
        assert name in text
    assert "balanced accuracy" in text
    assert "rows = true" in format_confusion_matrix(report)
