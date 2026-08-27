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


# ------------------------------------------------- binary presence collapse

from src.rf.metrics import binary_presence_report, format_binary_report  # noqa: E402

BINARY_CLASSES = ["no_drone", "bebop", "ar", "phantom"]


def test_binary_presence_counts_any_drone_as_positive():
    """A Bebop window called AR is still a correct *detection* -- that is the
    whole point of reporting presence separately from identification."""
    y_true = [1, 1, 2, 2]          # all drones
    y_pred = [2, 2, 1, 1]          # all wrong type, all still drones
    r = binary_presence_report(y_true, y_pred, BINARY_CLASSES)
    assert r["true_positive"] == 4
    assert r["false_negative"] == 0
    assert r["recall"] == 1.0
    assert r["f1"] == 1.0


def test_binary_presence_scores_a_perfect_split():
    y_true = [0, 0, 1, 3]
    y_pred = [0, 0, 1, 3]
    r = binary_presence_report(y_true, y_pred, BINARY_CLASSES)
    assert r["accuracy"] == 1.0
    assert r["specificity"] == 1.0
    assert r["true_negative"] == 2 and r["true_positive"] == 2


def test_binary_presence_separates_misses_from_false_alarms():
    y_true = [0, 1, 1, 0]
    y_pred = [1, 0, 1, 0]
    r = binary_presence_report(y_true, y_pred, BINARY_CLASSES)
    assert r["false_positive"] == 1   # background called a drone
    assert r["false_negative"] == 1   # drone called background
    assert r["true_positive"] == 1
    assert r["true_negative"] == 1
    assert r["n_samples"] == 4


def test_binary_presence_returns_none_without_a_negative_class():
    """flight_mode-style class lists that lack `no_drone` have nothing to
    collapse against, and must not silently invent a result."""
    assert binary_presence_report([0, 1], [0, 1], ["bebop", "ar"]) is None


def test_binary_presence_is_all_negative_safe():
    r = binary_presence_report([0, 0], [0, 0], BINARY_CLASSES)
    assert r["true_negative"] == 2
    assert r["recall"] == 0.0 and r["f1"] == 0.0   # no positives to find


def test_format_binary_report_mentions_the_key_figures():
    r = binary_presence_report([0, 1, 1], [0, 1, 1], BINARY_CLASSES)
    text = format_binary_report(r)
    assert "Binary presence detection" in text
    assert "specificity" in text
    assert "F1" in text


# --------------------------------------------------- per-segment voting

from src.rf.metrics import segment_vote_report  # noqa: E402


def test_segment_vote_takes_the_majority():
    """A segment whose windows mostly vote correctly is counted correct,
    even though individual windows are wrong."""
    y_true = [1, 1, 1, 1, 1]
    y_pred = [1, 1, 1, 2, 2]          # 3-2 majority for the right class
    segs = ["s0"] * 5
    r = segment_vote_report(y_true, y_pred, segs, BINARY_CLASSES)
    assert r["n_segments"] == 1
    assert r["accuracy"] == 1.0
    assert r["n_ties"] == 0


def test_segment_vote_can_be_wrong_when_the_majority_is_wrong():
    y_true = [1, 1, 1]
    y_pred = [2, 2, 1]
    r = segment_vote_report(y_true, y_pred, ["s0"] * 3, BINARY_CLASSES)
    assert r["accuracy"] == 0.0


def test_segment_vote_groups_independently():
    y_true = [1, 1, 2, 2]
    y_pred = [1, 1, 2, 2]
    r = segment_vote_report(y_true, y_pred, ["a", "a", "b", "b"], BINARY_CLASSES)
    assert r["n_segments"] == 2
    assert r["accuracy"] == 1.0


def test_segment_vote_counts_ties():
    """A 50/50 split is a coin flip; the count must surface, not hide."""
    y_true = [1, 1]
    y_pred = [1, 2]
    r = segment_vote_report(y_true, y_pred, ["s0", "s0"], BINARY_CLASSES)
    assert r["n_ties"] == 1


def test_segment_vote_beats_per_window_when_errors_are_scattered():
    """The whole point: scattered minority errors vanish under voting."""
    y_true, y_pred, segs = [], [], []
    for s in range(4):
        for w in range(5):
            y_true.append(1)
            y_pred.append(1 if w < 3 else 2)   # 60% per-window correct
            segs.append(f"s{s}")
    per_window = sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)
    r = segment_vote_report(y_true, y_pred, segs, BINARY_CLASSES)
    assert per_window == 0.6
    assert r["accuracy"] == 1.0            # every segment votes correctly


def test_segment_vote_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        segment_vote_report([1, 1], [1], ["a", "a"], BINARY_CLASSES)


def test_segment_vote_records_windows_per_segment():
    r = segment_vote_report([1] * 6, [1] * 6, ["a"] * 3 + ["b"] * 3, BINARY_CLASSES)
    assert r["windows_per_segment"] == [3]
