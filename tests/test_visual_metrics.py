"""Tests for hand-rolled detection metrics.

These exist because `eval_visual.py` uses this code to score both the trained
model and a trivial baseline. If the AP implementation is wrong, the
comparison that makes the headline number interpretable is wrong too -- so
the properties that matter are checked against hand-computable cases.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.visual.metrics import average_precision, iou_matrix, mean_average_precision


# --- IoU -----------------------------------------------------------------


def test_identical_boxes_have_iou_one():
    assert iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10]])[0, 0] == pytest.approx(1.0)


def test_disjoint_boxes_have_iou_zero():
    assert iou_matrix([[0, 0, 10, 10]], [[20, 20, 30, 30]])[0, 0] == pytest.approx(0.0)


def test_half_overlap_iou_is_hand_checkable():
    """Two 10x10 boxes offset by 5 in x: intersection 50, union 150."""
    value = iou_matrix([[0, 0, 10, 10]], [[5, 0, 15, 10]])[0, 0]
    assert value == pytest.approx(50 / 150)


def test_touching_boxes_do_not_overlap():
    assert iou_matrix([[0, 0, 10, 10]], [[10, 0, 20, 10]])[0, 0] == pytest.approx(0.0)


def test_iou_matrix_shape():
    assert iou_matrix([[0, 0, 1, 1], [2, 2, 3, 3]], [[0, 0, 1, 1]]).shape == (2, 1)


def test_empty_inputs_give_empty_matrix():
    assert iou_matrix(np.zeros((0, 4)), [[0, 0, 1, 1]]).shape == (0, 1)


# --- average precision ---------------------------------------------------


GT = {"a": np.array([[0.0, 0.0, 10.0, 10.0]]), "b": np.array([[0.0, 0.0, 10.0, 10.0]])}


def test_perfect_predictions_score_one():
    predictions = [
        {"image": "a", "box": [0, 0, 10, 10], "score": 0.9},
        {"image": "b", "box": [0, 0, 10, 10], "score": 0.8},
    ]
    result = average_precision(predictions, GT, 0.5)
    assert result["ap"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(1.0)
    assert result["true_positives"] == 2


def test_no_predictions_scores_zero():
    assert average_precision([], GT, 0.5)["ap"] == 0.0


def test_prediction_below_iou_threshold_is_a_false_positive():
    predictions = [{"image": "a", "box": [9, 9, 19, 19], "score": 0.9}]
    result = average_precision(predictions, GT, 0.5)
    assert result["true_positives"] == 0
    assert result["false_positives"] == 1
    assert result["ap"] == pytest.approx(0.0)


def test_duplicate_predictions_on_one_object_count_once():
    """Spraying boxes at one drone must not manufacture recall."""
    predictions = [
        {"image": "a", "box": [0, 0, 10, 10], "score": 0.9},
        {"image": "a", "box": [0, 0, 10, 10], "score": 0.8},
        {"image": "a", "box": [0, 0, 10, 10], "score": 0.7},
    ]
    result = average_precision(predictions, {"a": GT["a"]}, 0.5)
    assert result["true_positives"] == 1
    assert result["false_positives"] == 2


def test_prediction_on_an_image_with_no_ground_truth_is_a_false_positive():
    truth = {"a": GT["a"], "empty": np.zeros((0, 4))}
    predictions = [
        {"image": "a", "box": [0, 0, 10, 10], "score": 0.9},
        {"image": "empty", "box": [0, 0, 10, 10], "score": 0.95},
    ]
    result = average_precision(predictions, truth, 0.5)
    assert result["false_positives"] == 1
    assert result["true_positives"] == 1


def test_confident_false_positive_ranked_first_lowers_ap():
    """AP is rank-sensitive: a wrong box scored highest must cost something."""
    good = [{"image": "a", "box": [0, 0, 10, 10], "score": 0.5}]
    with_fp = good + [{"image": "a", "box": [50, 50, 60, 60], "score": 0.99}]
    assert average_precision(with_fp, {"a": GT["a"]}, 0.5)["ap"] < \
        average_precision(good, {"a": GT["a"]}, 0.5)["ap"]


def test_higher_iou_threshold_is_stricter():
    """A box offset by 1px passes at 0.5 (IoU 81/119 = 0.68) and fails at 0.9."""
    predictions = [{"image": "a", "box": [1, 1, 11, 11], "score": 0.9}]
    truth = {"a": GT["a"]}
    assert average_precision(predictions, truth, 0.5)["ap"] > \
        average_precision(predictions, truth, 0.9)["ap"]


def test_ap_stays_in_unit_range():
    predictions = [
        {"image": "a", "box": [0, 0, 10, 10], "score": 0.9},
        {"image": "b", "box": [3, 3, 13, 13], "score": 0.4},
    ]
    assert 0.0 <= average_precision(predictions, GT, 0.5)["ap"] <= 1.0


def test_no_ground_truth_gives_nan_not_a_misleading_zero():
    result = average_precision([{"image": "a", "box": [0, 0, 1, 1], "score": 1.0}],
                               {"a": np.zeros((0, 4))}, 0.5)
    assert np.isnan(result["ap"])


def test_recall_is_capped_by_missing_detections():
    predictions = [{"image": "a", "box": [0, 0, 10, 10], "score": 0.9}]
    assert average_precision(predictions, GT, 0.5)["recall"] == pytest.approx(0.5)


# --- mAP -----------------------------------------------------------------


def test_map_averages_over_thresholds():
    predictions = [
        {"image": "a", "box": [0, 0, 10, 10], "score": 0.9},
        {"image": "b", "box": [0, 0, 10, 10], "score": 0.9},
    ]
    result = mean_average_precision(predictions, GT)
    assert result["map50_95"] == pytest.approx(1.0)
    assert len(result["per_threshold"]) == 10


def test_map_is_never_above_ap50_for_perfect_boxes():
    """Stricter thresholds can only remove matches, never add them."""
    predictions = [{"image": "a", "box": [1, 1, 11, 11], "score": 0.9},
                   {"image": "b", "box": [0, 0, 10, 10], "score": 0.8}]
    ap50 = average_precision(predictions, GT, 0.5)["ap"]
    assert mean_average_precision(predictions, GT)["map50_95"] <= ap50 + 1e-9
