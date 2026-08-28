"""Tests for the visual detector's ModalityOutput contract.

The load-bearing behaviour is the collapse from a detection *set* to a single
presence decision: fusion consumes one label per observation, and Layer 3
must speak the same vocabulary as RF and acoustic (project rule 4).
"""

from __future__ import annotations

import numpy as np
import pytest

from src.common.schema import ModalityOutput
from src.visual.detector import CLASSES, MODALITY, VisualDetector


class FakeBoxes:
    def __init__(self, rows):
        import torch

        self.xyxy = torch.tensor([r[0] for r in rows], dtype=torch.float32) if rows \
            else torch.zeros((0, 4))
        self.conf = torch.tensor([r[1] for r in rows], dtype=torch.float32) if rows \
            else torch.zeros((0,))
        self.cls = torch.tensor([r[2] for r in rows], dtype=torch.float32) if rows \
            else torch.zeros((0,))


class FakeResult:
    def __init__(self, rows):
        self.boxes = FakeBoxes(rows)


class FakeModel:
    """Stands in for ultralytics YOLO so tests stay fast and offline."""

    def __init__(self, rows):
        self.rows = rows
        self.names = {0: "UAV"}
        self.calls = 0

    def predict(self, image, **kwargs):
        self.calls += 1
        return [FakeResult(self.rows)]


def make_detector(rows, conf_threshold=0.25):
    return VisualDetector(
        model=FakeModel(rows), imgsz=640, conf_threshold=conf_threshold,
        weights_source="test", class_names={0: "UAV"},
    )


IMAGE = np.zeros((480, 640, 3), dtype=np.uint8)


def test_classes_match_the_other_layers():
    """RF and acoustic emit no_drone/drone; fusion needs one vocabulary."""
    assert CLASSES == ["no_drone", "drone"]


def test_detection_yields_drone_label():
    detector = make_detector([([10, 10, 50, 50], 0.9, 0)])
    out = detector.detect(IMAGE)
    assert isinstance(out, ModalityOutput)
    assert out.modality == MODALITY
    assert out.class_label == "drone"


def test_no_detection_yields_no_drone_label():
    out = make_detector([]).detect(IMAGE)
    assert out.class_label == "no_drone"


def test_confidence_is_the_best_box_score():
    detector = make_detector([([0, 0, 5, 5], 0.42, 0), ([9, 9, 20, 20], 0.87, 0)])
    assert make_detector([]).detect(IMAGE).confidence == pytest.approx(0.75)
    assert detector.detect(IMAGE).confidence == pytest.approx(0.87)


def test_absence_confidence_reads_as_confidence_in_the_reported_label():
    """A no_drone verdict must not report the drone score -- confidence
    always describes the label actually emitted."""
    out = make_detector([], conf_threshold=0.3).detect(IMAGE)
    assert out.class_label == "no_drone"
    assert out.confidence == pytest.approx(0.7)


def test_confidence_stays_a_probability():
    for conf in (0.0, 0.5, 1.0):
        out = make_detector([([0, 0, 1, 1], conf, 0)]).detect(IMAGE)
        assert 0.0 <= out.confidence <= 1.0


def test_boxes_are_preserved_in_metadata():
    """Localisation is the one thing this layer offers that RF and acoustic
    cannot; collapsing to a label must not discard it."""
    detector = make_detector([([10, 20, 30, 40], 0.8, 0)])
    meta = detector.detect(IMAGE).metadata
    assert meta["n_detections"] == 1
    assert meta["detections"][0]["xyxy"] == [10.0, 20.0, 30.0, 40.0]
    assert meta["detections"][0]["class"] == "UAV"


def test_multiple_boxes_all_reported():
    detector = make_detector([([0, 0, 5, 5], 0.5, 0), ([6, 6, 9, 9], 0.6, 0)])
    assert detector.detect(IMAGE).metadata["n_detections"] == 2


def test_metadata_records_inference_settings():
    meta = make_detector([]).detect(IMAGE).metadata
    assert meta["imgsz"] == 640 and meta["conf_threshold"] == 0.25


def test_image_shape_is_recorded_for_arrays():
    assert make_detector([]).detect(IMAGE).metadata["image_shape"] == [480, 640, 3]


def test_source_is_passed_through():
    out = make_detector([]).detect(IMAGE, source="cam1/frame_007.jpg")
    assert out.metadata["source"] == "cam1/frame_007.jpg"


def test_timestamp_is_passed_through():
    assert make_detector([]).detect(IMAGE, timestamp=1234.5).timestamp == 1234.5


def test_latency_covers_the_whole_path():
    assert make_detector([]).detect(IMAGE).latency_ms > 0.0


def test_weights_source_is_recorded():
    """A benchmark run on un-finetuned weights must be self-identifying."""
    detector = VisualDetector(FakeModel([]), 640, 0.25,
                              weights_source="coco_pretrained_not_finetuned")
    assert detector.detect(IMAGE).metadata["weights"] == "coco_pretrained_not_finetuned"
