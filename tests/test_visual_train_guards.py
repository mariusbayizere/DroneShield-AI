"""Tests for the training script's resolution guard.

DUT drones are small -- median training box 13.9 px at imgsz 640, 81% of
boxes under 32 px. Lowering imgsz is the obvious way to buy speed on a CPU
target and it is precisely the change that would silently destroy the metric
being reported, so the script has to say so rather than quietly comply.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_visual.py"


def load_script():
    spec = importlib.util.spec_from_file_location("train_visual", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


train_visual = load_script()


def test_low_resolution_is_flagged_as_destructive():
    """320 puts the median drone at 7px, below the stride-8 cell."""
    warning = train_visual.warn_if_resolution_destroys_small_objects(320)
    assert warning is not None
    assert "below the stride-8" in warning


def test_marginal_resolution_is_flagged_as_degrading():
    warning = train_visual.warn_if_resolution_destroys_small_objects(640)
    assert warning is not None
    assert "materially worse" in warning


def test_high_resolution_is_not_flagged():
    assert train_visual.warn_if_resolution_destroys_small_objects(1280) is None


def test_warning_reports_the_actual_pixel_size():
    """The message has to carry the number, not just an opinion."""
    warning = train_visual.warn_if_resolution_destroys_small_objects(320)
    expected = f"{train_visual.MEDIAN_BOX_FRACTION * 320:.1f}px"
    assert expected in warning


def test_median_box_fraction_matches_the_measured_dataset():
    """Guard against the constant drifting from the value measured on train.

    sqrt(median normalized box area) = 13.9/640 on the DUT train split.
    """
    assert train_visual.MEDIAN_BOX_FRACTION == pytest.approx(13.9 / 640, abs=5e-4)


def test_stride_matches_yolov8_finest_feature_map():
    assert train_visual.FINEST_STRIDE == 8
