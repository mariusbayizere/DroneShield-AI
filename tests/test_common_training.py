"""Tests for the shared training helpers.

Both behaviours here exist because Phase 1 got them wrong first: a checkpoint
that only reached disk after the final epoch, and inverse-frequency class
weights aggressive enough to make training oscillate between collapsed
solutions.
"""

from __future__ import annotations

import pytest
import torch

from src.common.training import (
    class_weights_for,
    resolve_weight_mode,
    save_checkpoint,
)

CLASSES = ["no_drone", "drone"]
IMBALANCED = {"no_drone": 100, "drone": 900}


def test_none_mode_returns_no_weights():
    assert class_weights_for(IMBALANCED, CLASSES, "none") is None


def test_inverse_favours_the_rare_class():
    w = class_weights_for(IMBALANCED, CLASSES, "inverse")
    assert w[0] > w[1]
    assert pytest.approx(float(w.mean()), rel=1e-6) == 1.0


def test_sqrt_keeps_order_but_compresses_the_spread():
    inverse = class_weights_for(IMBALANCED, CLASSES, "inverse")
    sqrt = class_weights_for(IMBALANCED, CLASSES, "sqrt")
    assert sqrt[0] > sqrt[1]  # rare class still weighted up
    assert (sqrt.max() / sqrt.min()) < (inverse.max() / inverse.min())
    assert pytest.approx(float(sqrt.mean()), rel=1e-6) == 1.0


def test_balanced_counts_give_near_equal_weights():
    w = class_weights_for({"no_drone": 500, "drone": 500}, CLASSES, "sqrt")
    assert abs(float(w[0]) - float(w[1])) < 1e-6


def test_missing_class_does_not_divide_by_zero():
    w = class_weights_for({"no_drone": 10}, CLASSES, "sqrt")
    assert torch.isfinite(w).all()


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="class weighting mode"):
        class_weights_for(IMBALANCED, CLASSES, "bogus")


def test_legacy_boolean_config_resolves():
    assert resolve_weight_mode(True) == "inverse"
    assert resolve_weight_mode(False) == "none"
    assert resolve_weight_mode("sqrt") == "sqrt"


def test_save_checkpoint_roundtrips(tmp_path):
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, {"best_epoch": 3, "state_dict": {"w": torch.zeros(2)}})
    assert torch.load(path, weights_only=False)["best_epoch"] == 3


def test_save_checkpoint_creates_parents(tmp_path):
    path = tmp_path / "a" / "b" / "ckpt.pt"
    save_checkpoint(path, {"best_epoch": 1})
    assert path.exists()


def test_save_checkpoint_leaves_no_temp_behind(tmp_path):
    """The write is temp-file + rename; a stray .tmp would mean a partial
    write could survive a crash and later load as garbage."""
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, {"best_epoch": 1})
    assert [p.name for p in tmp_path.iterdir()] == ["ckpt.pt"]


def test_save_checkpoint_overwrites_in_place(tmp_path):
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, {"best_epoch": 1, "training_complete": False})
    save_checkpoint(path, {"best_epoch": 9, "training_complete": True})
    loaded = torch.load(path, weights_only=False)
    assert loaded["best_epoch"] == 9 and loaded["training_complete"] is True
