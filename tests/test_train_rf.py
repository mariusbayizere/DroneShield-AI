"""Tests for the training script's loss weighting and checkpoint persistence.

These cover the two things the first real DroneRF run got wrong: an
inverse-frequency loss weight strong enough to swing the decision boundary
every epoch, and a checkpoint that only reached disk after the final epoch.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_rf.py"


def load_train_module():
    spec = importlib.util.spec_from_file_location("train_rf", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


train_rf = load_train_module()


class FakeDataset:
    """Just the label_counts() surface class_weights_for uses."""

    def __init__(self, counts):
        self._counts = counts

    def label_counts(self):
        return self._counts


# DroneRF's real train-split counts.
DRONERF_COUNTS = {"no_drone": 864, "bebop": 1728, "ar": 1696, "phantom": 448}
CLASSES = ["no_drone", "bebop", "ar", "phantom"]


# ------------------------------------------------------------ weighting


def test_none_mode_returns_no_weights():
    assert train_rf.class_weights_for(FakeDataset(DRONERF_COUNTS), CLASSES, "none") is None


def test_inverse_weighting_favours_the_rare_class():
    w = train_rf.class_weights_for(FakeDataset(DRONERF_COUNTS), CLASSES, "inverse")
    phantom, bebop = w[CLASSES.index("phantom")], w[CLASSES.index("bebop")]
    assert phantom > bebop
    assert pytest.approx(float(w.mean()), rel=1e-6) == 1.0


def test_sqrt_weighting_keeps_order_but_compresses_the_ratio():
    """The point of sqrt mode: rare classes still count for more, but not so
    much more that a small logit shift flips them wholesale."""
    ds = FakeDataset(DRONERF_COUNTS)
    inv = train_rf.class_weights_for(ds, CLASSES, "inverse")
    sqrt = train_rf.class_weights_for(ds, CLASSES, "sqrt")

    # same ordering
    assert torch.argsort(inv).tolist() == torch.argsort(sqrt).tolist()
    # strictly gentler spread
    assert (sqrt.max() / sqrt.min()) < (inv.max() / inv.min())
    assert pytest.approx(float(sqrt.mean()), rel=1e-6) == 1.0


def test_unknown_weighting_mode_is_rejected():
    with pytest.raises(ValueError, match="class weighting mode"):
        train_rf.class_weights_for(FakeDataset(DRONERF_COUNTS), CLASSES, "bogus")


def test_legacy_boolean_config_still_resolves():
    assert train_rf.resolve_weight_mode(True) == "inverse"
    assert train_rf.resolve_weight_mode(False) == "none"
    assert train_rf.resolve_weight_mode("sqrt") == "sqrt"


# ---------------------------------------------------------- checkpoints


def test_save_checkpoint_roundtrips(tmp_path):
    path = tmp_path / "ckpt.pt"
    train_rf.save_checkpoint(path, {"state_dict": {"w": torch.zeros(3)}, "best_epoch": 4})
    loaded = torch.load(path, weights_only=False)
    assert loaded["best_epoch"] == 4


def test_save_checkpoint_creates_parent_directory(tmp_path):
    path = tmp_path / "nested" / "dir" / "ckpt.pt"
    train_rf.save_checkpoint(path, {"best_epoch": 1})
    assert path.exists()


def test_save_checkpoint_leaves_no_temp_file(tmp_path):
    """The write goes via a temp file and a rename; the temp must not survive."""
    path = tmp_path / "ckpt.pt"
    train_rf.save_checkpoint(path, {"best_epoch": 1})
    assert list(tmp_path.iterdir()) == [path]


def test_save_checkpoint_overwrites_previous_epoch(tmp_path):
    """Per-epoch persistence rewrites the same path as the model improves."""
    path = tmp_path / "ckpt.pt"
    train_rf.save_checkpoint(path, {"best_epoch": 2, "training_complete": False})
    train_rf.save_checkpoint(path, {"best_epoch": 7, "training_complete": True})
    loaded = torch.load(path, weights_only=False)
    assert loaded["best_epoch"] == 7
    assert loaded["training_complete"] is True
