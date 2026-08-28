"""Training helpers shared across detection modules.

Phase 1 learned two things the hard way and both belong somewhere reusable:

* **Checkpoints must reach disk as soon as they improve.** The first RF run
  held the best state in memory and wrote once after all 15 epochs, so a
  crash at epoch 14 would have discarded ~2 hours of compute.
* **Inverse-frequency class weights are too aggressive** on an imbalanced
  set: they let a small logit shift flip the rare classes wholesale, and the
  run oscillated between collapsed solutions while train loss fell smoothly.
  `sqrt` keeps the ordering but halves the spread.

`scripts/train_rf.py` keeps its own inline copies of these rather than
importing from here. That is deliberate: Phase 1's results are committed and
pushed, and rewriting its training path to prove a refactor risks changing
numbers that are already published.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch

CLASS_WEIGHT_MODES = ("none", "inverse", "sqrt")


def class_weights_for(
    counts: Mapping[str, int], classes: Sequence[str], mode: str = "sqrt"
) -> torch.Tensor | None:
    """Loss class weights normalized to mean 1, or None for `mode="none"`."""
    if mode == "none":
        return None
    if mode not in CLASS_WEIGHT_MODES:
        raise ValueError(f"class weighting mode must be one of {CLASS_WEIGHT_MODES}, got {mode!r}")
    freq = np.array([max(counts.get(name, 0), 1) for name in classes], dtype=np.float64)
    weights = freq.sum() / (len(classes) * freq)
    if mode == "sqrt":
        weights = np.sqrt(weights)
    return torch.tensor(weights / weights.mean(), dtype=torch.float32)


def resolve_weight_mode(configured) -> str:
    """Accept a legacy boolean config as well as the named modes."""
    if isinstance(configured, bool):
        return "inverse" if configured else "none"
    return str(configured)


def save_checkpoint(path: str | Path, payload: dict) -> None:
    """Write a checkpoint atomically (temp file + rename).

    Training runs for tens of minutes on the CPU target, so a crash or
    unclean shutdown mid-write must not leave a truncated .pt that later
    loads as garbage.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
