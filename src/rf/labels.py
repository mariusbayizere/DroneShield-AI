"""DroneRF BUI (Binary Unique Identifier) decoding and label mapping.

The DroneRF dataset encodes each recording's ground truth in its filename.
Per Al-Sa'd et al., *DroneRF dataset: A dataset of drones for RF-based
detection, classification and identification* (Data in Brief, 2019), the BUI
is a 5-bit code built as `L = log2(E) + log2(D) + log2(F)` bits, where
E = 2 experiment types (drone present / background only), D = 3 drone models,
and F = 4 flight modes:

    bit 0      : drone present (0 = background RF only, 1 = drone present)
    bits 1-2   : drone model   (00 = Bebop, 01 = AR, 10 = Phantom)
    bits 3-4   : flight mode   (00..11 -> mode 1..4)

Example from the paper: BUI ``11010`` is "Phantom drone with flight mode
number 3", and the third segment of its upper spectrum half is the file
``11010H3.csv``. Decoding ``11010`` with the scheme above gives
present=1, model=10 (Phantom), mode=10 (index 2 -> mode 3), which matches.

We decode BUIs *structurally* rather than against a hardcoded whitelist, so
whatever subset of codes the real download actually contains is handled. The
public release is generally reported as 10 distinct BUIs (background, four
Bebop modes, four AR modes, one Phantom mode), but nothing here depends on
that.

Flight-mode names follow the paper's four modes: on-and-connected, hovering,
flying without video, flying with video.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

BUI_PATTERN = re.compile(r"^[01]{5}$")

DRONE_MODELS: dict[str, str] = {
    "00": "bebop",
    "01": "ar",
    "10": "phantom",
}

FLIGHT_MODES: dict[int, str] = {
    1: "connected",
    2: "hovering",
    3: "flying",
    4: "flying_video",
}

NO_DRONE_LABEL = "no_drone"

#: Supported classification tasks, coarse to fine.
TASKS = ("binary", "drone_type", "flight_mode")


@dataclass(frozen=True)
class BUIInfo:
    """Decoded meaning of a 5-bit DroneRF BUI code."""

    bui: str
    drone_present: bool
    model: str | None  # "bebop" | "ar" | "phantom" | None when no drone
    mode_index: int | None  # 1..4, None when no drone

    @property
    def mode_name(self) -> str | None:
        if self.mode_index is None:
            return None
        return FLIGHT_MODES.get(self.mode_index, f"mode{self.mode_index}")


def decode_bui(bui: str) -> BUIInfo:
    """Decode a 5-bit BUI string into drone presence, model, and flight mode.

    Raises:
        ValueError: if `bui` is not 5 binary characters, or names a drone
            model bit pattern that the dataset does not define (``11``).
    """
    if not BUI_PATTERN.match(bui):
        raise ValueError(f"BUI must be 5 binary characters, got {bui!r}")

    if bui[0] == "0":
        # Background-RF experiment: the remaining bits carry no drone meaning.
        return BUIInfo(bui=bui, drone_present=False, model=None, mode_index=None)

    model_bits = bui[1:3]
    if model_bits not in DRONE_MODELS:
        raise ValueError(
            f"BUI {bui!r} has undefined drone-model bits {model_bits!r} "
            f"(expected one of {sorted(DRONE_MODELS)})"
        )
    mode_index = int(bui[3:5], 2) + 1
    return BUIInfo(
        bui=bui,
        drone_present=True,
        model=DRONE_MODELS[model_bits],
        mode_index=mode_index,
    )


def label_for_bui(bui: str, task: str) -> str:
    """Map a BUI to its class label under the given classification task.

    Tasks:
        binary:      no_drone | drone
        drone_type:  no_drone | bebop | ar | phantom
        flight_mode: no_drone | <model>_<mode>, e.g. "bebop_hovering"
    """
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}, expected one of {TASKS}")

    info = decode_bui(bui)
    if not info.drone_present:
        return NO_DRONE_LABEL
    if task == "binary":
        return "drone"
    if task == "drone_type":
        assert info.model is not None
        return info.model
    assert info.model is not None
    return f"{info.model}_{info.mode_name}"


def canonical_label_order(task: str) -> list[str]:
    """Full canonical label ordering for a task (superset of what may exist).

    Used only to give observed labels a stable, human-sensible index order.
    The actual class list a model is trained on is derived from the labels
    present in the data and stored in the checkpoint — see `train_rf.py`.
    """
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}, expected one of {TASKS}")
    if task == "binary":
        return [NO_DRONE_LABEL, "drone"]
    if task == "drone_type":
        return [NO_DRONE_LABEL, "bebop", "ar", "phantom"]
    labels = [NO_DRONE_LABEL]
    for model in ("bebop", "ar", "phantom"):
        for mode_index in sorted(FLIGHT_MODES):
            labels.append(f"{model}_{FLIGHT_MODES[mode_index]}")
    return labels


def order_labels(labels: set[str] | list[str], task: str) -> list[str]:
    """Sort observed labels into canonical order; unknown labels go last."""
    canonical = canonical_label_order(task)
    rank = {name: i for i, name in enumerate(canonical)}
    return sorted(set(labels), key=lambda name: (rank.get(name, len(rank)), name))
