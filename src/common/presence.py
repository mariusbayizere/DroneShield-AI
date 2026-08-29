"""Canonical presence probability shared by every detection modality.

**Why this exists.** `ModalityOutput.confidence` is confidence *in the label
that was emitted*. For a `no_drone` prediction it is therefore evidence of
ABSENCE. Feeding it into the fusion sum `T = a*R + b*A + c*V` inverts the
meaning: three detectors all confidently reporting "nothing there" produce a
high threat score.

A live run of the real checkpoints on noise made this concrete -- rf 0.605,
acoustic 0.9825, visual 0.75, all with `class_label == "no_drone"`, which
would have fused to T = 0.68.

So every modality publishes `metadata["presence_probability"]`: **P(a drone is
present)**, independent of which label won. Fusion reads only that.

These are model scores, not calibrated probabilities -- no modality has been
calibrated against held-out data, and a softmax of 0.9 does not mean 90% of
such cases contain a drone.
"""

from __future__ import annotations

from typing import Mapping

#: The one label that means "nothing there". Shared by every modality's
#: vocabulary: rf uses [no_drone, bebop, ar, phantom] for `drone_type`,
#: acoustic and visual use [no_drone, drone].
NO_DRONE_LABEL = "no_drone"


def presence_probability_from(probabilities: Mapping[str, float]) -> float:
    """P(drone present) from a full class-probability mapping.

    Computed as `1 - P(no_drone)` rather than by summing the drone classes, so
    it stays correct for any task's vocabulary -- binary, drone_type or
    flight_mode -- without the caller needing to know which classes are drones.

    A distribution with no `no_drone` entry is treated as all-drone (1.0);
    that is the honest reading of a vocabulary containing no absence class.
    """
    if not probabilities:
        raise ValueError("empty probability mapping")
    return float(max(0.0, min(1.0, 1.0 - probabilities.get(NO_DRONE_LABEL, 0.0))))
