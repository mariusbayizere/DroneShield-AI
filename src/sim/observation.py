"""Turn a true flight path into what a tracker would actually report.

# SIMULATION DATA -- not field validated

Phase 6 will consume *tracks*, not ground truth. A real counter-UAS track has
position error and gaps, and a model trained on noiseless paths would learn
features that vanish the moment it sees real data -- exact curvature, perfectly
smooth speed. So the generator stores both, and the observed track is the
default input.

The noise model is deliberately simple and its parameters are **assumptions**:
nothing here was fitted to a real tracker's error statistics, because no such
measurements exist for this project.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ObservationModel:
    """Position noise and dropout applied to a true path.

    Args:
        position_noise_m: per-axis Gaussian standard deviation. 2 m is a
            plausible order for a short-range track; it is not measured.
        dropout_rate: fraction of samples lost. Real trackers drop frames on
            occlusion and manoeuvre.
        altitude_noise_scale: altitude is typically estimated worse than
            horizontal position, so its noise is scaled up.
    """

    position_noise_m: float = 2.0
    dropout_rate: float = 0.05
    altitude_noise_scale: float = 2.0

    def __post_init__(self) -> None:
        if self.position_noise_m < 0:
            raise ValueError("position_noise_m must be non-negative")
        if not 0.0 <= self.dropout_rate < 1.0:
            raise ValueError("dropout_rate must be in [0, 1)")

    def apply(self, positions: np.ndarray,
              rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Return (observed positions, valid mask).

        Dropped samples are left as NaN rather than interpolated: inventing a
        plausible value would hide the gap from anything downstream, and a
        consumer that cannot handle gaps should fail loudly rather than train
        on fabricated points.
        """
        positions = np.asarray(positions, dtype=np.float64)
        noise = rng.normal(0.0, self.position_noise_m, size=positions.shape)
        noise[:, 2] *= self.altitude_noise_scale
        observed = positions + noise

        valid = rng.random(len(positions)) >= self.dropout_rate
        valid[0] = True   # a track must start somewhere
        valid[-1] = True
        observed[~valid] = np.nan
        return observed, valid

    def to_dict(self) -> dict:
        return {
            "position_noise_m": self.position_noise_m,
            "dropout_rate": self.dropout_rate,
            "altitude_noise_scale": self.altitude_noise_scale,
            "note": "ASSUMED parameters -- not fitted to any real tracker's "
                    "error statistics, which this project does not have",
            "dropout_representation": "NaN, never interpolated",
        }
