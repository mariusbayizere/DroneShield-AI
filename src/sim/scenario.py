"""Scenario configuration: the site a simulated flight happens at.

# SIMULATION DATA -- not field validated
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Scenario:
    """A protected site and the conditions over it.

    The asset sits at the origin, so every trajectory's geometry is already
    expressed relative to the thing being defended -- which is what the intent
    archetypes and the Phase 6 features both care about.
    """

    protected_radius_m: float = 200.0
    approach_radius_m: float = 800.0     # where an inbound flight is first seen
    duration_s: float = 120.0
    sample_rate_hz: float = 10.0
    #: Steady wind in ENU m/s. A real disturbance, not noise: it biases the
    #: whole flight and the controller must fight it.
    wind_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if self.sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive")
        if self.duration_s <= 0:
            raise ValueError("duration_s must be positive")
        if self.protected_radius_m <= 0 or self.approach_radius_m <= 0:
            raise ValueError("radii must be positive")
        if self.approach_radius_m <= self.protected_radius_m:
            raise ValueError(
                "approach_radius_m must exceed protected_radius_m, otherwise a "
                "flight starts already inside the zone it is approaching"
            )

    @property
    def dt(self) -> float:
        return 1.0 / self.sample_rate_hz

    @property
    def n_steps(self) -> int:
        return int(round(self.duration_s * self.sample_rate_hz))

    def to_dict(self) -> dict[str, Any]:
        return {
            "protected_radius_m": self.protected_radius_m,
            "approach_radius_m": self.approach_radius_m,
            "duration_s": self.duration_s,
            "sample_rate_hz": self.sample_rate_hz,
            "wind_mps": list(self.wind_mps),
            "n_steps": self.n_steps,
        }
