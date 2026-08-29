"""Bayesian-adaptive fusion weights (design document Eq. 3).

# ⚠️ THE MECHANISM IS IMPLEMENTED. THE WEIGHTS ARE NOT CALIBRATED.

# SIMULATION DATA -- not field validated

Eq. 3 proposes adapting each modality's weight to its recent reliability, so
a sensor that has been wrong lately counts for less. Adapting weights requires
knowing **whether each modality was right**, which requires ground truth for
real events. This project has no synchronized multi-modal recordings and
therefore no such outcomes (see `docs/phase4_fusion.md`).

So what exists here is the *update rule*, driven by observations a caller
supplies. Its priors are **arbitrary defaults, not fitted values**:

    Beta(alpha0=1, beta0=1)  -- a uniform prior, i.e. "we know nothing"

Every result carries `calibrated: False` and the count of real outcomes seen
(zero, unless a caller feeds some in). **A weight produced by this class is
not evidence about the sensor.** Calibrating it needs field incident data:
recorded events, per-modality decisions, and adjudicated truth.

Nothing in the current pipeline calls this. `FusionEngine` uses fixed weights.
This is here so the mechanism is written, reviewed and tested against its own
arithmetic -- not so it can be switched on and quietly believed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.fusion.adapters import ACOUSTIC, RF, VISUAL

UNCALIBRATED_NOTICE = (
    "UNCALIBRATED: priors are arbitrary defaults, not fitted to any data. "
    "Calibration requires real field incidents with adjudicated ground truth."
)


@dataclass
class ModalityReliability:
    """Beta posterior over one modality's probability of being correct.

    Beta-Bernoulli conjugacy: each correct call increments alpha, each
    incorrect one increments beta, and the posterior mean alpha/(alpha+beta)
    is the reliability estimate. With the uniform Beta(1,1) prior and no
    observations that mean is 0.5 -- which is a statement of ignorance, not a
    measurement that the sensor is a coin flip.
    """

    alpha: float = 1.0
    beta: float = 1.0
    observations: int = 0

    def update(self, was_correct: bool) -> None:
        if was_correct:
            self.alpha += 1.0
        else:
            self.beta += 1.0
        self.observations += 1

    @property
    def reliability(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def calibrated(self) -> bool:
        """True only once real outcomes have been supplied."""
        return self.observations > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "beta": self.beta,
            "observations": self.observations,
            "reliability": round(self.reliability, 6),
            "calibrated": self.calibrated,
        }


@dataclass
class AdaptiveWeights:
    """Reliability-scaled fusion weights. Mechanism only -- see module docs."""

    base_weights: dict[str, float]
    reliabilities: dict[str, ModalityReliability] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in (RF, ACOUSTIC, VISUAL):
            self.reliabilities.setdefault(name, ModalityReliability())

    def observe(self, modality: str, was_correct: bool) -> None:
        """Record one adjudicated outcome for a modality.

        Callers must only pass outcomes established against real ground truth.
        Feeding it the fusion engine's own guesses would be circular and would
        manufacture confidence out of nothing.
        """
        if modality not in self.reliabilities:
            raise ValueError(f"unknown modality {modality!r}")
        self.reliabilities[modality].update(was_correct)

    @property
    def calibrated(self) -> bool:
        return any(r.calibrated for r in self.reliabilities.values())

    def weights(self) -> dict[str, float]:
        """Base weight scaled by posterior reliability, renormalized.

        With the uniform prior and no observations every reliability is 0.5,
        the scaling is uniform, and this returns the base weights unchanged --
        so an uncalibrated adaptive engine behaves exactly like the fixed one.
        That is deliberate: switching it on must not silently change results
        until real outcomes exist.
        """
        scaled = {
            name: self.base_weights.get(name, 0.0) * r.reliability
            for name, r in self.reliabilities.items()
        }
        total = sum(scaled.values())
        if total <= 0:
            return dict(self.base_weights)
        base_mass = sum(self.base_weights.get(n, 0.0) for n in self.reliabilities)
        return {name: value / total * base_mass for name, value in scaled.items()}

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_weights": self.base_weights,
            "current_weights": {k: round(v, 6) for k, v in self.weights().items()},
            "reliabilities": {k: v.to_dict() for k, v in self.reliabilities.items()},
            "calibrated": self.calibrated,
            "status": UNCALIBRATED_NOTICE,
        }
