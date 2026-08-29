"""Alert levels and the threshold bands that map a threat score onto them.

# ⚠️ THE THRESHOLDS ARE NOT CALIBRATED, AND CANNOT BE YET

The bands come from the design document (`alert.thresholds` in
`configs/default.yaml`). **Nothing has ever fitted them to an outcome.**

Choosing an operating threshold normally means picking a point on an ROC curve
-- trading a false-alarm rate against a miss rate at a known cost. That
requires knowing how often the fused score is right, and Phase 4 established
there is no fused accuracy and cannot be one: the three detection layers were
trained on three unsynchronized datasets, so no synchronized ground truth
exists. See `docs/phase4_fusion.md`.

So these numbers are a **proposal carried through faithfully**, not a tuned
operating point. What this module *can* deliver is that the mapping is correct,
stable, explainable and tested. What it cannot deliver is that 0.45 is the
right place to start warning someone.
"""

from __future__ import annotations

from enum import IntEnum

#: Stamped onto every alert this module emits.
UNCALIBRATED_NOTICE = (
    "UNCALIBRATED THRESHOLDS - proposed in the design document, never fitted "
    "to an outcome. No fused accuracy exists (see docs/phase4_fusion.md), so "
    "no ROC curve exists to pick an operating point from."
)


class AlertLevel(IntEnum):
    """Ordered severity. `IntEnum` so comparisons and escalation are unambiguous."""

    BASELINE = 0
    ELEVATED = 1
    HIGH = 2
    CRITICAL = 3
    SWARM_CRITICAL = 4

    @property
    def label(self) -> str:
        return self.name


def band_for(threat_score: float, thresholds: dict[str, float],
             coordinated_swarm: bool = False) -> AlertLevel:
    """Map a threat score onto a level.

    Args:
        threat_score: fused threat in [0, 1].
        thresholds: `baseline_max`, `elevated_max`, `high_max`, `critical_max`.
        coordinated_swarm: whether a coordination signal says this is an actual
            coordinated swarm rather than one drone.

    The top band is named SWARM_CRITICAL in the design document, which
    presupposes a swarm determination. Calling a single drone's high score
    "SWARM_CRITICAL" would be a claim the evidence does not support, so the top
    band resolves to **CRITICAL unless a coordination signal is supplied and
    positive**. Any such signal currently comes from GNN-SIM, which is
    simulation-only (project rule 2), so an escalation to SWARM_CRITICAL
    inherits that status and the alert records it.
    """
    if not 0.0 <= threat_score <= 1.0:
        raise ValueError(f"threat_score {threat_score} outside [0, 1]")

    if threat_score < thresholds["baseline_max"]:
        return AlertLevel.BASELINE
    if threat_score < thresholds["elevated_max"]:
        return AlertLevel.ELEVATED
    if threat_score < thresholds["high_max"]:
        return AlertLevel.HIGH
    if threat_score < thresholds["critical_max"]:
        return AlertLevel.CRITICAL
    return AlertLevel.SWARM_CRITICAL if coordinated_swarm else AlertLevel.CRITICAL


def validate_thresholds(thresholds: dict[str, float]) -> None:
    """Reject a threshold set that is not strictly increasing.

    Out-of-order thresholds would silently make a band unreachable -- an alert
    level that can never fire is worse than a wrong one, because nothing
    surfaces it.
    """
    order = ["baseline_max", "elevated_max", "high_max", "critical_max"]
    missing = [k for k in order if k not in thresholds]
    if missing:
        raise ValueError(f"missing thresholds: {missing}")
    values = [thresholds[k] for k in order]
    for name, value in zip(order, values):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"threshold {name}={value} outside [0, 1]")
    if any(a >= b for a, b in zip(values, values[1:])):
        raise ValueError(
            f"thresholds must strictly increase, got {dict(zip(order, values))}. "
            "A non-increasing set makes at least one alert level unreachable."
        )
