"""Alert engine (Layer 8): fused threat scores in, stable operator alerts out.

# ⚠️ UNCALIBRATED THRESHOLDS -- see src/alert/levels.py
# ⚠️ Consumes a fused score that has no validated accuracy (Phase 4)

## What this module can and cannot claim

**Cannot:** that the thresholds are right. Picking an operating point needs an
ROC curve, which needs a fused accuracy, which needs synchronized multi-modal
ground truth this project does not have.

**Can:** that the mapping is correct, that it does not flap, that it explains
itself, and that all of this is tested. Those are real properties and none of
them depend on the thresholds being calibrated.

## Hysteresis is the substantive part

A bare threshold on a noisy score oscillates. A fused score hovering around
0.45 with even a little jitter produces HIGH, ELEVATED, HIGH, ELEVATED... --
an operator learns to ignore the system within minutes, which is worse than no
alert at all.

Two mechanisms prevent that, and they are deliberately **asymmetric**:

* **Escalation needs `escalate_after` consecutive observations** at or above
  the higher level. Small, so a real threat is not delayed.
* **De-escalation needs `deescalate_after` consecutive observations** below the
  current level, and it steps down **one level at a time**. Larger, because
  declaring an all-clear early is the more expensive error.

Asymmetry is a safety judgement, not a tuning artifact, and it is stated rather
than buried in constants.

## Provenance travels with every alert

Each alert carries the fused score's per-term contributions, which modalities
were present or missing, the threshold set that produced the level, and the
uncalibrated notice. An alert that cannot be explained after the fact is not
usable in an incident review.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from src.alert.levels import (
    UNCALIBRATED_NOTICE,
    AlertLevel,
    band_for,
    validate_thresholds,
)
from src.common.config import Config, load_config
from src.fusion.engine import FusedThreat


@dataclass(frozen=True)
class Alert:
    """What an operator sees, and what an incident review reads afterwards."""

    level: AlertLevel
    threat_score: float
    timestamp: float
    changed: bool                     # did the level move on this observation?
    previous_level: AlertLevel
    raw_level: AlertLevel             # band before hysteresis
    held_by_hysteresis: bool
    contributions: list[dict[str, Any]]
    present_terms: list[str]
    missing_terms: list[str]
    thresholds: dict[str, float]
    validation_status: str
    calibration_status: str = UNCALIBRATED_NOTICE
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level.label,
            "level_index": int(self.level),
            "threat_score": round(self.threat_score, 6),
            "timestamp": self.timestamp,
            "changed": self.changed,
            "previous_level": self.previous_level.label,
            "raw_level": self.raw_level.label,
            "held_by_hysteresis": self.held_by_hysteresis,
            "contributions": self.contributions,
            "present_terms": self.present_terms,
            "missing_terms": self.missing_terms,
            "thresholds": self.thresholds,
            "validation_status": self.validation_status,
            "calibration_status": self.calibration_status,
            "metadata": self.metadata,
        }

    def explain(self) -> str:
        lines = [
            f"{self.level.label}  (threat {self.threat_score:.4f})"
            f"{'  [CHANGED]' if self.changed else ''}",
            f"  raw band {self.raw_level.label}"
            + ("  -- held by hysteresis" if self.held_by_hysteresis else ""),
        ]
        for c in self.contributions:
            lines.append(f"    {c['term']:9} {c['value']:.4f} x eff "
                         f"{c['effective_weight']:.3f} = {c['contribution']:.4f}")
        if self.missing_terms:
            lines.append(f"    missing: {', '.join(self.missing_terms)}")
        lines.append(f"  {self.calibration_status}")
        return "\n".join(lines)


class AlertEngine:
    """Turns a stream of fused threat scores into stable, explainable alerts."""

    def __init__(self, thresholds: dict[str, float] | None = None,
                 escalate_after: int = 2, deescalate_after: int = 5,
                 config: Config | None = None):
        cfg = config or load_config()
        if thresholds is None:
            thresholds = dict(cfg.alert.thresholds.to_dict())
        validate_thresholds(thresholds)
        if escalate_after < 1 or deescalate_after < 1:
            raise ValueError("hysteresis counts must be >= 1")

        self.thresholds = thresholds
        self.escalate_after = escalate_after
        self.deescalate_after = deescalate_after
        self.level = AlertLevel.BASELINE
        # Escalation counts consecutive observations ABOVE the current level and
        # tracks the LOWEST band seen in that run -- see `observe`.
        self._up_count = 0
        self._up_floor: AlertLevel | None = None
        self._down_count = 0
        self.history: list[Alert] = []

    def reset(self) -> None:
        self.level = AlertLevel.BASELINE
        self._up_count = 0
        self._up_floor = None
        self._down_count = 0
        self.history.clear()

    def observe(self, fused: FusedThreat, coordinated_swarm: bool = False,
                timestamp: float | None = None) -> Alert:
        """Process one fused observation and return the current alert."""
        raw = band_for(fused.threat_score, self.thresholds, coordinated_swarm)
        previous = self.level

        if raw > self.level:
            # Count consecutive observations above the current level, and
            # escalate to the LOWEST band seen during that run.
            #
            # Tracking the floor rather than the latest band matters: a score
            # oscillating between two bands that are both above the current
            # level -- say ELEVATED, HIGH, ELEVATED, HIGH -- is genuinely
            # elevated. An earlier version reset the counter whenever the raw
            # band changed, so that sequence never escalated at all and the
            # operator saw nothing. Escalating to the floor is the conservative
            # reading of a noisy but consistently raised score.
            self._up_count += 1
            self._up_floor = (raw if self._up_floor is None
                              else min(self._up_floor, raw))
            self._down_count = 0
            if self._up_count >= self.escalate_after:
                self.level = self._up_floor
                self._up_count, self._up_floor = 0, None
        elif raw < self.level:
            self._down_count += 1
            self._up_count, self._up_floor = 0, None
            if self._down_count >= self.deescalate_after:
                self.level = AlertLevel(self.level - 1)  # one step at a time
                self._down_count = 0
        else:
            # Back at the current level: cancel any pending transition.
            self._up_count, self._up_floor, self._down_count = 0, None, 0

        alert = Alert(
            level=self.level,
            threat_score=fused.threat_score,
            timestamp=fused.timestamp if timestamp is None else timestamp,
            changed=self.level != previous,
            previous_level=previous,
            raw_level=raw,
            held_by_hysteresis=(raw != self.level),
            contributions=[c.to_dict() for c in fused.contributions],
            present_terms=list(fused.present_terms),
            missing_terms=list(fused.missing_terms),
            thresholds=dict(self.thresholds),
            validation_status=fused.validation_status,
            metadata={
                "coordinated_swarm": coordinated_swarm,
                "coordination_source": (
                    "GNN-SIM (SIMULATION DATA - not field validated)"
                    if coordinated_swarm else None),
                "escalate_after": self.escalate_after,
                "deescalate_after": self.deescalate_after,
                "pending_escalation_floor": (self._up_floor.label
                                             if self._up_floor else None),
                "consecutive_above": self._up_count,
                "consecutive_below": self._down_count,
            },
        )
        self.history.append(alert)
        return alert

    def transitions(self) -> list[Alert]:
        """Only the alerts where the level actually moved."""
        return [a for a in self.history if a.changed]
