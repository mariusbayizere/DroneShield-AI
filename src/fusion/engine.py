"""Fixed-weight sensor fusion (Layer 4), design document Eq. 2.

    T = alpha*R + beta*A + gamma*V + delta*C_context

where R, A, V are **presence probabilities** (see `src/common/presence.py`),
not the modalities' `confidence` fields.

# SIMULATION DATA -- not field validated

The three layers were trained on three unsynchronized datasets (DroneRF,
DADS, DUT Anti-UAV). No recording exists in which all three observed the same
event, so **there is no fused accuracy number and cannot be one yet.** This
engine is verified to compute Eq. 2 correctly and to combine asynchronous
inputs sensibly. That is a statement about the arithmetic, not about detection
performance. See `docs/phase4_fusion.md`.

The weights are the design document's proposed values. **Nothing here has ever
been fitted**, because there is no synchronized outcome to fit against.

## Missing terms are renormalized, and that encodes an assumption

Modalities arrive asynchronously (rf ~54 ms, acoustic ~4 ms, visual ~92 ms
measured), so a fusion window often closes with some absent. Rather than
scoring a missing modality as 0 -- which would assert "this sensor reports no
drone" -- the engine **renormalizes the weights of the terms actually
present** so they sum to 1.

    T = sum(w_i * x_i) / sum(w_i)   over present terms i

This keeps T comparable across different evidence subsets. The assumption it
encodes, stated plainly: **a missing modality is uninformative, not negative.**
A camera that has not reported yet is not evidence of an empty sky. If you
need the opposite semantics (absence as counter-evidence), that is a different
system and needs the synchronized data to justify it.

`FusedThreat.contributions` reports every term's raw value, configured weight,
effective (renormalized) weight and contribution, so any score can be
explained line by line.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.common.config import Config, load_config
from src.common.schema import ModalityOutput
from src.fusion.adapters import (
    ACOUSTIC,
    KNOWN_MODALITIES,
    RF,
    VISUAL,
    presence_probability,
)
from src.fusion.context import ContextProvider, NullContext

CONTEXT_TERM = "context"

#: Stamped into every fused result. Removing it requires a synchronized
#: multi-modal dataset, not a code change.
SIMULATION_NOTICE = "SIMULATION DATA - not field validated"


@dataclass(frozen=True)
class TermContribution:
    """One term of Eq. 2, fully explained."""

    term: str
    value: float
    configured_weight: float
    effective_weight: float
    contribution: float
    source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "term": self.term,
            "value": round(self.value, 6),
            "configured_weight": self.configured_weight,
            "effective_weight": round(self.effective_weight, 6),
            "contribution": round(self.contribution, 6),
            "source": self.source,
        }


@dataclass(frozen=True)
class FusedThreat:
    """Result of one fusion. Explainable by construction."""

    threat_score: float
    contributions: list[TermContribution]
    present_terms: list[str]
    missing_terms: list[str]
    renormalized: bool
    weight_mass_present: float
    timestamp: float
    context: dict[str, Any] = field(default_factory=dict)
    validation_status: str = SIMULATION_NOTICE

    def to_dict(self) -> dict[str, Any]:
        return {
            "threat_score": round(self.threat_score, 6),
            "present_terms": self.present_terms,
            "missing_terms": self.missing_terms,
            "renormalized": self.renormalized,
            "weight_mass_present": round(self.weight_mass_present, 6),
            "timestamp": self.timestamp,
            "contributions": [c.to_dict() for c in self.contributions],
            "context": self.context,
            "validation_status": self.validation_status,
        }

    def explain(self) -> str:
        """Human-readable breakdown, for logs and the scenario harness."""
        lines = [f"T = {self.threat_score:.4f}   [{self.validation_status}]"]
        for c in self.contributions:
            lines.append(
                f"  {c.term:9} value={c.value:.4f}  w={c.configured_weight:.2f}"
                f" -> eff {c.effective_weight:.4f}  contrib {c.contribution:.4f}"
                f"   ({c.source})"
            )
        if self.missing_terms:
            lines.append(
                f"  missing: {', '.join(self.missing_terms)} "
                f"(treated as uninformative, weights renormalized over "
                f"{self.weight_mass_present:.2f} of configured mass)"
            )
        return "\n".join(lines)


class FusionEngine:
    """Fixed-weight evidence fusion. No adaptation -- see `adaptive.py`."""

    def __init__(
        self,
        alpha: float | None = None,
        beta: float | None = None,
        gamma: float | None = None,
        delta: float | None = None,
        context_provider: ContextProvider | None = None,
        config: Config | None = None,
    ):
        cfg = (config or load_config()).fusion.weights
        self.alpha = cfg.alpha_rf if alpha is None else alpha
        self.beta = cfg.beta_acoustic if beta is None else beta
        self.gamma = cfg.gamma_visual if gamma is None else gamma
        self.delta = cfg.delta_context if delta is None else delta
        for name, w in self.weights.items():
            if w < 0:
                raise ValueError(f"weight {name} is negative ({w})")
        if sum(self.weights.values()) <= 0:
            raise ValueError("all fusion weights are zero")
        self.context_provider = context_provider or NullContext()

    @property
    def weights(self) -> dict[str, float]:
        return {
            RF: self.alpha,
            ACOUSTIC: self.beta,
            VISUAL: self.gamma,
            CONTEXT_TERM: self.delta,
        }

    def fuse(
        self,
        outputs: list[ModalityOutput],
        timestamp: float | None = None,
    ) -> FusedThreat:
        """Fuse whatever modalities are present into a single threat score.

        Args:
            outputs: modality outputs. At most one per modality is used; if a
                modality appears more than once the **most recent by
                timestamp** wins, since a fusion window may catch two frames
                from a fast sensor.
            timestamp: the fused observation's time. Defaults to the newest
                input timestamp, which is when the evidence was actually
                complete.

        Raises:
            ValueError: if `outputs` is empty, or carries an unknown modality.
            MissingPresenceProbability: if a modality omitted its presence
                probability -- see `adapters.py` for why this is not guessed.
        """
        if not outputs:
            raise ValueError(
                "fuse() needs at least one ModalityOutput; an empty window has "
                "no evidence and must not be scored as a threat of 0.0"
            )

        latest: dict[str, ModalityOutput] = {}
        for output in outputs:
            name = output.modality
            if name not in KNOWN_MODALITIES:
                raise ValueError(
                    f"unknown modality {name!r}; fusion weights are defined for "
                    f"{KNOWN_MODALITIES}"
                )
            if name not in latest or output.timestamp > latest[name].timestamp:
                latest[name] = output

        fused_at = (
            max(o.timestamp for o in latest.values()) if timestamp is None else timestamp
        )

        contributions: list[TermContribution] = []
        present: list[str] = []
        missing: list[str] = []
        weighted_sum = 0.0
        weight_mass = 0.0

        for name in (RF, ACOUSTIC, VISUAL):
            weight = self.weights[name]
            output = latest.get(name)
            if output is None:
                missing.append(name)
                continue
            value = presence_probability(output)
            present.append(name)
            weight_mass += weight
            weighted_sum += weight * value
            contributions.append(
                TermContribution(
                    term=name, value=value, configured_weight=weight,
                    effective_weight=0.0, contribution=0.0,
                    source=str(output.metadata.get("weights", "unknown")),
                )
            )

        context_value = self.context_provider.value(fused_at)
        if context_value is None:
            missing.append(CONTEXT_TERM)
        else:
            context_value = float(min(1.0, max(0.0, context_value)))
            weight = self.weights[CONTEXT_TERM]
            present.append(CONTEXT_TERM)
            weight_mass += weight
            weighted_sum += weight * context_value
            contributions.append(
                TermContribution(
                    term=CONTEXT_TERM, value=context_value,
                    configured_weight=weight, effective_weight=0.0,
                    contribution=0.0, source=self.context_provider.name,
                )
            )

        if weight_mass <= 0:
            raise ValueError(
                "every present term has zero weight; T is undefined rather "
                "than 0.0"
            )

        threat = weighted_sum / weight_mass
        resolved = [
            TermContribution(
                term=c.term, value=c.value, configured_weight=c.configured_weight,
                effective_weight=c.configured_weight / weight_mass,
                contribution=c.configured_weight * c.value / weight_mass,
                source=c.source,
            )
            for c in contributions
        ]

        return FusedThreat(
            threat_score=float(min(1.0, max(0.0, threat))),
            contributions=resolved,
            present_terms=present,
            missing_terms=missing,
            renormalized=bool(missing),
            weight_mass_present=weight_mass,
            timestamp=fused_at,
            context=self.context_provider.describe(),
        )
