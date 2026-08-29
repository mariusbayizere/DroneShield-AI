#!/usr/bin/env python3
"""Constructed fusion scenarios -- demonstrates the LOGIC, validates nothing.

# ⚠️ SIMULATION DATA -- not field validated

Every scenario below is **hand-written**. The confidences are numbers chosen
to exercise the fusion arithmetic and the sliding-window buffer. They are not
observations of anything, no sensor produced them, and the resulting threat
scores are **not evidence that fusion detects drones**.

This is the case because the three layers were trained on three unsynchronized
datasets and no recording exists in which all three saw the same event. See
`docs/phase4_fusion.md` for what a real fused accuracy claim would require.

What this script does establish: given known inputs, the engine produces the
arithmetic Eq. 2 specifies, renormalizes correctly when modalities are absent,
and never reports a high threat for unanimous negative evidence.

Usage:
    python scripts/fusion_scenarios.py
    python scripts/fusion_scenarios.py --json > docs/fusion_scenarios.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.schema import ModalityOutput  # noqa: E402
from src.fusion.buffer import SlidingWindowFusion  # noqa: E402
from src.fusion.context import NullContext, TimeOfDayContext  # noqa: E402
from src.fusion.engine import FusionEngine  # noqa: E402

BASE_TIME = 1_700_000_000.0


def make(modality: str, presence: float, label: str | None = None,
         offset_ms: float = 0.0, latency_ms: float = 10.0) -> ModalityOutput:
    """Build a synthetic ModalityOutput with a chosen presence probability."""
    if label is None:
        label = "drone" if presence >= 0.5 else "no_drone"
    return ModalityOutput(
        modality=modality,
        confidence=presence if label != "no_drone" else 1.0 - presence,
        class_label=label,
        timestamp=BASE_TIME + offset_ms / 1000.0,
        latency_ms=latency_ms,
        metadata={"presence_probability": presence, "weights": "SYNTHETIC"},
    )


#: (name, description, outputs, what we are checking)
SCENARIOS = [
    (
        "all_three_agree_drone",
        "RF 0.85, acoustic 0.90, visual 0.88 -- unanimous strong detection",
        [make("rf", 0.85), make("acoustic", 0.90), make("visual", 0.88)],
        "T should be high and close to the inputs, since all agree",
    ),
    (
        "all_three_agree_no_drone",
        "The regression case: three confident NEGATIVE verdicts",
        [make("rf", 0.02), make("acoustic", 0.02), make("visual", 0.0)],
        "T must be LOW. Using .confidence instead of presence_probability "
        "would have produced ~0.68 here -- the defect this guards",
    ),
    (
        "visual_not_yet_reported",
        "RF 0.85 and acoustic 0.90 in; camera still processing (92 ms)",
        [make("rf", 0.85), make("acoustic", 0.90)],
        "Fuse without blocking; visual weight renormalized away, and listed "
        "in missing_terms rather than scored as 0",
    ),
    (
        "acoustic_only",
        "Fastest sensor alone at 4 ms -- the earliest possible decision",
        [make("acoustic", 0.95)],
        "T equals the single input after renormalization",
    ),
    (
        "disagreement_rf_vs_visual",
        "RF strongly says drone (0.95), camera strongly says nothing (0.02)",
        [make("rf", 0.95), make("acoustic", 0.50), make("visual", 0.02)],
        "T should land mid-range; fusion must not let one modality dominate",
    ),
    (
        "weak_evidence_everywhere",
        "Three ambiguous readings, none decisive",
        [make("rf", 0.35), make("acoustic", 0.40), make("visual", 0.30)],
        "T should stay low-to-mid -- weak evidence must not sum into a strong "
        "claim",
    ),
    (
        "single_strong_visual",
        "Camera alone, very confident -- the only sensor that localizes",
        [make("visual", 0.97)],
        "T high on one modality; explainability must show it stood alone",
    ),
    (
        "stale_rf_outside_window",
        "RF observed 800 ms ago (outside the 500 ms window), acoustic fresh",
        [make("rf", 0.99, offset_ms=-800.0), make("acoustic", 0.20)],
        "Stale RF must be evicted, NOT fused -- T reflects acoustic only",
    ),
    (
        "duplicate_acoustic_frames",
        "Fast sensor reports twice in one window (0.30 then 0.85)",
        [make("acoustic", 0.30, offset_ms=-100.0), make("acoustic", 0.85)],
        "Most recent observation per modality wins; not averaged, not doubled",
    ),
]


def run(as_json: bool) -> int:
    engine = FusionEngine(context_provider=NullContext())
    results = []

    for name, description, outputs, checking in SCENARIOS:
        buffer = SlidingWindowFusion(engine=engine, clock=lambda: BASE_TIME)
        buffer.extend(outputs)
        fused = buffer.fuse_now(now=BASE_TIME)
        record = {
            "scenario": name,
            "description": description,
            "checking": checking,
            "inputs": [
                {"modality": o.modality, "presence_probability":
                 o.metadata["presence_probability"],
                 "offset_ms": round((o.timestamp - BASE_TIME) * 1000.0, 1)}
                for o in outputs
            ],
            "result": fused.to_dict() if fused else None,
        }
        results.append(record)
        if not as_json:
            print(f"\n--- {name} ---")
            print(f"  {description}")
            print(f"  checking: {checking}")
            for line in (fused.explain() if fused else "  (empty window)").split("\n"):
                print(f"  {line}")

    # Context on/off, to show what the delta term does and does not do.
    day = FusionEngine(context_provider=TimeOfDayContext())
    trio = [make("rf", 0.60), make("acoustic", 0.60), make("visual", 0.60)]
    without = engine.fuse(trio)
    with_ctx = day.fuse(trio)
    context_note = {
        "scenario": "context_term_effect",
        "description": "Same three inputs, NullContext vs TimeOfDayContext",
        "checking": "A constant context term shifts T but cannot change the "
                    "ranking of one observation against another",
        "threat_without_context": round(without.threat_score, 6),
        "threat_with_time_of_day": round(with_ctx.threat_score, 6),
        "context_description": with_ctx.context,
    }
    results.append(context_note)
    if not as_json:
        print("\n--- context_term_effect ---")
        print(f"  no context      : T = {without.threat_score:.4f}")
        print(f"  time-of-day ctx : T = {with_ctx.threat_score:.4f}")
        print(f"  {context_note['checking']}")

    payload = {
        "validation_status": "SIMULATION DATA - not field validated",
        "warning": (
            "Every scenario here is hand-constructed. No sensor produced these "
            "numbers. These results demonstrate that the fusion arithmetic and "
            "buffering behave as specified; they are NOT evidence of detection "
            "performance, and there is no fused accuracy number in this project."
        ),
        "why": (
            "RF, acoustic and visual were trained on three unsynchronized "
            "datasets (DroneRF, DADS, DUT Anti-UAV). No recording exists in "
            "which all three observed the same event."
        ),
        "scenarios": results,
    }
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"\n{len(SCENARIOS)} scenarios + 1 context comparison. "
              f"{payload['validation_status']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    return run(parser.parse_args().json)


if __name__ == "__main__":
    raise SystemExit(main())
