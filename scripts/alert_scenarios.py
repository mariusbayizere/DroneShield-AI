#!/usr/bin/env python3
"""Constructed alert scenarios -- demonstrates the LOGIC, validates nothing.

# ⚠️ UNCALIBRATED THRESHOLDS -- proposed, never fitted to an outcome
# ⚠️ SIMULATION -- the fused scores driving these are hand-written

Every score sequence below is hand-written. They exercise the band mapping and
the hysteresis; they are not observations, and no sensor produced them.

The thresholds cannot be validated at all: picking an operating point needs an
ROC curve, which needs a fused accuracy, which needs synchronized multi-modal
ground truth this project does not have (docs/phase4_fusion.md).

What these scenarios DO establish: the level mapping is correct, a single noisy
spike does not raise an alert, a genuinely raised score is not suppressed, the
level does not flap, and every alert explains itself.

Usage:
    python scripts/alert_scenarios.py
    python scripts/alert_scenarios.py --json > docs/alert_scenarios.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.alert.engine import AlertEngine  # noqa: E402
from src.alert.levels import UNCALIBRATED_NOTICE  # noqa: E402
from src.common.schema import ModalityOutput  # noqa: E402
from src.fusion.context import NullContext  # noqa: E402
from src.fusion.engine import FusionEngine  # noqa: E402

FUSION = FusionEngine(context_provider=NullContext())

SCENARIOS = [
    ("quiet_site", "Nothing there. Low presence throughout.",
     [0.05, 0.08, 0.04, 0.06, 0.05], False,
     "must stay BASELINE -- no alert at all"),
    ("single_noise_spike", "One spurious high reading in an otherwise quiet site",
     [0.05, 0.05, 0.92, 0.05, 0.05, 0.05], False,
     "must NOT alert: a single sample is noise, and crying wolf trains an "
     "operator to ignore the system"),
    ("sustained_approach", "A real inbound: score rises and stays up",
     [0.10, 0.30, 0.55, 0.70, 0.78, 0.80], False,
     "should escalate through the bands as evidence accumulates"),
    ("boundary_jitter", "Score hovering on the ELEVATED/HIGH boundary",
     [0.44, 0.46] * 6, False,
     "must settle at ELEVATED (the conservative floor) and NOT flap"),
    ("threat_departs", "A CRITICAL event that then leaves",
     [0.80] * 4 + [0.05] * 14, False,
     "must step DOWN one level at a time, slowly -- a premature all-clear is "
     "the expensive error"),
    ("coordinated_swarm", "Very high score WITH a coordination signal",
     [0.92] * 4, True,
     "reaches SWARM_CRITICAL only because a coordination signal was supplied; "
     "the alert records that the source is simulation-only"),
    ("very_high_no_swarm_signal", "Same scores, NO coordination signal",
     [0.92] * 4, False,
     "must top out at CRITICAL -- calling one drone 'SWARM_CRITICAL' would "
     "claim what is not evidenced"),
]


def modality_outputs(presence: float, t: float):
    return [ModalityOutput(modality=m, confidence=0.5, class_label="drone",
                           timestamp=t, latency_ms=1.0,
                           metadata={"presence_probability": presence})
            for m in ("rf", "acoustic", "visual")]


def run(as_json: bool) -> int:
    results = []
    for name, description, scores, coordinated, checking in SCENARIOS:
        engine = AlertEngine()
        steps = []
        for i, presence in enumerate(scores):
            fused = FUSION.fuse(modality_outputs(presence, float(i)))
            alert = engine.observe(fused, coordinated_swarm=coordinated,
                                   timestamp=float(i))
            steps.append({
                "t": i, "presence": presence,
                "threat_score": round(fused.threat_score, 4),
                "raw_level": alert.raw_level.label, "level": alert.level.label,
                "changed": alert.changed,
            })
        record = {
            "scenario": name, "description": description, "checking": checking,
            "coordination_signal": coordinated,
            "steps": steps,
            "final_level": engine.level.label,
            "n_transitions": len(engine.transitions()),
        }
        results.append(record)
        if not as_json:
            print(f"\n--- {name} ---")
            print(f"  {description}")
            print(f"  checking: {checking}")
            for s in steps:
                mark = "  <-- CHANGED" if s["changed"] else ""
                print(f"    t={s['t']:2d} T={s['threat_score']:.3f} "
                      f"raw={s['raw_level']:<9} level={s['level']:<14}{mark}")
            print(f"  final: {record['final_level']}, "
                  f"{record['n_transitions']} transitions")

    payload = {
        "calibration_status": UNCALIBRATED_NOTICE,
        "validation_status": "SIMULATION - hand-written score sequences",
        "warning": (
            "Every score sequence here is hand-written. No sensor produced "
            "them. These demonstrate that the band mapping and hysteresis "
            "behave as specified; they are NOT evidence that the thresholds "
            "are correct, and no evidence for that can exist without a "
            "validated fused accuracy."
        ),
        "scenarios": results,
    }
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"\n{len(SCENARIOS)} scenarios. {UNCALIBRATED_NOTICE}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    return run(parser.parse_args().json)


if __name__ == "__main__":
    raise SystemExit(main())
