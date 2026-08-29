"""Tests for the alert engine.

These test the MAPPING and the STABILITY, which are real properties. They say
nothing about whether the thresholds are right -- those are uncalibrated by
construction, because no fused accuracy exists to fit them to (Phase 4).
"""

from __future__ import annotations

import pytest

from src.alert.engine import AlertEngine
from src.alert.levels import (
    UNCALIBRATED_NOTICE,
    AlertLevel,
    band_for,
    validate_thresholds,
)
from src.common.schema import ModalityOutput
from src.fusion.context import NullContext
from src.fusion.engine import FusionEngine

THRESHOLDS = {"baseline_max": 0.25, "elevated_max": 0.45,
              "high_max": 0.65, "critical_max": 0.85}

FUSION = FusionEngine(context_provider=NullContext())


def fused(presence: float, timestamp: float = 0.0):
    outputs = [
        ModalityOutput(modality=m, confidence=0.5, class_label="drone",
                       timestamp=timestamp, latency_ms=1.0,
                       metadata={"presence_probability": presence})
        for m in ("rf", "acoustic", "visual")
    ]
    return FUSION.fuse(outputs)


def feed(engine: AlertEngine, scores, coordinated=False):
    return [engine.observe(fused(s, i), coordinated_swarm=coordinated,
                           timestamp=float(i))
            for i, s in enumerate(scores)]


# --- band mapping -------------------------------------------------------


def test_each_band_maps_to_its_level():
    assert band_for(0.10, THRESHOLDS) is AlertLevel.BASELINE
    assert band_for(0.30, THRESHOLDS) is AlertLevel.ELEVATED
    assert band_for(0.50, THRESHOLDS) is AlertLevel.HIGH
    assert band_for(0.70, THRESHOLDS) is AlertLevel.CRITICAL


def test_boundaries_belong_to_the_higher_band():
    assert band_for(0.25, THRESHOLDS) is AlertLevel.ELEVATED
    assert band_for(0.45, THRESHOLDS) is AlertLevel.HIGH
    assert band_for(0.65, THRESHOLDS) is AlertLevel.CRITICAL


def test_top_band_is_critical_without_a_swarm_signal():
    """Calling one drone 'SWARM_CRITICAL' would claim what is not evidenced."""
    assert band_for(0.95, THRESHOLDS) is AlertLevel.CRITICAL


def test_top_band_is_swarm_critical_with_a_swarm_signal():
    assert band_for(0.95, THRESHOLDS, coordinated_swarm=True) \
        is AlertLevel.SWARM_CRITICAL


def test_swarm_signal_does_not_promote_a_lower_band():
    assert band_for(0.70, THRESHOLDS, coordinated_swarm=True) is AlertLevel.CRITICAL


def test_score_outside_unit_range_is_rejected():
    for bad in (-0.01, 1.01):
        with pytest.raises(ValueError):
            band_for(bad, THRESHOLDS)


def test_levels_are_ordered():
    assert AlertLevel.BASELINE < AlertLevel.ELEVATED < AlertLevel.HIGH \
        < AlertLevel.CRITICAL < AlertLevel.SWARM_CRITICAL


# --- threshold validation ----------------------------------------------


def test_valid_thresholds_accepted():
    validate_thresholds(THRESHOLDS)


def test_non_increasing_thresholds_rejected():
    """An unreachable alert level is worse than a wrong one -- nothing shows it."""
    bad = dict(THRESHOLDS, high_max=0.40)  # below elevated_max
    with pytest.raises(ValueError, match="strictly increase"):
        validate_thresholds(bad)


def test_equal_thresholds_rejected():
    with pytest.raises(ValueError):
        validate_thresholds(dict(THRESHOLDS, elevated_max=0.25))


def test_missing_threshold_rejected():
    with pytest.raises(ValueError, match="missing"):
        validate_thresholds({"baseline_max": 0.25})


def test_out_of_range_threshold_rejected():
    with pytest.raises(ValueError):
        validate_thresholds(dict(THRESHOLDS, critical_max=1.5))


# --- hysteresis: the substantive behaviour ------------------------------


def test_single_spike_does_not_escalate():
    """One noisy sample must not raise an alert."""
    engine = AlertEngine(THRESHOLDS, escalate_after=2, deescalate_after=5)
    alerts = feed(engine, [0.10, 0.90, 0.10, 0.10])
    assert all(a.level is AlertLevel.BASELINE for a in alerts)


def test_sustained_rise_does_escalate():
    engine = AlertEngine(THRESHOLDS, escalate_after=2, deescalate_after=5)
    alerts = feed(engine, [0.10, 0.70, 0.70, 0.70])
    assert alerts[-1].level >= AlertLevel.HIGH


def test_oscillation_between_two_raised_bands_still_escalates():
    """THE regression: an earlier version reset the counter whenever the raw
    band changed, so ELEVATED/HIGH/ELEVATED/HIGH never escalated at all and the
    operator saw nothing despite a consistently raised score."""
    engine = AlertEngine(THRESHOLDS, escalate_after=2, deescalate_after=5)
    alerts = feed(engine, [0.44, 0.46] * 4)
    assert alerts[-1].level >= AlertLevel.ELEVATED


def test_oscillation_escalates_to_the_conservative_floor():
    """It should reach ELEVATED, not HIGH: the floor of the run, not the peak."""
    engine = AlertEngine(THRESHOLDS, escalate_after=2, deescalate_after=5)
    alerts = feed(engine, [0.44, 0.46] * 4)
    assert alerts[-1].level is AlertLevel.ELEVATED


def test_no_flapping_once_settled():
    """The whole point: an operator must not see the level oscillate."""
    engine = AlertEngine(THRESHOLDS, escalate_after=2, deescalate_after=5)
    feed(engine, [0.44, 0.46] * 12)
    # One transition into ELEVATED, and nothing after it.
    assert len(engine.transitions()) == 1


def test_deescalation_is_slower_than_escalation():
    engine = AlertEngine(THRESHOLDS, escalate_after=2, deescalate_after=5)
    assert engine.deescalate_after > engine.escalate_after


def test_deescalation_requires_sustained_quiet():
    engine = AlertEngine(THRESHOLDS, escalate_after=2, deescalate_after=5)
    feed(engine, [0.70] * 3)
    before = engine.level
    feed(engine, [0.10] * 3)          # fewer than deescalate_after
    assert engine.level == before


def test_deescalation_steps_down_one_level_at_a_time():
    """A premature all-clear is the expensive error, so the fall is gradual."""
    engine = AlertEngine(THRESHOLDS, escalate_after=2, deescalate_after=3)
    feed(engine, [0.70] * 4)
    assert engine.level is AlertLevel.CRITICAL
    feed(engine, [0.05] * 3)
    assert engine.level is AlertLevel.HIGH
    feed(engine, [0.05] * 3)
    assert engine.level is AlertLevel.ELEVATED


def test_returning_to_the_current_level_cancels_a_pending_transition():
    engine = AlertEngine(THRESHOLDS, escalate_after=3, deescalate_after=3)
    feed(engine, [0.70, 0.70])        # two of the three needed
    feed(engine, [0.10])              # back to baseline: cancels
    feed(engine, [0.70, 0.70])        # only two again
    assert engine.level is AlertLevel.BASELINE


def test_escalation_count_of_one_reacts_immediately():
    engine = AlertEngine(THRESHOLDS, escalate_after=1, deescalate_after=5)
    assert feed(engine, [0.70])[0].level is AlertLevel.CRITICAL


def test_invalid_hysteresis_counts_rejected():
    with pytest.raises(ValueError):
        AlertEngine(THRESHOLDS, escalate_after=0)
    with pytest.raises(ValueError):
        AlertEngine(THRESHOLDS, deescalate_after=0)


# --- the alert payload --------------------------------------------------


def test_alert_carries_the_uncalibrated_notice():
    engine = AlertEngine(THRESHOLDS)
    alert = feed(engine, [0.50])[0]
    assert alert.calibration_status == UNCALIBRATED_NOTICE
    assert "never fitted" in alert.calibration_status


def test_alert_carries_the_simulation_status_from_fusion():
    engine = AlertEngine(THRESHOLDS)
    alert = feed(engine, [0.50])[0]
    assert "not field validated" in alert.validation_status


def test_alert_explains_its_contributions():
    engine = AlertEngine(THRESHOLDS)
    alert = feed(engine, [0.50])[0]
    terms = {c["term"] for c in alert.contributions}
    assert {"rf", "acoustic", "visual"} <= terms
    assert "rf" in alert.explain()


def test_alert_records_missing_modalities():
    engine = AlertEngine(THRESHOLDS)
    partial = FUSION.fuse([ModalityOutput(
        modality="rf", confidence=0.5, class_label="drone", timestamp=0.0,
        latency_ms=1.0, metadata={"presence_probability": 0.5})])
    alert = engine.observe(partial)
    assert "visual" in alert.missing_terms and "acoustic" in alert.missing_terms


def test_alert_flags_when_hysteresis_held_the_level():
    engine = AlertEngine(THRESHOLDS, escalate_after=3, deescalate_after=5)
    alert = feed(engine, [0.90])[0]
    assert alert.raw_level is AlertLevel.CRITICAL
    assert alert.level is AlertLevel.BASELINE
    assert alert.held_by_hysteresis is True


def test_changed_flag_marks_only_transitions():
    engine = AlertEngine(THRESHOLDS, escalate_after=2, deescalate_after=5)
    alerts = feed(engine, [0.70, 0.70, 0.70, 0.70])
    assert sum(a.changed for a in alerts) == 1


def test_swarm_escalation_records_its_simulation_only_source():
    engine = AlertEngine(THRESHOLDS, escalate_after=1)
    alert = feed(engine, [0.95], coordinated=True)[0]
    assert alert.level is AlertLevel.SWARM_CRITICAL
    assert "SIMULATION DATA" in alert.metadata["coordination_source"]


def test_alert_serializes_to_a_dict():
    engine = AlertEngine(THRESHOLDS)
    payload = feed(engine, [0.50])[0].to_dict()
    assert payload["level"] == "BASELINE"
    assert "calibration_status" in payload and "thresholds" in payload


def test_reset_clears_state_and_history():
    engine = AlertEngine(THRESHOLDS, escalate_after=1)
    feed(engine, [0.70, 0.70])
    engine.reset()
    assert engine.level is AlertLevel.BASELINE and engine.history == []


def test_engine_defaults_come_from_the_config():
    engine = AlertEngine()
    assert engine.thresholds["baseline_max"] == 0.25
    assert engine.thresholds["critical_max"] == 0.85
