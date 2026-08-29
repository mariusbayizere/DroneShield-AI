"""Tests for fixed-weight fusion arithmetic (Eq. 2).

These test the MATH, not detection performance. There is no fused accuracy
number in this project -- the three layers were trained on unsynchronized
datasets, so no synchronized ground truth exists. See docs/phase4_fusion.md.
"""

from __future__ import annotations

import pytest

from src.common.schema import ModalityOutput
from src.fusion.adapters import MissingPresenceProbability, presence_probability
from src.fusion.context import NullContext, TimeOfDayContext
from src.fusion.engine import SIMULATION_NOTICE, FusionEngine

T0 = 1_700_000_000.0


def out(modality: str, presence: float | None, label: str = "drone",
        timestamp: float = T0, confidence: float = 0.5) -> ModalityOutput:
    metadata = {} if presence is None else {"presence_probability": presence}
    return ModalityOutput(
        modality=modality, confidence=confidence, class_label=label,
        timestamp=timestamp, latency_ms=1.0, metadata=metadata,
    )


def engine(**kw) -> FusionEngine:
    kw.setdefault("context_provider", NullContext())
    return FusionEngine(alpha=0.35, beta=0.25, gamma=0.30, delta=0.10, **kw)


# --- the defect this whole design exists to prevent ---------------------


def test_unanimous_negative_verdicts_give_a_low_threat():
    """THE regression test.

    Real detectors on noise emitted `no_drone` with confidences 0.605, 0.9825
    and 0.75. Fusing `.confidence` would give T = 0.68 -- a high threat from
    three sensors that all said nothing is there. Presence probabilities are
    the complement, and must fuse low.
    """
    fused = engine().fuse([
        out("rf", 0.395, label="no_drone", confidence=0.605),
        out("acoustic", 0.0175, label="no_drone", confidence=0.9825),
        out("visual", 0.0, label="no_drone", confidence=0.75),
    ])
    assert fused.threat_score < 0.20
    # And prove the buggy alternative really would have been high.
    buggy = (0.35 * 0.605 + 0.25 * 0.9825 + 0.30 * 0.75) / 0.90
    assert buggy > 0.65


def test_fusion_refuses_to_guess_when_presence_is_missing():
    with pytest.raises(MissingPresenceProbability):
        engine().fuse([out("rf", None)])


def test_presence_out_of_range_is_rejected():
    with pytest.raises(ValueError):
        presence_probability(out("rf", 1.5))


# --- Eq. 2 arithmetic ---------------------------------------------------


def test_all_four_terms_hand_computed():
    """alpha*R + beta*A + gamma*V + delta*C with weights summing to 1.0."""
    fixed = FusionEngine(alpha=0.35, beta=0.25, gamma=0.30, delta=0.10,
                         context_provider=TimeOfDayContext(night_value=0.8,
                                                           day_value=0.8))
    fused = fixed.fuse([out("rf", 1.0), out("acoustic", 0.0), out("visual", 0.5)])
    expected = 0.35 * 1.0 + 0.25 * 0.0 + 0.30 * 0.5 + 0.10 * 0.8
    assert fused.threat_score == pytest.approx(expected)
    assert fused.renormalized is False


def test_three_modalities_renormalize_over_point_nine():
    fused = engine().fuse([out("rf", 1.0), out("acoustic", 1.0), out("visual", 1.0)])
    assert fused.threat_score == pytest.approx(1.0)
    assert fused.weight_mass_present == pytest.approx(0.90)
    assert "context" in fused.missing_terms


def test_renormalized_weights_sum_to_one():
    fused = engine().fuse([out("rf", 0.5), out("acoustic", 0.5)])
    assert sum(c.effective_weight for c in fused.contributions) == pytest.approx(1.0)


def test_contributions_sum_to_the_threat_score():
    fused = engine().fuse([out("rf", 0.7), out("acoustic", 0.2), out("visual", 0.9)])
    assert sum(c.contribution for c in fused.contributions) == pytest.approx(
        fused.threat_score)


def test_single_modality_returns_its_own_value():
    fused = engine().fuse([out("acoustic", 0.95)])
    assert fused.threat_score == pytest.approx(0.95)
    assert fused.present_terms == ["acoustic"]
    assert set(fused.missing_terms) == {"rf", "visual", "context"}


def test_missing_modality_is_not_scored_as_zero():
    """A camera that has not reported is not evidence of an empty sky."""
    with_visual_zero = engine().fuse(
        [out("rf", 0.9), out("acoustic", 0.9), out("visual", 0.0)])
    without_visual = engine().fuse([out("rf", 0.9), out("acoustic", 0.9)])
    assert without_visual.threat_score > with_visual_zero.threat_score
    assert without_visual.threat_score == pytest.approx(0.9)


def test_threat_score_stays_in_unit_range():
    for value in (0.0, 0.5, 1.0):
        fused = engine().fuse([out("rf", value), out("acoustic", value)])
        assert 0.0 <= fused.threat_score <= 1.0


def test_monotonic_in_each_modality():
    low = engine().fuse([out("rf", 0.1), out("acoustic", 0.5)]).threat_score
    high = engine().fuse([out("rf", 0.9), out("acoustic", 0.5)]).threat_score
    assert high > low


def test_weights_are_respected_in_relative_influence():
    """rf (0.35) must move T more than acoustic (0.25) for the same delta."""
    base = engine().fuse([out("rf", 0.0), out("acoustic", 0.0), out("visual", 0.0)])
    rf_up = engine().fuse([out("rf", 1.0), out("acoustic", 0.0), out("visual", 0.0)])
    ac_up = engine().fuse([out("rf", 0.0), out("acoustic", 1.0), out("visual", 0.0)])
    assert rf_up.threat_score - base.threat_score > ac_up.threat_score - base.threat_score


# --- duplicate and unknown handling ------------------------------------


def test_most_recent_observation_per_modality_wins():
    """A fast sensor can report twice in one window; not averaged, not doubled."""
    fused = engine().fuse([
        out("acoustic", 0.30, timestamp=T0 - 0.1),
        out("acoustic", 0.85, timestamp=T0),
    ])
    assert fused.threat_score == pytest.approx(0.85)


def test_duplicate_order_does_not_matter():
    newest_first = engine().fuse([
        out("acoustic", 0.85, timestamp=T0),
        out("acoustic", 0.30, timestamp=T0 - 0.1),
    ])
    assert newest_first.threat_score == pytest.approx(0.85)


def test_unknown_modality_is_rejected():
    with pytest.raises(ValueError, match="unknown modality"):
        engine().fuse([out("lidar", 0.5)])


def test_empty_input_raises_rather_than_scoring_zero():
    """No evidence is not evidence of no drone."""
    with pytest.raises(ValueError):
        engine().fuse([])


def test_negative_weight_is_rejected():
    with pytest.raises(ValueError, match="negative"):
        FusionEngine(alpha=-0.1, beta=0.25, gamma=0.30, delta=0.10)


def test_all_zero_weights_rejected():
    with pytest.raises(ValueError):
        FusionEngine(alpha=0.0, beta=0.0, gamma=0.0, delta=0.0)


# --- provenance and explainability -------------------------------------


def test_every_result_is_stamped_simulation_only():
    fused = engine().fuse([out("rf", 0.5)])
    assert fused.validation_status == SIMULATION_NOTICE
    assert "not field validated" in fused.to_dict()["validation_status"]


def test_explain_lists_every_term():
    fused = engine().fuse([out("rf", 0.7), out("acoustic", 0.2)])
    text = fused.explain()
    assert "rf" in text and "acoustic" in text
    assert "missing" in text


def test_result_records_which_weights_produced_each_term():
    fused = engine().fuse([out("rf", 0.7)])
    assert fused.contributions[0].source is not None


def test_fused_timestamp_defaults_to_newest_input():
    fused = engine().fuse([
        out("rf", 0.5, timestamp=T0 - 0.2), out("acoustic", 0.5, timestamp=T0)])
    assert fused.timestamp == pytest.approx(T0)


# --- context term -------------------------------------------------------


def test_null_context_is_omitted_not_zeroed():
    fused = engine().fuse([out("rf", 1.0)])
    assert "context" in fused.missing_terms
    assert fused.threat_score == pytest.approx(1.0)  # not diluted by a 0.0 context


def test_constant_context_cannot_change_ranking():
    """A constant context shifts every score equally; ordering is preserved."""
    ctx = FusionEngine(alpha=0.35, beta=0.25, gamma=0.30, delta=0.10,
                       context_provider=TimeOfDayContext(night_value=0.9,
                                                         day_value=0.9))
    plain = engine()
    pairs = [(0.2, 0.3), (0.6, 0.9)]
    for a, b in pairs:
        low_c = ctx.fuse([out("rf", a), out("acoustic", a), out("visual", a)])
        high_c = ctx.fuse([out("rf", b), out("acoustic", b), out("visual", b)])
        low_p = plain.fuse([out("rf", a), out("acoustic", a), out("visual", a)])
        high_p = plain.fuse([out("rf", b), out("acoustic", b), out("visual", b)])
        assert (high_c.threat_score > low_c.threat_score) == (
            high_p.threat_score > low_p.threat_score)


def test_context_description_travels_with_the_result():
    fused = engine().fuse([out("rf", 0.5)])
    assert fused.context["name"] == "null"
    assert fused.context["implemented"] is True
