"""Tests for the presence-probability contract and the adaptive mechanism.

The contract tests run against the REAL detector classes' metadata shape --
if a detector ever stops publishing `presence_probability`, fusion must fail
loudly rather than silently substituting `confidence`.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.common.presence import NO_DRONE_LABEL, presence_probability_from
from src.common.schema import ModalityOutput
from src.fusion.adapters import MissingPresenceProbability, presence_probability
from src.fusion.adaptive import AdaptiveWeights, ModalityReliability
from src.fusion.context import (
    ASPIRATIONAL_PROVIDERS,
    NullContext,
    TimeOfDayContext,
)


# --- presence probability derivation ------------------------------------


def test_binary_vocabulary():
    assert presence_probability_from({"no_drone": 0.2, "drone": 0.8}) == pytest.approx(0.8)


def test_multiclass_vocabulary_sums_all_drone_types():
    """RF's deployed model is drone_type, not binary."""
    probs = {"no_drone": 0.10, "bebop": 0.50, "ar": 0.30, "phantom": 0.10}
    assert presence_probability_from(probs) == pytest.approx(0.90)


def test_argmax_class_is_irrelevant_to_presence():
    """P(drone) is 0.9 whether bebop or ar won the argmax."""
    a = presence_probability_from({"no_drone": 0.1, "bebop": 0.5, "ar": 0.4})
    b = presence_probability_from({"no_drone": 0.1, "bebop": 0.4, "ar": 0.5})
    assert a == pytest.approx(b)


def test_confident_no_drone_yields_low_presence():
    """The inversion that broke naive fusion."""
    assert presence_probability_from({"no_drone": 0.9825, "drone": 0.0175}) < 0.02


def test_vocabulary_without_an_absence_class_is_all_drone():
    assert presence_probability_from({"bebop": 0.6, "ar": 0.4}) == pytest.approx(1.0)


def test_empty_distribution_raises():
    with pytest.raises(ValueError):
        presence_probability_from({})


def test_no_drone_label_is_shared_across_modalities():
    from src.acoustic.dataset import CLASSES as ACOUSTIC_CLASSES
    from src.visual.detector import CLASSES as VISUAL_CLASSES
    from src.rf.labels import canonical_label_order

    assert NO_DRONE_LABEL in ACOUSTIC_CLASSES
    assert NO_DRONE_LABEL in VISUAL_CLASSES
    assert NO_DRONE_LABEL in canonical_label_order("drone_type")


# --- the adapter's refusal to guess -------------------------------------


def test_adapter_reads_published_value():
    o = ModalityOutput(modality="rf", confidence=0.4, class_label="no_drone",
                       latency_ms=1.0, metadata={"presence_probability": 0.6})
    assert presence_probability(o) == pytest.approx(0.6)


def test_adapter_refuses_to_fall_back_to_confidence():
    o = ModalityOutput(modality="rf", confidence=0.99, class_label="no_drone",
                       latency_ms=1.0, metadata={})
    with pytest.raises(MissingPresenceProbability, match="inverts"):
        presence_probability(o)


def test_adapter_rejects_out_of_range_values():
    for bad in (-0.1, 1.1):
        o = ModalityOutput(modality="rf", confidence=0.5, class_label="drone",
                           latency_ms=1.0, metadata={"presence_probability": bad})
        with pytest.raises(ValueError):
            presence_probability(o)


# --- real detectors publish the field -----------------------------------


def test_visual_detector_publishes_presence_probability():
    """Uses a fake model so the test stays fast and offline."""
    from src.visual.detector import VisualDetector

    class FakeBoxes:
        def __init__(self):
            import torch
            self.xyxy = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
            self.conf = torch.tensor([0.77])
            self.cls = torch.tensor([0.0])

    class FakeResult:
        boxes = FakeBoxes()

    class FakeModel:
        names = {0: "UAV"}
        def predict(self, image, **kw):
            return [FakeResult()]

    detector = VisualDetector(FakeModel(), 640, 0.25, class_names={0: "UAV"})
    out = detector.detect(np.zeros((8, 8, 3), dtype=np.uint8))
    assert out.metadata["presence_probability"] == pytest.approx(0.77)


def test_visual_presence_is_zero_when_nothing_clears_threshold():
    from src.visual.detector import VisualDetector

    class EmptyBoxes:
        def __init__(self):
            import torch
            self.xyxy = torch.zeros((0, 4))
            self.conf = torch.zeros((0,))
            self.cls = torch.zeros((0,))

    class EmptyResult:
        boxes = EmptyBoxes()

    class FakeModel:
        names = {0: "UAV"}
        def predict(self, image, **kw):
            return [EmptyResult()]

    detector = VisualDetector(FakeModel(), 640, 0.25, class_names={0: "UAV"})
    out = detector.detect(np.zeros((8, 8, 3), dtype=np.uint8))
    assert out.class_label == "no_drone"
    assert out.metadata["presence_probability"] == 0.0
    # confidence reports belief in ABSENCE and must not be reused as presence
    assert out.confidence == pytest.approx(0.75)


# --- context providers --------------------------------------------------


def test_null_context_returns_none_not_zero():
    assert NullContext().value(1_700_000_000.0) is None


def test_null_context_is_honest_about_being_empty():
    described = NullContext().describe()
    assert described["implemented"] is True
    assert "No contextual data source" in described["note"]


def test_time_of_day_context_distinguishes_night_from_day():
    ctx = TimeOfDayContext(night_value=0.7, day_value=0.3)
    noon = 1_700_000_000.0 - (1_700_000_000.0 % 86400) + 12 * 3600
    midnight = noon - 12 * 3600
    assert ctx.value(noon) == pytest.approx(0.3)
    assert ctx.value(midnight) == pytest.approx(0.7)


def test_time_of_day_marks_itself_uncalibrated():
    assert "UNCALIBRATED" in TimeOfDayContext().describe()["note"]


def test_aspirational_providers_are_listed_not_silently_missing():
    """The Phase 2 lesson: unimplemented things must be visible in code."""
    assert "adsb_crosscheck" in ASPIRATIONAL_PROVIDERS
    assert "geofence_proximity" in ASPIRATIONAL_PROVIDERS


# --- adaptive weighting mechanism --------------------------------------


def test_uniform_prior_means_ignorance_not_measurement():
    r = ModalityReliability()
    assert r.reliability == pytest.approx(0.5)
    assert r.calibrated is False


def test_correct_observations_raise_reliability():
    r = ModalityReliability()
    for _ in range(9):
        r.update(True)
    assert r.reliability > 0.8
    assert r.calibrated is True


def test_incorrect_observations_lower_reliability():
    r = ModalityReliability()
    for _ in range(9):
        r.update(False)
    assert r.reliability < 0.2


def test_beta_update_is_hand_checkable():
    """Beta(1,1) + 3 correct + 1 wrong -> Beta(4,2), mean 4/6."""
    r = ModalityReliability()
    for _ in range(3):
        r.update(True)
    r.update(False)
    assert (r.alpha, r.beta) == (4.0, 2.0)
    assert r.reliability == pytest.approx(4 / 6)


def test_uncalibrated_adaptive_weights_equal_the_fixed_weights():
    """Switching adaptation on must not silently change results."""
    base = {"rf": 0.35, "acoustic": 0.25, "visual": 0.30}
    adaptive = AdaptiveWeights(base_weights=base)
    for name, value in adaptive.weights().items():
        assert value == pytest.approx(base[name])
    assert adaptive.calibrated is False


def test_observations_shift_weight_toward_the_reliable_modality():
    adaptive = AdaptiveWeights(base_weights={"rf": 0.35, "acoustic": 0.25,
                                             "visual": 0.30})
    for _ in range(20):
        adaptive.observe("rf", True)
        adaptive.observe("visual", False)
    weights = adaptive.weights()
    assert weights["rf"] > 0.35
    assert weights["visual"] < 0.30
    assert adaptive.calibrated is True


def test_adaptive_weights_preserve_total_mass():
    base = {"rf": 0.35, "acoustic": 0.25, "visual": 0.30}
    adaptive = AdaptiveWeights(base_weights=base)
    adaptive.observe("rf", True)
    assert sum(adaptive.weights().values()) == pytest.approx(sum(base.values()))


def test_unknown_modality_observation_rejected():
    with pytest.raises(ValueError):
        AdaptiveWeights(base_weights={"rf": 1.0}).observe("lidar", True)


def test_adaptive_state_is_labelled_uncalibrated():
    state = AdaptiveWeights(base_weights={"rf": 0.35}).to_dict()
    assert state["calibrated"] is False
    assert "UNCALIBRATED" in state["status"]
