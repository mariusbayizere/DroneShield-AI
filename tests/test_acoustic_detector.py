"""Tests for the acoustic model and the ModalityOutput contract."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.acoustic.detector import MODALITY, AcousticDetector
from src.acoustic.model import AcousticCNN
from src.common.schema import ModalityOutput


# --------------------------------------------------------------- model


def test_model_forward_shape():
    model = AcousticCNN(num_classes=2)
    assert tuple(model(torch.randn(3, 1, 64, 28)).shape) == (3, 2)


def test_model_is_frame_count_agnostic():
    """Global pooling means changing the window length is not a crash."""
    model = AcousticCNN(num_classes=2)
    for frames in (14, 28, 101):
        assert tuple(model(torch.randn(2, 1, 64, frames)).shape) == (2, 2)


def test_model_rejects_one_class():
    with pytest.raises(ValueError, match="num_classes must be >= 2"):
        AcousticCNN(num_classes=1)


def test_model_rejects_empty_filters():
    with pytest.raises(ValueError, match="conv_filters must not be empty"):
        AcousticCNN(num_classes=2, conv_filters=[])


def test_model_rejects_wrong_rank():
    model = AcousticCNN(num_classes=2)
    with pytest.raises(ValueError, match=r"\(B, C, F, T\)"):
        model(torch.randn(1, 64, 28))


def test_hyperparameters_roundtrip():
    """from_checkpoint rebuilds the model from exactly this dict."""
    model = AcousticCNN(num_classes=2, conv_filters=(8, 16), kernel_size=5, dropout=0.1)
    rebuilt = AcousticCNN(**model.hyperparameters())
    assert rebuilt.hyperparameters() == model.hyperparameters()
    assert rebuilt.num_parameters() == model.num_parameters()


def test_model_stays_small_enough_for_cpu():
    model = AcousticCNN(num_classes=2)
    assert model.num_parameters() < 200_000


# ------------------------------------------------------------ detector


@pytest.fixture(scope="module")
def detector():
    return AcousticDetector.untrained()


def test_detect_emits_modality_output(detector):
    x = np.zeros(detector.window_samples, dtype=np.int16)
    out = detector.detect(x)
    assert isinstance(out, ModalityOutput)
    assert out.modality == MODALITY


def test_detect_confidence_is_a_probability(detector):
    rng = np.random.default_rng(0)
    for _ in range(3):
        x = (rng.normal(0, 3000, detector.window_samples)).astype(np.int16)
        out = detector.detect(x)
        assert 0.0 <= out.confidence <= 1.0
        assert out.class_label in detector.classes


def test_detect_probabilities_sum_to_one(detector):
    x = (np.random.default_rng(1).normal(0, 3000, detector.window_samples)).astype(np.int16)
    probs = detector.detect(x).metadata["probabilities"]
    assert abs(sum(probs.values()) - 1.0) < 1e-5


def test_latency_covers_preprocessing_not_just_forward(detector):
    """The reported latency is the whole path, which is the number that
    matters on a CPU-only target."""
    x = np.zeros(detector.window_samples, dtype=np.int16)
    out = detector.detect(x)
    assert out.latency_ms > 0.0


def test_untrained_is_tagged_so_it_cannot_be_reported_as_performance(detector):
    x = np.zeros(detector.window_samples, dtype=np.int16)
    assert detector.detect(x).metadata["weights"] == "untrained_random_init"


def test_detect_accepts_mono_and_channel_first(detector):
    x = (np.random.default_rng(2).normal(0, 3000, detector.window_samples)).astype(np.int16)
    a = detector.detect(x).metadata["probabilities"]
    b = detector.detect(x[None, :]).metadata["probabilities"]
    assert a == pytest.approx(b, abs=1e-6)


def test_detect_records_window_duration(detector):
    x = np.zeros(detector.window_samples, dtype=np.int16)
    meta = detector.detect(x).metadata
    assert meta["window_seconds"] == pytest.approx(
        detector.window_samples / detector.sample_rate, abs=1e-4
    )


def test_detect_passes_through_timestamp_and_snr(detector):
    x = np.zeros(detector.window_samples, dtype=np.int16)
    out = detector.detect(x, timestamp=1234.5, snr_db=7.25)
    assert out.timestamp == 1234.5
    assert out.metadata["snr_db"] == 7.25


def test_detect_is_deterministic_in_eval_mode(detector):
    """Dropout must be off: fusion cannot cope with a detector that gives two
    answers for one observation."""
    x = (np.random.default_rng(3).normal(0, 3000, detector.window_samples)).astype(np.int16)
    assert detector.detect(x).metadata["probabilities"] == \
        detector.detect(x).metadata["probabilities"]
