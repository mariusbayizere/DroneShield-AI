"""RF detector -> ModalityOutput contract (src/rf/detector.py).

Also the Phase 1 replacement for the Phase 0 stub-pipeline test: a real
detection module must drop into the fusion layer with no glue code.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
import torch

from src.common.config import load_config
from src.common.schema import ModalityOutput
from src.fusion.stub_fusion import stub_fuse
from src.rf.detector import RFDetector
from src.rf.model import RFSpectrogramCNN


@pytest.fixture(scope="module")
def detector():
    return RFDetector.untrained(load_config(), num_threads=1)


def make_pair(n_samples, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 1.0, size=(2, n_samples)).astype(np.float32)


def test_detect_emits_a_valid_modality_output(detector):
    out = detector.detect(make_pair(detector.window_samples))

    assert isinstance(out, ModalityOutput)
    assert out.modality == "rf"
    assert 0.0 <= out.confidence <= 1.0
    assert out.class_label in detector.classes
    assert out.latency_ms > 0.0  # measured, not hardcoded


def test_untrained_weights_are_flagged_in_metadata(detector):
    """An untrained detector must never look like a trained one."""
    out = detector.detect(make_pair(detector.window_samples))
    assert out.metadata["weights"] == "untrained_random_init"


def test_metadata_carries_band_task_and_probabilities(detector):
    out = detector.detect(make_pair(detector.window_samples))
    assert out.metadata["band"] == "2.4GHz"
    assert out.metadata["task"] == detector.task
    probabilities = out.metadata["probabilities"]
    assert set(probabilities) == set(detector.classes)
    assert sum(probabilities.values()) == pytest.approx(1.0, abs=1e-5)
    assert probabilities[out.class_label] == pytest.approx(out.confidence, abs=1e-6)


def test_confidence_is_the_max_probability(detector):
    pair = make_pair(detector.window_samples, seed=5)
    probs = detector.predict_proba(pair)
    out = detector.detect(pair)
    assert out.confidence == pytest.approx(float(probs.max()), abs=1e-6)
    assert out.class_label == detector.classes[int(probs.argmax())]


def test_capture_timestamp_is_preserved_for_fusion_alignment(detector):
    """Fusion aligns modalities on timestamp -- it must be the capture time."""
    captured_at = time.time() - 42.0
    out = detector.detect(make_pair(detector.window_samples), timestamp=captured_at)
    assert out.timestamp == pytest.approx(captured_at)


def test_optional_snr_is_passed_through(detector):
    out = detector.detect(make_pair(detector.window_samples), snr_db=11.5)
    assert out.metadata["snr_db"] == pytest.approx(11.5)


def test_detect_is_deterministic_in_eval_mode(detector):
    pair = make_pair(detector.window_samples, seed=9)
    assert detector.detect(pair).class_label == detector.detect(pair).class_label
    assert detector.detect(pair).confidence == pytest.approx(detector.detect(pair).confidence)


def test_output_feeds_fusion_without_glue_code(detector):
    """The Phase 0 promise, now with a real module on one of the inputs."""
    from src.common.dummy_emitter import emit_dummy_detection

    outputs = [
        detector.detect(make_pair(detector.window_samples)),
        emit_dummy_detection(modality="acoustic", confidence=0.6),
        emit_dummy_detection(modality="visual", confidence=0.4),
    ]
    fused = stub_fuse(outputs)
    assert 0.0 <= fused <= 1.0


def test_checkpoint_round_trip(tmp_path):
    cfg = load_config()
    classes = ["no_drone", "bebop", "ar", "phantom"]
    model = RFSpectrogramCNN(
        num_classes=len(classes),
        conv_filters=list(cfg.rf.model.conv_filters),
        kernel_size=cfg.rf.model.kernel_size,
        dropout=cfg.rf.model.dropout,
    )
    stft = dict(cfg.rf.stft.to_dict())
    path = tmp_path / "rf_cnn.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyperparameters": model.hyperparameters(),
            "classes": classes,
            "task": "drone_type",
            "stft": stft,
            "splits": {"train": [], "val": [], "test": []},
            "manifest": "unused",
        },
        path,
    )

    loaded = RFDetector.from_checkpoint(path, num_threads=1)
    assert loaded.classes == classes
    assert loaded.task == "drone_type"
    assert loaded.window_samples == stft["window_samples"]

    pair = make_pair(loaded.window_samples, seed=3)
    out = loaded.detect(pair)
    assert out.metadata["weights"] == str(path)

    model.eval()
    with torch.inference_mode():
        expected = torch.softmax(model(loaded_spec(loaded, pair)), dim=-1).squeeze(0).numpy()
    assert np.allclose(loaded.predict_proba(pair), expected, atol=1e-6)


def loaded_spec(detector: RFDetector, pair: np.ndarray) -> torch.Tensor:
    from src.rf.preprocess import preprocess_window

    return preprocess_window(
        pair,
        n_fft=detector.stft["n_fft"],
        hop_length=detector.stft["hop_length"],
        window=detector.stft.get("window", "hann"),
    ).unsqueeze(0)


def test_missing_checkpoint_gives_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="train_rf.py"):
        RFDetector.from_checkpoint(tmp_path / "absent.pt")


def test_class_count_mismatch_is_rejected():
    model = RFSpectrogramCNN(num_classes=3)
    with pytest.raises(ValueError, match="class names"):
        RFDetector(
            model=model,
            classes=["a", "b"],
            task="drone_type",
            stft={"n_fft": 256, "hop_length": 128, "frames": 128, "window_samples": 16512},
            weights_source="test",
        )
