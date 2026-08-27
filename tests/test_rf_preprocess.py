"""RF preprocessing on synthetic signals (src/rf/preprocess.py)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.rf.preprocess import (
    logpower_spectrogram,
    normalize_spectrogram,
    preprocess_window,
    standardize_raw,
    window_samples_for,
)

N_FFT = 64
HOP = 32
FRAMES = 8


def make_pair(n_samples: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 1.0, size=(2, n_samples)).astype(np.float32)


def test_window_samples_is_exact_inverse_of_frame_count():
    n = window_samples_for(N_FFT, HOP, FRAMES)
    assert n == (FRAMES - 1) * HOP + N_FFT
    spec = logpower_spectrogram(make_pair(n), N_FFT, HOP)
    assert spec.shape[-1] == FRAMES


def test_config_window_samples_matches_config_stft_params():
    """configs/default.yaml must stay internally consistent."""
    from src.common.config import load_config

    stft = load_config().rf.stft
    assert stft.window_samples == window_samples_for(stft.n_fft, stft.hop_length, stft.frames)


def test_spectrogram_shape_is_channels_freq_frames():
    n = window_samples_for(N_FFT, HOP, FRAMES)
    spec = logpower_spectrogram(make_pair(n), N_FFT, HOP)
    assert spec.shape == (2, N_FFT // 2 + 1, FRAMES)
    assert spec.dtype == torch.float32


def test_standardize_raw_zero_mean_unit_std_per_channel():
    x = np.stack([np.arange(100, dtype=np.float32) * 3.0 + 7.0, np.ones(100, dtype=np.float32)])
    out = standardize_raw(x)
    assert out[0].mean() == pytest.approx(0.0, abs=1e-5)
    assert out[0].std() == pytest.approx(1.0, abs=1e-4)
    # A constant channel has zero variance: must not produce NaN/inf.
    assert np.isfinite(out[1]).all()


def test_standardize_raw_removes_gain_differences():
    """Absolute receiver gain must not survive into the model input."""
    base = make_pair(512, seed=3)
    assert np.allclose(standardize_raw(base), standardize_raw(base * 17.0), atol=1e-4)


def test_normalize_spectrogram_is_per_channel():
    spec = torch.stack([torch.full((5, 4), 3.0), torch.arange(20.0).reshape(5, 4)])
    out = normalize_spectrogram(spec)
    assert out.shape == spec.shape
    assert torch.isfinite(out).all()
    assert out[1].mean().item() == pytest.approx(0.0, abs=1e-5)


def test_preprocess_window_output_is_finite_and_normalized():
    n = window_samples_for(N_FFT, HOP, FRAMES)
    spec = preprocess_window(make_pair(n), N_FFT, HOP)
    assert spec.shape == (2, N_FFT // 2 + 1, FRAMES)
    assert torch.isfinite(spec).all()
    for channel in spec:
        assert channel.mean().item() == pytest.approx(0.0, abs=1e-4)


def test_preprocess_window_is_deterministic():
    n = window_samples_for(N_FFT, HOP, FRAMES)
    pair = make_pair(n, seed=11)
    assert torch.equal(preprocess_window(pair, N_FFT, HOP), preprocess_window(pair, N_FFT, HOP))


def test_preprocess_window_accepts_single_receiver_block():
    n = window_samples_for(N_FFT, HOP, FRAMES)
    single = make_pair(n)[0]
    spec = preprocess_window(single, N_FFT, HOP)
    assert spec.shape[0] == 2
    assert torch.equal(spec[0], spec[1])


def test_tone_shows_up_in_the_expected_frequency_bin():
    """A pure tone must dominate its own bin -- catches STFT misconfiguration."""
    n = window_samples_for(N_FFT, HOP, FRAMES)
    t = np.arange(n, dtype=np.float32)
    bin_index = 10
    tone = np.sin(2 * np.pi * (bin_index / N_FFT) * t).astype(np.float32)
    spec = logpower_spectrogram(np.stack([tone, tone]), N_FFT, HOP)
    assert int(spec[0].mean(dim=-1).argmax()) == bin_index


def test_signal_shorter_than_n_fft_is_rejected():
    with pytest.raises(ValueError, match="shorter than n_fft"):
        logpower_spectrogram(make_pair(N_FFT - 1), N_FFT, HOP)


def test_wrong_channel_count_is_rejected():
    with pytest.raises(ValueError, match="2 receiver channels"):
        preprocess_window(np.zeros((3, 512), dtype=np.float32), N_FFT, HOP)


def test_unsupported_window_name_is_rejected():
    with pytest.raises(ValueError, match="Unsupported STFT window"):
        logpower_spectrogram(make_pair(512), N_FFT, HOP, window="triangular")
