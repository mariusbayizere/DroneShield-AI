"""Tests for acoustic log-mel preprocessing.

The headline case is `test_rejects_the_shipped_config_combination`: the
config as shipped asked for a mel filterbank that cannot be built, and the
failure mode was silent.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.acoustic.preprocess import (
    hz_to_mel,
    log_mel_spectrogram,
    mel_filterbank,
    mel_to_hz,
    normalize_spectrogram,
    preprocess_window,
    standardize_waveform,
    to_float_waveform,
    window_samples_for,
)

SR = 16000
N_FFT = 1024
HOP = 256
N_MELS = 64
FRAMES = 64
WINDOW_SAMPLES = window_samples_for(N_FFT, HOP, FRAMES)


def tone(freq_hz, n_samples, sample_rate=SR, amplitude=0.4):
    t = np.arange(n_samples, dtype=np.float32) / sample_rate
    return (amplitude * np.sin(2 * np.pi * freq_hz * t)).astype(np.float32)


# ------------------------------------------------------------ mel scale


def test_mel_scale_roundtrips():
    hz = np.array([0.0, 100.0, 1000.0, 8000.0])
    assert np.allclose(mel_to_hz(hz_to_mel(hz)), hz, atol=1e-6)


def test_mel_scale_is_monotonic():
    hz = np.linspace(0, 8000, 50)
    assert np.all(np.diff(hz_to_mel(hz)) > 0)


# ------------------------------------------------------- filterbank


def test_filterbank_shape_and_no_empty_filters():
    bank = mel_filterbank(SR, N_FFT, N_MELS)
    assert tuple(bank.shape) == (N_MELS, N_FFT // 2 + 1)
    assert int((bank.sum(dim=1) == 0).sum()) == 0


def test_rejects_the_shipped_config_combination():
    """configs/default.yaml shipped n_mels=128 with a 25 ms window (400-point
    FFT). Four filters come out all-zero, so four mel bands would emit a
    constant for every input -- a silent feature bug. It must raise."""
    with pytest.raises(ValueError, match="all-zero"):
        mel_filterbank(SR, 400, 128)


def test_filterbank_error_names_the_numbers_needed_to_fix_it():
    with pytest.raises(ValueError) as excinfo:
        mel_filterbank(SR, 400, 128)
    message = str(excinfo.value)
    assert "128" in message and "400" in message and "201" in message


def test_filterbank_rejects_bad_frequency_range():
    with pytest.raises(ValueError, match="Nyquist"):
        mel_filterbank(SR, N_FFT, N_MELS, f_min=1000.0, f_max=100.0)


def test_filterbank_triangles_are_ordered_low_to_high():
    bank = mel_filterbank(SR, N_FFT, N_MELS).numpy()
    peaks = bank.argmax(axis=1)
    assert np.all(np.diff(peaks) >= 0)


# -------------------------------------------------------- conversion


def test_int16_is_scaled_to_unit_range():
    x = np.array([-32768, 0, 32767], dtype=np.int16)
    out = to_float_waveform(x)
    assert out.dtype == np.float32
    assert -1.01 <= out.min() and out.max() <= 1.01


def test_float_input_passes_through():
    x = np.array([0.5, -0.25], dtype=np.float32)
    assert np.allclose(to_float_waveform(x), x)


def test_standardize_removes_gain():
    """Two recordings of the same thing at different gain must standardize to
    the same signal -- absolute level is not a drone cue."""
    quiet = tone(200, 4096, amplitude=0.05)[None, :]
    loud = tone(200, 4096, amplitude=0.9)[None, :]
    assert np.allclose(standardize_waveform(quiet), standardize_waveform(loud), atol=1e-4)


def test_standardize_survives_silence():
    silence = np.zeros((1, 1024), dtype=np.float32)
    out = standardize_waveform(silence)
    assert np.isfinite(out).all()


# ------------------------------------------------------- spectrogram


def test_log_mel_shape():
    x = tone(440, WINDOW_SAMPLES)[None, :]
    spec = log_mel_spectrogram(x, SR, N_FFT, HOP, N_MELS)
    assert tuple(spec.shape) == (1, N_MELS, FRAMES)


def test_log_mel_locates_a_tone_in_the_right_band():
    """A pure tone must peak in the mel band containing its frequency."""
    bank = mel_filterbank(SR, N_FFT, N_MELS).numpy()
    freqs = np.linspace(0, SR / 2, N_FFT // 2 + 1)
    for hz in (500.0, 3000.0):
        spec = log_mel_spectrogram(tone(hz, WINDOW_SAMPLES)[None, :], SR, N_FFT, HOP, N_MELS)
        peak_band = int(spec[0].mean(dim=-1).argmax())
        expected = int(np.argmax(bank[:, np.argmin(np.abs(freqs - hz))] > 0))
        assert abs(peak_band - expected) <= 2, f"{hz} Hz landed in band {peak_band}, not ~{expected}"


def test_log_mel_rejects_short_input():
    with pytest.raises(ValueError, match="shorter than n_fft"):
        log_mel_spectrogram(np.zeros((1, 100), np.float32), SR, N_FFT, HOP, N_MELS)


def test_log_mel_rejects_wrong_rank():
    with pytest.raises(ValueError, match=r"\(C, N\)"):
        log_mel_spectrogram(np.zeros(WINDOW_SAMPLES, np.float32), SR, N_FFT, HOP, N_MELS)


def test_normalize_gives_zero_mean_unit_std():
    spec = torch.randn(1, N_MELS, FRAMES) * 5 + 3
    out = normalize_spectrogram(spec)
    assert abs(float(out.mean())) < 1e-5
    assert abs(float(out.std()) - 1.0) < 1e-3


# ------------------------------------------------ end-to-end contract


def test_preprocess_accepts_mono_and_channel_first():
    x = tone(300, WINDOW_SAMPLES)
    mono = preprocess_window(x, SR, N_FFT, HOP, N_MELS)
    channelled = preprocess_window(x[None, :], SR, N_FFT, HOP, N_MELS)
    assert tuple(mono.shape) == (1, N_MELS, FRAMES)
    assert torch.allclose(mono, channelled)


def test_preprocess_accepts_int16_directly():
    x = (tone(300, WINDOW_SAMPLES) * 20000).astype(np.int16)
    spec = preprocess_window(x, SR, N_FFT, HOP, N_MELS)
    assert torch.isfinite(spec).all()


def test_preprocess_is_deterministic():
    """Train and inference call this same function; it must not drift."""
    x = tone(300, WINDOW_SAMPLES)
    assert torch.equal(
        preprocess_window(x, SR, N_FFT, HOP, N_MELS),
        preprocess_window(x, SR, N_FFT, HOP, N_MELS),
    )


def test_preprocess_handles_readonly_memmap_slice(tmp_path):
    """Prepared shards are memory-mapped read-only; torch.from_numpy refuses
    to share memory with those."""
    path = tmp_path / "shard.npy"
    np.save(path, tone(300, WINDOW_SAMPLES * 2))
    memmap = np.load(path, mmap_mode="r")
    spec = preprocess_window(memmap[:WINDOW_SAMPLES], SR, N_FFT, HOP, N_MELS)
    assert torch.isfinite(spec).all()


def test_preprocess_ignores_gain_end_to_end():
    """A 40x gain difference must not change the model input.

    Tolerance is 5e-3, not exact: standardization makes the two waveforms
    identical only up to float32 rounding, and the log10 in the mel step
    magnifies that residue in low-energy bands. Measured worst-case
    divergence is ~2e-3, so this catches a real scale leak while tolerating
    arithmetic noise.
    """
    quiet = tone(700, WINDOW_SAMPLES, amplitude=0.02)
    loud = tone(700, WINDOW_SAMPLES, amplitude=0.8)
    a = preprocess_window(quiet, SR, N_FFT, HOP, N_MELS)
    b = preprocess_window(loud, SR, N_FFT, HOP, N_MELS)
    assert float((a - b).abs().max()) < 5e-3


def test_window_samples_for_is_exact_inverse():
    n = window_samples_for(N_FFT, HOP, FRAMES)
    spec = log_mel_spectrogram(np.zeros((1, n), np.float32), SR, N_FFT, HOP, N_MELS)
    assert spec.shape[-1] == FRAMES
