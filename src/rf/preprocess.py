"""RF preprocessing: raw DroneRF samples -> log-power STFT spectrograms.

A DroneRF segment is recorded by two receivers that each cover one 40 MHz
half of the 80 MHz 2.4 GHz band ("L" = lower half, "H" = upper half), giving
1,000,000 samples per half per segment. We treat the two halves as two
channels of the same observation, so one training/inference example is a
tensor of shape `(2, n_freq, n_frames)`:

    channel 0 = lower spectrum half (L)
    channel 1 = upper spectrum half (H)

This keeps the receiver pairing intact instead of flattening it away, and it
matches the `ModalityOutput` contract: one fused RF decision per observation,
not one per receiver.

The same function is used at dataset-preparation time and at inference time
(`src/rf/detector.py`), so there is exactly one definition of "what the model
sees" and no train/serve skew.
"""

from __future__ import annotations

import functools

import numpy as np
import torch

EPS = 1e-10


def window_samples_for(n_fft: int, hop_length: int, frames: int) -> int:
    """Number of raw samples that produces exactly `frames` STFT frames.

    With `center=False`, torch.stft yields `1 + (N - n_fft) // hop` frames,
    so the exact inverse is `N = (frames - 1) * hop + n_fft`.
    """
    if frames < 1:
        raise ValueError(f"frames must be >= 1, got {frames}")
    return (frames - 1) * hop_length + n_fft


@functools.lru_cache(maxsize=8)
def _get_window(name: str, n_fft: int) -> torch.Tensor:
    """Cached analysis window tensor (cache avoids reallocating per call)."""
    builders = {
        "hann": torch.hann_window,
        "hamming": torch.hamming_window,
        "blackman": torch.blackman_window,
    }
    key = name.strip().lower()
    if key not in builders:
        raise ValueError(f"Unsupported STFT window {name!r}, expected one of {sorted(builders)}")
    return builders[key](n_fft, dtype=torch.float32)


def standardize_raw(x: np.ndarray) -> np.ndarray:
    """Zero-mean / unit-std each channel of a raw `(C, N)` sample block.

    DroneRF CSVs hold raw receiver ADC values whose absolute scale carries no
    class information (it depends on gain and range), so we remove it before
    anything downstream sees it.
    """
    x = np.asarray(x, dtype=np.float32)
    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True)
    return (x - mean) / np.maximum(std, EPS)


def logpower_spectrogram(
    x: torch.Tensor | np.ndarray,
    n_fft: int,
    hop_length: int,
    window: str = "hann",
) -> torch.Tensor:
    """Compute a log-power STFT spectrogram for a `(C, N)` signal block.

    Returns:
        Tensor of shape `(C, n_fft // 2 + 1, frames)` in dB, where
        `frames = 1 + (N - n_fft) // hop_length`.
    """
    if not isinstance(x, torch.Tensor):
        arr = np.asarray(x, dtype=np.float32)
        # Windows sliced out of a memory-mapped shard are read-only, and
        # torch.from_numpy refuses to share memory with those without warning.
        x = torch.from_numpy(arr if arr.flags.writeable else arr.copy())
    x = x.to(torch.float32)
    if x.ndim != 2:
        raise ValueError(f"expected a (C, N) block, got shape {tuple(x.shape)}")
    if x.shape[-1] < n_fft:
        raise ValueError(
            f"signal length {x.shape[-1]} is shorter than n_fft={n_fft}; "
            "check rf.stft.window_samples in the config"
        )

    spec = torch.stft(
        x,
        n_fft=n_fft,
        hop_length=hop_length,
        window=_get_window(window, n_fft),
        center=False,
        return_complex=True,
    )
    power = spec.real**2 + spec.imag**2
    return 10.0 * torch.log10(power + EPS)


def normalize_spectrogram(spec: torch.Tensor) -> torch.Tensor:
    """Per-channel zero-mean / unit-std normalization of a `(C, F, T)` spec.

    Done per example rather than with dataset-wide statistics so that a live
    detector needs no calibration state to match training conditions.
    """
    mean = spec.mean(dim=(-2, -1), keepdim=True)
    std = spec.std(dim=(-2, -1), keepdim=True)
    return (spec - mean) / torch.clamp(std, min=EPS)


def preprocess_window(
    pair: torch.Tensor | np.ndarray,
    n_fft: int,
    hop_length: int,
    window: str = "hann",
    standardize_input: bool = True,
) -> torch.Tensor:
    """Full raw-window -> model-input transform.

    Args:
        pair: `(2, N)` raw samples, channel 0 = lower half, 1 = upper half.
            A `(N,)` single-receiver block is accepted and duplicated across
            both channels so single-receiver deployments still run.
        n_fft, hop_length, window: STFT parameters (from `rf.stft` config).
        standardize_input: standardize raw amplitudes before the STFT. Skip
            only when the caller already standardized (e.g. prepared shards).

    Returns:
        Normalized log-power spectrogram, shape `(2, n_fft // 2 + 1, frames)`.
    """
    arr = np.asarray(pair, dtype=np.float32) if not isinstance(pair, torch.Tensor) else pair
    if arr.ndim == 1:
        arr = np.stack([arr, arr]) if isinstance(arr, np.ndarray) else torch.stack([arr, arr])
    if arr.shape[0] != 2:
        raise ValueError(f"expected 2 receiver channels (L, H), got shape {tuple(arr.shape)}")

    if standardize_input:
        arr = standardize_raw(np.asarray(arr, dtype=np.float32))
    return normalize_spectrogram(logpower_spectrogram(arr, n_fft, hop_length, window))
