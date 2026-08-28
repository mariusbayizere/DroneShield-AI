"""Acoustic preprocessing: raw waveform -> log-mel spectrograms.

DADS clips are 16 kHz mono int16 WAV of *variable* length (0.32 s to 10 s),
unlike DroneRF's uniform segments, so windowing happens here rather than
being implied by the file layout.

One example is `(1, n_mels, frames)`: a single channel, because the corpus is
mono. The config describes a 4-mic tetrahedral array, but no multi-channel
audio is in play -- see `docs/phase2_acoustic.md`. The channel axis is kept
so a future multi-channel dataset drops in without reshaping the model.

The mel filterbank is built here in numpy rather than pulled from torchaudio:
torchaudio is not on the project's approved dependency list, and its file I/O
needs TorchCodec, which is not installed. `torch.stft` (torch *is* approved)
does the transform, exactly as `src/rf/preprocess.py` does.

The same function runs at dataset-preparation time and at inference time
(`src/acoustic/detector.py`), so there is one definition of "what the model
sees" and no train/serve skew.
"""

from __future__ import annotations

import functools

import numpy as np
import torch

EPS = 1e-10
INT16_SCALE = 32768.0


def window_samples_for(n_fft: int, hop_length: int, frames: int) -> int:
    """Samples that produce exactly `frames` STFT frames with center=False."""
    if frames < 1:
        raise ValueError(f"frames must be >= 1, got {frames}")
    return (frames - 1) * hop_length + n_fft


def hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    """HTK mel scale."""
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


@functools.lru_cache(maxsize=8)
def mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    f_min: float = 0.0,
    f_max: float | None = None,
) -> torch.Tensor:
    """Triangular mel filterbank, shape `(n_mels, n_fft // 2 + 1)`.

    **Refuses to return a degenerate bank.** If `n_mels` is too high for the
    number of FFT bins, triangles collapse between adjacent bins and some
    filters come out all-zero -- those mel bands then emit a constant for
    every input, which looks like a working feature and silently wastes model
    capacity. The shipped config asked for `n_mels=128` with a 25 ms window
    (400-point FFT, 201 bins), which does exactly this. Failing loudly here
    is the difference between a config bug and a mysterious accuracy ceiling.
    """
    if f_max is None:
        f_max = sample_rate / 2.0
    if not 0.0 <= f_min < f_max <= sample_rate / 2.0:
        raise ValueError(f"need 0 <= f_min < f_max <= Nyquist, got {f_min}..{f_max}")

    n_freqs = n_fft // 2 + 1
    freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float64)
    points = mel_to_hz(np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2))

    bank = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(n_mels):
        left, center, right = points[m], points[m + 1], points[m + 2]
        rising = (freqs - left) / max(center - left, EPS)
        falling = (right - freqs) / max(right - center, EPS)
        bank[m] = np.maximum(0.0, np.minimum(rising, falling))

    empty = int((bank.sum(axis=1) == 0).sum())
    if empty:
        raise ValueError(
            f"{empty} of {n_mels} mel filters are all-zero for n_fft={n_fft} at "
            f"{sample_rate} Hz ({n_freqs} bins). Lower n_mels or raise n_fft."
        )
    return torch.from_numpy(bank)


def to_float_waveform(x: np.ndarray | torch.Tensor) -> np.ndarray:
    """int16 PCM (or anything else) -> float32 in roughly [-1, 1]."""
    arr = x.numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    if arr.dtype == np.int16:
        arr = arr.astype(np.float32) / INT16_SCALE
    return arr.astype(np.float32, copy=False)


def standardize_waveform(x: np.ndarray) -> np.ndarray:
    """Zero-mean / unit-std per channel.

    Recording gain varies across the sources DADS aggregates, and absolute
    level is not a drone cue -- a loud recording of nothing is still nothing.
    """
    arr = np.asarray(x, dtype=np.float32)
    mean = arr.mean(axis=-1, keepdims=True)
    std = arr.std(axis=-1, keepdims=True)
    return (arr - mean) / np.maximum(std, EPS)


@functools.lru_cache(maxsize=8)
def _get_window(name: str, n_fft: int) -> torch.Tensor:
    builders = {
        "hann": torch.hann_window,
        "hamming": torch.hamming_window,
        "blackman": torch.blackman_window,
    }
    key = name.lower()
    if key not in builders:
        raise ValueError(f"unsupported window {name!r}; expected one of {sorted(builders)}")
    return builders[key](n_fft, dtype=torch.float32)


def log_mel_spectrogram(
    x: torch.Tensor | np.ndarray,
    sample_rate: int,
    n_fft: int,
    hop_length: int,
    n_mels: int,
    window: str = "hann",
) -> torch.Tensor:
    """Log-mel spectrogram of a `(C, N)` waveform, shape `(C, n_mels, frames)`."""
    if not isinstance(x, torch.Tensor):
        arr = np.asarray(x, dtype=np.float32)
        # Slices of a memory-mapped shard are read-only; torch.from_numpy
        # will not share memory with those.
        x = torch.from_numpy(arr if arr.flags.writeable else arr.copy())
    x = x.to(torch.float32)
    if x.ndim != 2:
        raise ValueError(f"expected a (C, N) waveform, got shape {tuple(x.shape)}")
    if x.shape[-1] < n_fft:
        raise ValueError(
            f"waveform length {x.shape[-1]} is shorter than n_fft={n_fft}; "
            "check acoustic.log_mel.window_samples in the config"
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
    bank = mel_filterbank(sample_rate, n_fft, n_mels)
    mel = torch.matmul(bank, power)
    return 10.0 * torch.log10(mel + EPS)


def normalize_spectrogram(spec: torch.Tensor) -> torch.Tensor:
    """Per-channel zero-mean / unit-std, so no calibration state is needed."""
    mean = spec.mean(dim=(-2, -1), keepdim=True)
    std = spec.std(dim=(-2, -1), keepdim=True)
    return (spec - mean) / torch.clamp(std, min=EPS)


def preprocess_window(
    waveform: torch.Tensor | np.ndarray,
    sample_rate: int,
    n_fft: int,
    hop_length: int,
    n_mels: int,
    window: str = "hann",
    standardize_input: bool = True,
) -> torch.Tensor:
    """Full raw-window -> model-input transform.

    Args:
        waveform: `(N,)` mono or `(C, N)` multi-channel samples. int16 is
            scaled to float automatically.
        standardize_input: skip only when the caller already standardized
            (prepared shards store standardized audio).

    Returns:
        Normalized log-mel spectrogram, shape `(C, n_mels, frames)`.
    """
    arr = to_float_waveform(waveform)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"expected (N,) or (C, N), got shape {arr.shape}")

    if standardize_input:
        arr = standardize_waveform(arr)
    return normalize_spectrogram(
        log_mel_spectrogram(arr, sample_rate, n_fft, hop_length, n_mels, window)
    )
