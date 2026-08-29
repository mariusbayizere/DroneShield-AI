"""Acoustic detector (Layer 2): raw audio in, `ModalityOutput` out.

The module fusion talks to. It owns the whole inference path -- log-mel
preprocessing plus the CNN forward pass -- and reports the wall-clock cost of
that whole path in `ModalityOutput.latency_ms`, because preprocessing is a
real part of the budget on a CPU-only target.

Usage:
    detector = AcousticDetector.from_checkpoint("weights/acoustic_cnn.pt")
    out = detector.detect(waveform)   # (N,) or (C, N) samples at 16 kHz

`AcousticDetector.untrained(...)` builds a randomly initialized detector for
latency benchmarking and plumbing tests. Anything it emits is tagged
`metadata["weights"] = "untrained_random_init"` -- its predictions are
meaningless and must never be reported as detection performance.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.acoustic.dataset import CLASSES
from src.acoustic.model import AcousticCNN
from src.acoustic.preprocess import preprocess_window, window_samples_for
from src.common.config import Config, load_config
from src.common.presence import presence_probability_from
from src.common.schema import ModalityOutput

MODALITY = "acoustic"


class AcousticDetector:
    """Runs the acoustic classification model and emits `ModalityOutput`."""

    def __init__(
        self,
        model: AcousticCNN,
        classes: list[str],
        sample_rate: int,
        n_fft: int,
        hop_length: int,
        n_mels: int,
        window_samples: int,
        stft_window: str = "hann",
        weights_source: str = "unknown",
    ):
        self.model = model.eval()
        self.classes = list(classes)
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.window_samples = window_samples
        self.stft_window = stft_window
        self.weights_source = weights_source

    @classmethod
    def from_checkpoint(
        cls, path: str | Path, config: Config | None = None
    ) -> "AcousticDetector":
        checkpoint = torch.load(Path(path), weights_only=False, map_location="cpu")
        model = AcousticCNN(**checkpoint["hyperparameters"])
        model.load_state_dict(checkpoint["state_dict"])
        spec = checkpoint["log_mel"]
        return cls(
            model=model,
            classes=list(checkpoint["classes"]),
            sample_rate=spec["sample_rate"],
            n_fft=spec["n_fft"],
            hop_length=spec["hop_length"],
            n_mels=spec["n_mels"],
            window_samples=spec["window_samples"],
            stft_window=spec.get("window", "hann"),
            weights_source=str(path),
        )

    @classmethod
    def untrained(cls, config: Config | None = None) -> "AcousticDetector":
        """Randomly initialized detector, for latency benchmarks only."""
        cfg = config or load_config()
        acoustic = cfg.acoustic
        mel = acoustic.log_mel
        window_samples = window_samples_for(mel.n_fft, mel.hop_length, mel.frames)
        model = AcousticCNN(
            num_classes=len(CLASSES),
            in_channels=1,
            conv_filters=list(acoustic.model.conv_filters),
            kernel_size=acoustic.model.kernel_size,
            dropout=acoustic.model.dropout,
        )
        return cls(
            model=model,
            classes=list(CLASSES),
            sample_rate=acoustic.sample_rate_hz,
            n_fft=mel.n_fft,
            hop_length=mel.hop_length,
            n_mels=mel.n_mels,
            window_samples=window_samples,
            stft_window=mel.window,
            weights_source="untrained_random_init",
        )

    def predict_proba(self, waveform: np.ndarray | torch.Tensor) -> np.ndarray:
        spec = preprocess_window(
            waveform,
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            window=self.stft_window,
        )
        with torch.inference_mode():
            logits = self.model(spec.unsqueeze(0))
            probs = torch.softmax(logits, dim=-1)[0]
        return probs.numpy()

    def detect(
        self,
        waveform: np.ndarray | torch.Tensor,
        timestamp: float | None = None,
        snr_db: float | None = None,
    ) -> ModalityOutput:
        """Classify one audio window and emit a `ModalityOutput`.

        Args:
            waveform: `(N,)` mono or `(C, N)` samples at `self.sample_rate`.
                int16 is accepted and scaled automatically.
            timestamp: capture time in epoch seconds; fusion aligns
                modalities on this field, so pass a real one when you have it.
            snr_db: optional measured SNR, passed through to metadata.
        """
        start = time.perf_counter()
        probs = self.predict_proba(waveform)
        latency_ms = (time.perf_counter() - start) * 1000.0

        best = int(np.argmax(probs))
        samples = int(np.asarray(waveform).shape[-1])
        probabilities = {name: float(p) for name, p in zip(self.classes, probs)}
        metadata: dict[str, Any] = {
            "sample_rate_hz": self.sample_rate,
            "weights": self.weights_source,
            "window_samples": samples,
            "window_seconds": round(samples / self.sample_rate, 4),
            "n_mels": self.n_mels,
            "probabilities": probabilities,
            # P(drone present), NOT P(argmax class) -- see src/common/presence.py.
            "presence_probability": presence_probability_from(probabilities),
        }
        if snr_db is not None:
            metadata["snr_db"] = float(snr_db)

        return ModalityOutput(
            modality=MODALITY,
            confidence=float(probs[best]),
            class_label=self.classes[best],
            timestamp=time.time() if timestamp is None else timestamp,
            latency_ms=latency_ms,
            metadata=metadata,
        )
