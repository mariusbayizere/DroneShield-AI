"""RF detector (Layer 1): raw receiver samples in, `ModalityOutput` out.

This is the module the fusion layer actually talks to. It owns the whole
inference path — STFT preprocessing plus the CNN forward pass — and reports
the wall-clock cost of that whole path in `ModalityOutput.latency_ms`, not
just the forward pass, because preprocessing is a real part of the budget on
a CPU-only target.

Usage:
    detector = RFDetector.from_checkpoint("weights/rf_cnn.pt")
    out = detector.detect(pair)   # pair: (2, window_samples) raw L/H samples

`RFDetector.untrained(...)` builds a randomly initialized detector for
latency benchmarking and plumbing tests. Anything it emits is tagged
`metadata["weights"] = "untrained_random_init"` — its class predictions are
meaningless and must never be reported as detection performance.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.common.config import Config, load_config
from src.common.schema import ModalityOutput
from src.rf.labels import canonical_label_order, order_labels
from src.rf.model import RFSpectrogramCNN
from src.common.presence import presence_probability_from
from src.rf.preprocess import preprocess_window, window_samples_for

MODALITY = "rf"

#: DroneRF was recorded across the 80 MHz 2.4 GHz ISM band, split into a
#: lower and an upper 40 MHz half by two receivers.
BAND_LABEL = "2.4GHz"


class RFDetector:
    """Runs the RF classification model and emits `ModalityOutput`."""

    def __init__(
        self,
        model: RFSpectrogramCNN,
        classes: list[str],
        task: str,
        stft: dict[str, Any],
        weights_source: str,
        num_threads: int | None = None,
    ):
        if len(classes) != model.num_classes:
            raise ValueError(
                f"model has {model.num_classes} outputs but {len(classes)} class names given"
            )
        if num_threads is not None:
            torch.set_num_threads(num_threads)

        self.model = model.eval()
        self.classes = list(classes)
        self.task = task
        self.stft = dict(stft)
        self.weights_source = weights_source
        self.window_samples = int(
            self.stft.get(
                "window_samples",
                window_samples_for(
                    self.stft["n_fft"], self.stft["hop_length"], self.stft.get("frames", 128)
                ),
            )
        )

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        num_threads: int | None = None,
    ) -> RFDetector:
        """Load a detector from a checkpoint written by `scripts/train_rf.py`."""
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"RF checkpoint not found: {checkpoint_path}\n"
                "Train one first: python scripts/train_rf.py"
            )
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model = RFSpectrogramCNN(**ckpt["hyperparameters"])
        model.load_state_dict(ckpt["state_dict"])
        return cls(
            model=model,
            classes=ckpt["classes"],
            task=ckpt["task"],
            stft=ckpt["stft"],
            weights_source=str(checkpoint_path),
            num_threads=num_threads,
        )

    @classmethod
    def untrained(
        cls,
        cfg: Config | None = None,
        classes: list[str] | None = None,
        task: str | None = None,
        num_threads: int | None = None,
    ) -> RFDetector:
        """Randomly initialized detector for benchmarking and wiring tests.

        Emits `metadata["weights"] = "untrained_random_init"`. Its predictions
        carry no information — use it for latency and plumbing only.
        """
        cfg = cfg or load_config()
        task = task or cfg.rf.dataset.task
        classes = classes or order_labels(canonical_label_order(task), task)
        stft = dict(cfg.rf.stft.to_dict())
        model = RFSpectrogramCNN(
            num_classes=len(classes),
            conv_filters=list(cfg.rf.model.conv_filters),
            kernel_size=cfg.rf.model.kernel_size,
            dropout=cfg.rf.model.dropout,
        )
        return cls(
            model=model,
            classes=classes,
            task=task,
            stft=stft,
            weights_source="untrained_random_init",
            num_threads=num_threads,
        )

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict_proba(self, pair: np.ndarray | torch.Tensor) -> np.ndarray:
        """Class probabilities for one `(2, N)` raw L/H window."""
        spec = preprocess_window(
            pair,
            n_fft=self.stft["n_fft"],
            hop_length=self.stft["hop_length"],
            window=self.stft.get("window", "hann"),
        )
        with torch.inference_mode():
            logits = self.model(spec.unsqueeze(0))
            probs = torch.softmax(logits, dim=-1)
        return probs.squeeze(0).numpy()

    def detect(
        self,
        pair: np.ndarray | torch.Tensor,
        timestamp: float | None = None,
        snr_db: float | None = None,
    ) -> ModalityOutput:
        """Classify one raw L/H window and emit a `ModalityOutput`.

        Args:
            pair: `(2, N)` raw receiver samples (lower half, upper half).
            timestamp: capture time of the observation in epoch seconds.
                Defaults to now, but callers with real capture timestamps
                should pass them — fusion aligns modalities on this field.
            snr_db: optional measured SNR, passed through to metadata.
        """
        start = time.perf_counter()
        probs = self.predict_proba(pair)
        latency_ms = (time.perf_counter() - start) * 1000.0

        best = int(np.argmax(probs))
        probabilities = {name: float(p) for name, p in zip(self.classes, probs)}
        metadata: dict[str, Any] = {
            "band": BAND_LABEL,
            "task": self.task,
            "weights": self.weights_source,
            "window_samples": int(np.asarray(pair).shape[-1]),
            "probabilities": probabilities,
            # P(drone present), NOT P(argmax class). Fusion needs evidence of
            # presence; `confidence` is confidence in whichever label won, so
            # for a `no_drone` prediction it is evidence of ABSENCE. Summing
            # every non-no_drone class keeps this correct for the binary,
            # drone_type and flight_mode tasks alike.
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
