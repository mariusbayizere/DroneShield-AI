"""CNN classifier over dual-receiver RF spectrograms (Layer 1).

Input is the `(2, F, T)` log-power spectrogram produced by
`src/rf/preprocess.py` — channel 0 the lower 40 MHz half of the 2.4 GHz band,
channel 1 the upper half.

The architecture is deliberately small. The deployment target is CPU-only
(i7-class, 16 GB), and RF drone signatures are narrow, strongly structured
patterns in the time-frequency plane; a 3-block CNN with global average
pooling has enough capacity for that while keeping the forward pass in the
low-milliseconds range. Layer widths, kernel size, and dropout come from
`rf.model` in `configs/default.yaml` rather than being hardcoded here.

Global average pooling (instead of a flatten + big dense layer) keeps the
parameter count low and makes the classifier tolerant of changing the STFT
frame count without a shape mismatch.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class RFSpectrogramCNN(nn.Module):
    """Small 2-D CNN over `(2, F, T)` RF spectrograms."""

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 2,
        conv_filters: Sequence[int] = (32, 64, 128),
        kernel_size: int = 3,
        dropout: float = 0.3,
    ):
        super().__init__()
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")
        if not conv_filters:
            raise ValueError("conv_filters must not be empty")

        blocks: list[nn.Module] = []
        channels = in_channels
        for width in conv_filters:
            blocks.append(
                nn.Sequential(
                    nn.Conv2d(channels, width, kernel_size, padding=kernel_size // 2, bias=False),
                    nn.BatchNorm2d(width),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                )
            )
            channels = width

        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(channels, num_classes)

        self.num_classes = num_classes
        self.in_channels = in_channels
        self.conv_filters = list(conv_filters)
        self.kernel_size = kernel_size
        self.dropout_p = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map a `(B, 2, F, T)` batch of spectrograms to `(B, num_classes)` logits."""
        if x.ndim != 4:
            raise ValueError(f"expected a (B, C, F, T) batch, got shape {tuple(x.shape)}")
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(self.dropout(x))

    def hyperparameters(self) -> dict:
        """Constructor arguments, for checkpointing and MLflow logging."""
        return {
            "num_classes": self.num_classes,
            "in_channels": self.in_channels,
            "conv_filters": self.conv_filters,
            "kernel_size": self.kernel_size,
            "dropout": self.dropout_p,
        }

    def num_parameters(self, trainable_only: bool = True) -> int:
        return sum(
            p.numel() for p in self.parameters() if p.requires_grad or not trainable_only
        )


def build_model(cfg, num_classes: int) -> RFSpectrogramCNN:
    """Construct an `RFSpectrogramCNN` from the `rf.model` config block."""
    model_cfg = cfg.rf.model
    return RFSpectrogramCNN(
        num_classes=num_classes,
        conv_filters=list(model_cfg.conv_filters),
        kernel_size=model_cfg.kernel_size,
        dropout=model_cfg.dropout,
    )
