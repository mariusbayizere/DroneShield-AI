"""CNN classifier over log-mel spectrograms (Layer 2).

Input is the `(1, n_mels, T)` normalized log-mel spectrogram from
`src/acoustic/preprocess.py`. One channel, because DADS is mono; the channel
axis is kept so a multi-channel array dataset drops in without a reshape.

Deliberately near-identical to `src/rf/model.RFSpectrogramCNN` rather than
imported from it. Two reasons: importing an `rf` symbol into `acoustic`
couples the modalities for no benefit, and Phase 1's checkpoints pin
`RFSpectrogramCNN` by name in their stored hyperparameters -- refactoring it
into a shared base would break `scripts/eval_rf.py` against every existing
checkpoint. The duplication is the cheaper of the two costs, and it is
recorded here so it is a decision rather than an oversight.

Sizing note: Phase 1 found 93.7k parameters *underfit* DroneRF (train
accuracy plateaued at 0.61). The acoustic task here is binary rather than
4-class, so the same budget starts as a reasonable default -- but if train
accuracy plateaus again, capacity is the first thing to raise.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class AcousticCNN(nn.Module):
    """Small 2-D CNN over `(C, n_mels, T)` log-mel spectrograms."""

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 1,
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
        # Global pooling keeps the model agnostic to frame count, so changing
        # the window length does not become a shape mismatch.
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(channels, num_classes)

        self.num_classes = num_classes
        self.in_channels = in_channels
        self.conv_filters = list(conv_filters)
        self.kernel_size = kernel_size
        self.dropout_p = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
            "conv_filters": list(self.conv_filters),
            "kernel_size": self.kernel_size,
            "dropout": self.dropout_p,
        }

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
