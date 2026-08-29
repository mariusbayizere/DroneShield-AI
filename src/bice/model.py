"""BICE: BiLSTM + temporal self-attention, per the paper's architecture.

# SIMULATION DATA -- not field validated

Two heads on a shared encoder:

* **classification** -- intent over the four archetypes (Phase 5's classes).
* **trajectory prediction** -- future displacement at +30/+60/+120 s
  (the paper's Eq. 7-8). This is a genuinely different task from
  classification and is **not** subject to Phase 5's zero-headroom finding,
  so its RMSE is a real number rather than a re-derivation of a trivial
  baseline.

## Why the architecture matters here more than the accuracy

Phase 5 established that a trivial 8-feature *summary* baseline already scores
1.0000 on this data, so BICE cannot beat it in-distribution. The question this
model exists to answer is different: those 8 features are per-flight summary
statistics that **discard temporal order entirely**. A sequence model sees the
order. If temporal structure carries robustness that summary statistics do not,
it should show up as BICE degrading *less* under the distribution shifts Phase
5 tested. That comparison is what `scripts/eval_bice.py` runs, and it may come
out either way.
"""

from __future__ import annotations

import torch
from torch import nn


class TemporalSelfAttention(nn.Module):
    """Multi-head self-attention over the BiLSTM's output sequence.

    Followed by attention pooling: a learned query scores each timestep and the
    sequence is collapsed by that score. Mean pooling would weight a hovering
    frame the same as the moment an aircraft turns toward the asset; this lets
    the model decide which instants mattered, and the weights are returned so a
    decision can be inspected rather than just trusted.
    """

    def __init__(self, dim: int, heads: int = 8, dropout: float = 0.1):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim {dim} not divisible by heads {heads}")
        self.attention = nn.MultiheadAttention(dim, heads, dropout=dropout,
                                               batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.pool_query = nn.Linear(dim, 1)

    def forward(self, sequence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        attended, _ = self.attention(sequence, sequence, sequence)
        attended = self.norm(sequence + attended)      # residual, then norm
        scores = self.pool_query(attended).squeeze(-1)  # (B, T)
        weights = torch.softmax(scores, dim=1)
        pooled = torch.einsum("bt,btd->bd", weights, attended)
        return pooled, weights


class BICEModel(nn.Module):
    """Bidirectional LSTM encoder with attention, classification and prediction."""

    def __init__(self, input_size: int = 10, hidden_size: int = 128,
                 num_layers: int = 2, num_classes: int = 4,
                 attention_heads: int = 8, n_horizons: int = 3,
                 dropout: float = 0.2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.n_horizons = n_horizons

        self.lstm = nn.LSTM(
            input_size=input_size, hidden_size=hidden_size, num_layers=num_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        encoded = hidden_size * 2  # bidirectional
        self.attention = TemporalSelfAttention(encoded, attention_heads, dropout)
        self.classifier = nn.Sequential(
            nn.Linear(encoded, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )
        # Predicts (dx, dy, dz) per horizon, in METRES, from the window's last
        # observed position.
        self.predictor = nn.Sequential(
            nn.Linear(encoded, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, n_horizons * 3),
        )

    def forward(self, sequence: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        encoded, _ = self.lstm(sequence)
        pooled, weights = self.attention(encoded)
        logits = self.classifier(pooled)
        displacement = self.predictor(pooled).view(-1, self.n_horizons, 3)
        return logits, displacement, weights

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def joint_loss(logits: torch.Tensor, displacement: torch.Tensor,
               labels: torch.Tensor, targets: torch.Tensor,
               lambda_traj: float = 0.4,
               position_scale_m: float = 100.0) -> tuple[torch.Tensor, dict]:
    """Cross-entropy plus scaled trajectory regression (the paper's joint loss).

    The regression term is computed on displacements divided by
    `position_scale_m`. Without that, a 300 m error contributes a squared term
    of 90,000 against a cross-entropy of order 1, and the classification head
    would never train. The scale is a constant, so the reported RMSE is still
    in real metres.
    """
    classification = nn.functional.cross_entropy(logits, labels)
    regression = nn.functional.mse_loss(displacement / position_scale_m,
                                        targets / position_scale_m)
    total = classification + lambda_traj * regression
    return total, {
        "loss": float(total.detach()),
        "classification_loss": float(classification.detach()),
        "trajectory_loss": float(regression.detach()),
    }
