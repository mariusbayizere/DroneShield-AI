"""GNN-SIM: graph attention over drones, LSTM over time.

# ⚠️ SIMULATION DATA -- not field validated (project rule 2)

Architecture per the design document's `gnnsim` config: 3 GAT layers, 8
attention heads, LSTM with 256 hidden units, 500 m edge radius, 120 s temporal
window.

Uses PyTorch Geometric's `GATConv` rather than a hand-rolled attention layer
(project rule 5: prefer maintained libraries over reimplementation).

## How a swarm becomes a graph

At each sampled frame the drones are nodes and an edge joins any pair within
`edge_radius_m` -- drones too far apart to be coordinating are simply not
connected, which is the modelling assumption the radius encodes. Edge weight is
the pair's separation divided by that radius.

All frames of one scenario are packed into a **single disconnected graph**:
frame *k*'s nodes are offset by `k * n_drones` and no edge ever crosses frames.
That is mathematically identical to running the GAT on each frame separately
and far faster than building hundreds of small graph objects per batch. The
node embeddings are then reshaped back to `(T, n_drones, d)`, pooled across
drones, and the resulting per-frame vectors go to the LSTM.

Pooling concatenates mean and max across drones: mean captures what the swarm
is doing collectively, max captures whether *any single* drone is doing
something extreme -- which is exactly the signature of the `sequential`
archetype, where one drone closes while the rest hold off.
"""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import GATConv


class SwarmGraphEncoder(nn.Module):
    """Stacked GAT layers over one frame's drone graph."""

    def __init__(self, input_dim: int = 10, hidden_dim: int = 64,
                 layers: int = 3, heads: int = 8, dropout: float = 0.1):
        super().__init__()
        if layers < 1:
            raise ValueError("need at least one GAT layer")
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        in_dim = input_dim
        for _ in range(layers):
            self.layers.append(GATConv(in_dim, hidden_dim, heads=heads,
                                       concat=True, dropout=dropout, edge_dim=1))
            self.norms.append(nn.LayerNorm(hidden_dim * heads))
            in_dim = hidden_dim * heads
        self.output_dim = in_dim

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: torch.Tensor) -> torch.Tensor:
        for layer, norm in zip(self.layers, self.norms):
            x = norm(torch.nn.functional.elu(layer(x, edge_index, edge_attr)))
        return x


class GNNSIMModel(nn.Module):
    """Graph attention per frame, LSTM across frames, swarm-level class."""

    def __init__(self, input_dim: int = 10, gat_hidden: int = 64,
                 gat_layers: int = 3, gat_heads: int = 8,
                 lstm_hidden: int = 256, num_classes: int = 4,
                 n_drones: int = 5, dropout: float = 0.2):
        super().__init__()
        self.n_drones = n_drones
        self.encoder = SwarmGraphEncoder(input_dim, gat_hidden, gat_layers,
                                         gat_heads, dropout)
        pooled_dim = self.encoder.output_dim * 2  # mean ++ max across drones
        self.lstm = nn.LSTM(pooled_dim, lstm_hidden, num_layers=1,
                            batch_first=True, bidirectional=True)
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: torch.Tensor, batch_size: int,
                n_frames: int) -> torch.Tensor:
        """`x` is `(batch*frames*drones, features)` in a packed graph."""
        nodes = self.encoder(x, edge_index, edge_attr)
        nodes = nodes.view(batch_size, n_frames, self.n_drones, -1)
        pooled = torch.cat([nodes.mean(dim=2), nodes.max(dim=2).values], dim=-1)
        sequence, _ = self.lstm(pooled)
        # Last step of both directions, which is what a bidirectional LSTM's
        # final state means for a whole-sequence label.
        return self.classifier(sequence.mean(dim=1))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
