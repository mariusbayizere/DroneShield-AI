"""Swarm scenarios as packed spatio-temporal graphs.

# SIMULATION DATA -- not field validated

Frames are subsampled to `frame_rate_hz` (1 Hz by default): a 120 s scenario at
10 Hz is 1,200 frames, and coordination geometry does not change meaningfully
between consecutive 0.1 s samples. 120 frames keeps the LSTM's sequence length
comparable to Phase 6's while cutting graph construction 10x.

Node features reuse Phase 6's 10-dimensional **scale-invariant** representation
(`src/bice/features.py`) -- radial lengths divided by the protected radius,
altitude and speeds deliberately not. Phase 5 measured why: absolute distances
encode one site's geometry and collapse under a geometry shift.

Scenarios are split by SCENARIO, which here is also the natural unit: unlike
Phase 6 there are no overlapping windows, so there is no near-duplicate leakage
path. The split is still stratified and reproducible.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.bice.features import sequence_features
from src.gnnsim.swarm import SWARM_CLASSES


def build_frame_edges(positions: np.ndarray, edge_radius_m: float
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Edges within `edge_radius_m` for one frame's drone positions.

    Returns `(2, E)` indices and `(E, 1)` normalized separations. Self-loops are
    excluded -- GATConv adds them itself, and a drone is not its own neighbour
    in the modelling sense.
    """
    n = len(positions)
    delta = positions[:, None, :2] - positions[None, :, :2]
    distance = np.linalg.norm(delta, axis=-1)
    mask = (distance < edge_radius_m) & ~np.eye(n, dtype=bool)
    source, target = np.nonzero(mask)
    weight = (distance[source, target] / edge_radius_m).reshape(-1, 1)
    return np.stack([source, target]), weight


class SwarmGraphDataset(Dataset):
    """One item = one scenario, packed as a single disconnected graph."""

    def __init__(self, root: str | Path, frame_rate_hz: float = 1.0,
                 edge_radius_m: float | None = None,
                 scenario_ids: np.ndarray | None = None):
        root = Path(root)
        self.manifest = json.loads((root / "manifest.json").read_text())
        self.dt = 1.0 / self.manifest["scenario"]["sample_rate_hz"]
        self.protected_radius_m = self.manifest["scenario"]["protected_radius_m"]
        self.edge_radius_m = float(
            edge_radius_m if edge_radius_m is not None
            else self.manifest["edge_radius_m"])
        self.n_drones = int(self.manifest["n_drones"])

        with np.load(root / "swarms.npz") as data:
            self.observed = data["observed"]
            self.valid = data["valid"]
            self.labels = data["labels"]

        self.stride = max(1, int(round(
            self.manifest["scenario"]["sample_rate_hz"] / frame_rate_hz)))
        self.n_frames = self.observed.shape[2] // self.stride
        self.ids = (np.arange(len(self.labels)) if scenario_ids is None
                    else np.asarray(scenario_ids))

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def classes(self) -> list[str]:
        return list(SWARM_CLASSES)

    def __getitem__(self, i: int):
        scenario = int(self.ids[i])
        observed = self.observed[scenario]
        valid = self.valid[scenario]

        # Per-drone scale-invariant features, then subsample to frames.
        per_drone = np.stack([
            sequence_features(observed[d], valid[d], self.dt,
                              self.protected_radius_m)
            for d in range(self.n_drones)
        ])                                          # (D, T, 10)
        frames = per_drone[:, ::self.stride][:, :self.n_frames]   # (D, F, 10)
        node_features = np.transpose(frames, (1, 0, 2)).reshape(-1, frames.shape[2])

        # Positions used for the geometry, forward-filled the same way.
        positions = np.transpose(observed[:, ::self.stride][:, :self.n_frames],
                                 (1, 0, 2))          # (F, D, 3)
        positions = np.nan_to_num(positions, nan=0.0)

        edges, weights = [], []
        for frame in range(self.n_frames):
            edge_index, weight = build_frame_edges(positions[frame],
                                                   self.edge_radius_m)
            if edge_index.size:
                edges.append(edge_index + frame * self.n_drones)
                weights.append(weight)
        if edges:
            edge_index = np.concatenate(edges, axis=1)
            edge_attr = np.concatenate(weights, axis=0)
        else:
            edge_index = np.zeros((2, 0), dtype=np.int64)
            edge_attr = np.zeros((0, 1))

        return (
            torch.tensor(node_features, dtype=torch.float32),
            torch.tensor(edge_index, dtype=torch.long),
            torch.tensor(edge_attr, dtype=torch.float32),
            torch.tensor(int(self.labels[scenario]), dtype=torch.long),
        )


def collate_graphs(items):
    """Offset each scenario's node indices so a batch is one packed graph."""
    features, edges, attrs, labels = [], [], [], []
    offset = 0
    for node_features, edge_index, edge_attr, label in items:
        features.append(node_features)
        edges.append(edge_index + offset)
        attrs.append(edge_attr)
        labels.append(label)
        offset += node_features.shape[0]
    return (torch.cat(features), torch.cat(edges, dim=1), torch.cat(attrs),
            torch.stack(labels))
