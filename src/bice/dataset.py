"""Windowed trajectory dataset for BICE.

# SIMULATION DATA -- not field validated

## Windows are split BY FLIGHT, never by window

One 240 s flight yields several overlapping 30 s windows that share the same
aircraft, the same drift signature and the same sampled behaviour parameters.
Splitting by window would put near-duplicates on both sides of the split and
inflate every number -- the identical trap Phase 1 avoided by splitting DroneRF
by segment and Phase 2 by row group. `split_flights` is the only splitter
exposed here, and the tests assert no flight id appears in two splits.

## Prediction targets

Each window also carries the aircraft's **future displacement** at +30/+60/+120
s past the window's end, relative to the last observed position, in metres.
These come from the TRUE path, not the noisy track: the target is where the
drone actually went, while the input is only what the tracker saw.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from src.bice.features import sequence_features
from src.sim.patterns import INTENT_CLASSES


def split_flights(n_flights: int, labels: np.ndarray, val_fraction: float = 0.15,
                  test_fraction: float = 0.20,
                  seed: int = 0) -> dict[str, np.ndarray]:
    """Class-stratified split over FLIGHT indices, never window indices."""
    rng = np.random.default_rng(seed)
    splits: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for label in np.unique(labels):
        flights = np.flatnonzero(labels == label)
        rng.shuffle(flights)
        n_test = int(round(len(flights) * test_fraction))
        n_val = int(round(len(flights) * val_fraction))
        splits["test"].extend(flights[:n_test].tolist())
        splits["val"].extend(flights[n_test:n_test + n_val].tolist())
        splits["train"].extend(flights[n_test + n_val:].tolist())
    return {k: np.array(sorted(v)) for k, v in splits.items()}


class BICEWindowDataset(Dataset):
    """30 s windows of a flight, with an intent label and future displacements."""

    def __init__(self, root: str | Path, window_steps: int = 300,
                 stride_steps: int = 300, horizons_s: tuple[float, ...] = (30, 60, 120),
                 flight_ids: np.ndarray | None = None):
        root = Path(root)
        self.manifest = json.loads((root / "manifest.json").read_text())
        self.dt = 1.0 / self.manifest["scenario"]["sample_rate_hz"]
        self.protected_radius_m = self.manifest["scenario"]["protected_radius_m"]
        self.window_steps = window_steps
        self.horizons_s = tuple(horizons_s)

        with np.load(root / "trajectories.npz") as data:
            self.positions = data["positions"]        # TRUE path -> targets
            self.observed = data["observed"]          # tracked -> inputs
            self.valid = data["valid"]
            self.labels = data["labels"]

        if flight_ids is None:
            flight_ids = np.arange(len(self.labels))
        self.flight_ids = np.asarray(flight_ids)

        horizon_steps = [int(round(h / self.dt)) for h in self.horizons_s]
        self.max_horizon_steps = max(horizon_steps)
        self.horizon_steps = horizon_steps

        n_steps = self.positions.shape[1]
        latest_start = n_steps - window_steps - self.max_horizon_steps
        if latest_start < 0:
            raise ValueError(
                f"flights are {n_steps} steps ({n_steps * self.dt:.0f}s) but a "
                f"{window_steps}-step window plus a {self.max_horizon_steps}-step "
                f"horizon needs {window_steps + self.max_horizon_steps}. "
                f"Generate longer flights."
            )

        # (flight index, window start) pairs. Windows never cross flights.
        self.index: list[tuple[int, int]] = [
            (int(flight), int(start))
            for flight in self.flight_ids
            for start in range(0, latest_start + 1, stride_steps)
        ]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int):
        import torch

        flight, start = self.index[i]
        stop = start + self.window_steps
        features = sequence_features(
            self.observed[flight, start:stop], self.valid[flight, start:stop],
            self.dt, self.protected_radius_m)

        # Future displacement from the last TRUE position of the window.
        anchor = self.positions[flight, stop - 1]
        targets = np.stack([self.positions[flight, stop - 1 + h] - anchor
                            for h in self.horizon_steps])

        return (
            torch.tensor(features, dtype=torch.float32),
            torch.tensor(int(self.labels[flight]), dtype=torch.long),
            torch.tensor(targets, dtype=torch.float32),
        )

    def window_labels(self) -> np.ndarray:
        return np.array([int(self.labels[f]) for f, _ in self.index])

    def window_flights(self) -> np.ndarray:
        return np.array([f for f, _ in self.index])

    @property
    def classes(self) -> list[str]:
        return list(INTENT_CLASSES)
