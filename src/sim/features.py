"""Cheap geometric features of a trajectory, for the separability probe.

# SIMULATION DATA -- not field validated

These are deliberately *trivial*: eight numbers any engineer would think of in
five minutes. If they separate the intent archetypes almost perfectly, then a
learned model on the same data is mostly re-deriving them, and Phase 6's
accuracy says far more about this generator than about intent recognition.

Computed from the **observed** track (with noise and gaps), not ground truth,
because that is what a deployed classifier would see.
"""

from __future__ import annotations

import numpy as np

FEATURE_NAMES = [
    "mean_distance_m",
    "min_distance_m",
    "distance_trend",
    "mean_speed_mps",
    "std_speed_mps",
    "mean_abs_heading_change_rad",
    "std_altitude_m",
    "mean_closing_speed_mps",
]


def trajectory_features(observed: np.ndarray, valid: np.ndarray,
                        dt: float) -> np.ndarray:
    """Eight geometric features from one observed track.

    Dropped samples (NaN) are excluded rather than interpolated -- inventing
    points would smuggle information the tracker never had into the features.
    """
    track = np.asarray(observed, dtype=np.float64)[np.asarray(valid, dtype=bool)]
    if len(track) < 3:
        return np.zeros(len(FEATURE_NAMES))

    distance = np.linalg.norm(track[:, :2], axis=1)
    velocity = np.diff(track, axis=0) / dt
    speed = np.linalg.norm(velocity[:, :2], axis=1)

    heading = np.arctan2(velocity[:, 1], velocity[:, 0])
    # Wrap to (-pi, pi] so a course reversal is not counted as a huge turn.
    heading_change = np.abs((np.diff(heading) + np.pi) % (2 * np.pi) - np.pi)

    time = np.arange(len(distance), dtype=np.float64) * dt
    trend = float(np.polyfit(time, distance, 1)[0]) if len(distance) > 1 else 0.0
    closing = -np.diff(distance) / dt

    return np.array([
        float(distance.mean()),
        float(distance.min()),
        trend,
        float(speed.mean()),
        float(speed.std()),
        float(heading_change.mean()) if len(heading_change) else 0.0,
        float(track[:, 2].std()),
        float(closing.mean()),
    ])


def feature_matrix(observed: np.ndarray, valid: np.ndarray, dt: float) -> np.ndarray:
    """Features for a stack of tracks -> (N, 8)."""
    return np.stack([trajectory_features(observed[i], valid[i], dt)
                     for i in range(len(observed))])
