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


def trajectory_features(observed: np.ndarray, valid: np.ndarray, dt: float,
                        length_scale: float = 1.0,
                        velocity_window_s: float = 1.0) -> np.ndarray:
    """Eight geometric features from one observed track.

    Dropped samples (NaN) are excluded rather than interpolated -- inventing
    points would smuggle information the tracker never had into the features.

    Args:
        length_scale: divide every distance-like feature by this. Passing the
            site's protected radius makes the features **scale-invariant**, so
            "half a protected radius away" means the same thing at a 200 m site
            and a 320 m one.

            This matters: with `length_scale=1.0` the absolute-distance
            features are tied to one site geometry, and a baseline trained at
            one radius collapses to chance when tested at another (measured:
            0.9867 -> 0.2500, predicting a single class for everything). See
            docs/phase5_sim.md.
    """
    if length_scale <= 0:
        raise ValueError(f"length_scale must be positive, got {length_scale}")
    track = np.asarray(observed, dtype=np.float64)[np.asarray(valid, dtype=bool)]
    if len(track) < 3:
        return np.zeros(len(FEATURE_NAMES))

    distance = np.linalg.norm(track[:, :2], axis=1)

    # Velocity over a ~1 s baseline, NOT a single 0.1 s step.
    #
    # Differencing consecutive samples amplifies position noise by 1/dt = 10x
    # at 10 Hz: 2 m of noise becomes ~28 m/s of spurious speed, against a true
    # drone speed of 7-19 m/s. Measured on the actual dataset, single-step
    # differencing reported a mean speed of 36.3 m/s -- above the airframe's
    # 20 m/s limit, i.e. the feature was mostly noise -- and a mean heading
    # change of 2.018 rad/step (~116 degrees), i.e. random. Both were noise,
    # not signal, and both collapsed entirely under a higher-noise shift.
    #
    # A longer baseline divides the noise by the number of steps spanned while
    # leaving the real motion intact.
    stride = max(1, int(round(velocity_window_s / dt)))
    stride = min(stride, max(1, len(track) - 1))
    velocity = (track[stride:] - track[:-stride]) / (stride * dt)
    speed = np.linalg.norm(velocity[:, :2], axis=1)

    heading = np.arctan2(velocity[:, 1], velocity[:, 0])
    # Wrap to (-pi, pi] so a course reversal is not counted as a huge turn.
    heading_change = np.abs((np.diff(heading) + np.pi) % (2 * np.pi) - np.pi)

    time = np.arange(len(distance), dtype=np.float64) * dt
    trend = float(np.polyfit(time, distance, 1)[0]) if len(distance) > 1 else 0.0
    closing = -(distance[stride:] - distance[:-stride]) / (stride * dt)

    return np.array([
        float(distance.mean()) / length_scale,
        float(distance.min()) / length_scale,
        trend / length_scale,
        float(speed.mean()),
        float(speed.std()),
        float(heading_change.mean()) if len(heading_change) else 0.0,
        float(track[:, 2].std()),
        float(closing.mean()),
    ])


def feature_matrix(observed: np.ndarray, valid: np.ndarray, dt: float,
                   length_scale: float = 1.0,
                   velocity_window_s: float = 1.0) -> np.ndarray:
    """Features for a stack of tracks -> (N, 8)."""
    return np.stack([trajectory_features(observed[i], valid[i], dt, length_scale,
                                         velocity_window_s)
                     for i in range(len(observed))])
