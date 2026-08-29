"""Per-timestep sequence features for BICE.

# SIMULATION DATA -- not field validated

## Deviation from the paper's feature set, and why

The paper specifies an 18-dimensional per-timestep vector. This uses a
**10-dimensional scale-invariant** one instead. The deviation is deliberate
and evidence-driven, not a simplification.

Phase 5 measured what happens when the simulator's site geometry changes
(protected radius 200 -> 320 m, approach radius 800 -> 1200 m): a classifier
built on **absolute** distance features fell from 1.000 to **0.689**, while the
same classifier on **scale-invariant** features held at **0.899**
(`docs/ood_robustness.json`). Absolute distances encode the site the model was
trained at, so a model that uses them is partly memorizing one deployment's
geometry.

So every radial length here is divided by the site's protected radius, making
"half a protected radius out" mean the same thing at a 200 m site and a 320 m
one.

**What is NOT divided by the radius, and why that matters:**

* **Altitude** is normalized by a fixed 100 m, not by the radius. Altitude is
  set by the airframe and the regulations (2-120 m here), and does not change
  when a site's radius does -- dividing it by the radius would have *created* a
  spurious dependence on the very parameter we are trying to be invariant to.
* **Speeds** stay in absolute m/s, normalized by the airframe's own limits.
  20 m/s is a property of the aircraft, not of the site.

Getting those two wrong would have made the representation *less* robust while
looking more principled, so they are called out here rather than left implicit.
"""

from __future__ import annotations

import numpy as np

#: Per-timestep channels, in order.
FEATURE_NAMES = [
    "distance_over_radius",     # radial range, scale-invariant
    "bearing_sin",              # bearing to the asset, as a continuous pair so
    "bearing_cos",              #   the wrap at +-pi is not a discontinuity
    "altitude_over_100m",       # FIXED scale -- see module docstring
    "vx_over_vmax",
    "vy_over_vmax",
    "vz_over_climbmax",
    "speed_over_vmax",
    "closing_speed_over_vmax",  # positive = approaching the asset
    "valid",                    # 0 where the tracker dropped the sample
]

MAX_SPEED_MPS = 20.0
MAX_CLIMB_MPS = 6.0
ALTITUDE_SCALE_M = 100.0

#: Velocity is estimated over ~1 s, not one 0.1 s step. Phase 5 measured that
#: single-step differencing amplifies position noise by 1/dt = 10x, reporting a
#: mean drone speed of 36.3 m/s against an airframe limit of 20 -- the feature
#: was measuring noise. See docs/phase5_sim.md section 9.3.
VELOCITY_WINDOW_S = 1.0


def sequence_features(observed: np.ndarray, valid: np.ndarray, dt: float,
                      protected_radius_m: float) -> np.ndarray:
    """One track -> `(T, 10)` per-timestep features.

    Dropped samples are carried forward from the last valid observation and
    flagged in the `valid` channel. Forward-fill rather than interpolation:
    interpolating would use *future* information the tracker did not have at
    that instant, which a sequence model would happily exploit.
    """
    observed = np.asarray(observed, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    n_steps = len(observed)
    if protected_radius_m <= 0:
        raise ValueError("protected_radius_m must be positive")

    track = observed.copy()
    last = None
    for i in range(n_steps):
        if valid[i] and np.isfinite(track[i]).all():
            last = track[i].copy()
        elif last is not None:
            track[i] = last
        else:
            track[i] = 0.0  # leading gap before any observation

    distance = np.linalg.norm(track[:, :2], axis=1)
    bearing = np.arctan2(track[:, 1], track[:, 0])

    stride = max(1, min(int(round(VELOCITY_WINDOW_S / dt)), n_steps - 1))
    velocity = np.zeros_like(track)
    velocity[stride:] = (track[stride:] - track[:-stride]) / (stride * dt)
    velocity[:stride] = velocity[stride] if n_steps > stride else 0.0
    speed = np.linalg.norm(velocity[:, :2], axis=1)

    closing = np.zeros(n_steps)
    closing[stride:] = -(distance[stride:] - distance[:-stride]) / (stride * dt)
    closing[:stride] = closing[stride] if n_steps > stride else 0.0

    return np.stack([
        distance / protected_radius_m,
        np.sin(bearing),
        np.cos(bearing),
        track[:, 2] / ALTITUDE_SCALE_M,
        velocity[:, 0] / MAX_SPEED_MPS,
        velocity[:, 1] / MAX_SPEED_MPS,
        velocity[:, 2] / MAX_CLIMB_MPS,
        speed / MAX_SPEED_MPS,
        closing / MAX_SPEED_MPS,
        valid.astype(np.float64),
    ], axis=1)
