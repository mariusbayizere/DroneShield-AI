"""Drone motion model with enforced physical limits.

# SIMULATION DATA -- not field validated

Everything this package produces is synthetic. See `docs/phase5_sim.md`.

The one property here that is *not* invented is physical realizability: a
trajectory that a real small quadcopter could not fly is useless as training
data for Phase 6, however plausible its shape looks on a plot. So integration
clamps acceleration, speed, climb/descent rate and altitude on every step, and
the limits are test-enforced.

Default limits are DJI Phantom 4 class -- the same family of aircraft as the
DroneRF corpus used in Phase 1, so the kinematics and the RF layer at least
describe the same kind of vehicle.

Frame: local ENU metres, origin at the protected asset, `z` = altitude AGL.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class KinematicLimits:
    """Physical envelope of a small multirotor.

    Defaults are Phantom-4 class: 20 m/s horizontal (sport mode), 6 m/s climb,
    3 m/s descent (descent is slower than climb on real multirotors -- they
    fall into their own downwash). 120 m is the altitude ceiling most
    jurisdictions impose on uncrewed flight.
    """

    max_speed_mps: float = 20.0
    max_accel_mps2: float = 8.0
    max_climb_mps: float = 6.0
    max_descent_mps: float = 3.0
    min_altitude_m: float = 2.0
    max_altitude_m: float = 120.0

    def __post_init__(self) -> None:
        if self.max_speed_mps <= 0 or self.max_accel_mps2 <= 0:
            raise ValueError("speed and acceleration limits must be positive")
        if self.min_altitude_m >= self.max_altitude_m:
            raise ValueError(
                f"min_altitude_m ({self.min_altitude_m}) must be below "
                f"max_altitude_m ({self.max_altitude_m})"
            )


def clamp_norm(vector: np.ndarray, limit: float) -> np.ndarray:
    """Scale `vector` down to `limit` if it is longer, preserving direction."""
    norm = float(np.linalg.norm(vector))
    if norm <= limit or norm == 0.0:
        return vector
    return vector * (limit / norm)


def step(
    position: np.ndarray,
    velocity: np.ndarray,
    acceleration: np.ndarray,
    dt: float,
    limits: KinematicLimits,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance one step under semi-implicit Euler, clamping to the envelope.

    Order matters and is deliberate:

    1. clamp the commanded acceleration (a controller cannot ask for more
       thrust than the airframe has),
    2. integrate velocity, then clamp horizontal speed and vertical rate
       separately -- a multirotor's climb limit is not its cruise limit,
    3. integrate position, then clamp altitude, zeroing vertical velocity at a
       bound so the aircraft does not accumulate momentum into the ceiling.
    """
    acceleration = clamp_norm(np.asarray(acceleration, dtype=np.float64),
                              limits.max_accel_mps2)
    velocity = np.asarray(velocity, dtype=np.float64) + acceleration * dt

    horizontal = clamp_norm(velocity[:2], limits.max_speed_mps)
    vertical = float(np.clip(velocity[2], -limits.max_descent_mps, limits.max_climb_mps))
    velocity = np.array([horizontal[0], horizontal[1], vertical])

    position = np.asarray(position, dtype=np.float64) + velocity * dt
    if position[2] < limits.min_altitude_m:
        position[2] = limits.min_altitude_m
        velocity[2] = max(velocity[2], 0.0)
    elif position[2] > limits.max_altitude_m:
        position[2] = limits.max_altitude_m
        velocity[2] = min(velocity[2], 0.0)
    return position, velocity


def altitude_barrier(position: np.ndarray, velocity: np.ndarray,
                     limits: KinematicLimits, margin_m: float = 20.0,
                     gain: float = 1.5) -> np.ndarray:
    """Acceleration that keeps a flight inside its altitude envelope.

    Without this, a controller that wanders into the floor or ceiling gets its
    vertical velocity zeroed by the hard clamp in `step` -- an instantaneous
    velocity change, which is a physically impossible acceleration and which
    the generator's own `violations` check (correctly) rejects.

    A real aircraft avoids its limits by decelerating in advance, so that is
    what this models: inside `margin_m` of a bound, push back proportionally to
    how far in it is and how fast it is still heading that way. The hard clamp
    stays as a last-resort safety net that should now essentially never fire.
    """
    push = 0.0
    altitude = float(position[2])
    low, high = limits.min_altitude_m + margin_m, limits.max_altitude_m - margin_m
    if altitude < low:
        push = (low - altitude) / margin_m
    elif altitude > high:
        push = -(altitude - high) / margin_m
    if push == 0.0:
        return np.zeros(3)
    # Damp the vertical rate too, so the flight arrives at the bound slowly
    # instead of bouncing off it.
    return np.array([0.0, 0.0, push * limits.max_accel_mps2 * gain
                     - float(velocity[2]) * 0.8])


def flight_drift(t: float, phases: np.ndarray, heading: np.ndarray,
                 lateral_amplitude: float, vertical_amplitude: float,
                 periods: np.ndarray) -> np.ndarray:
    """Small, smooth course and altitude wander.

    Grounded in real data. Comparing the simulated benign class against real
    civilian ADS-B tracks (`scripts/validate_benign_class.py`) found the
    simulator flew *perfectly*: mean heading-change rate 0.000 deg/s against
    0.697 measured on 600 real flights, and mean climb angle 0.000 deg against
    1.395. Real aircraft are never that clean -- they drift and correct.

    Two out-of-phase sinusoids per axis give smooth wander rather than white
    noise (which would integrate away to a straight line). Phases and periods
    are drawn per flight, so no two flights share a signature.

    Applied to EVERY archetype, not just the benign one: drift is a property of
    flying, and adding it to one class only would hand a classifier a spurious
    cue that has nothing to do with intent.
    """
    lateral = np.array([-heading[1], heading[0], 0.0])
    swing = float(np.sin(2 * np.pi * t / periods[0] + phases[0]))
    climb = float(np.sin(2 * np.pi * t / periods[1] + phases[1]))
    return lateral * lateral_amplitude * swing + np.array(
        [0.0, 0.0, vertical_amplitude * climb])


def violations(positions: np.ndarray, dt: float, limits: KinematicLimits,
               tolerance: float = 1e-6) -> dict[str, int]:
    """Count physical-limit violations in a finished trajectory.

    Used by the generator to assert its own output is flyable rather than
    trusting that the integrator was called correctly everywhere.
    """
    positions = np.asarray(positions, dtype=np.float64)
    velocities = np.diff(positions, axis=0) / dt
    speeds = np.linalg.norm(velocities[:, :2], axis=1)
    accelerations = np.linalg.norm(np.diff(velocities, axis=0) / dt, axis=1)
    return {
        "speed": int(np.sum(speeds > limits.max_speed_mps + tolerance)),
        "climb": int(np.sum(velocities[:, 2] > limits.max_climb_mps + tolerance)),
        "descent": int(np.sum(velocities[:, 2] < -limits.max_descent_mps - tolerance)),
        "accel": int(np.sum(accelerations > limits.max_accel_mps2 + tolerance)),
        "altitude_low": int(np.sum(positions[:, 2] < limits.min_altitude_m - tolerance)),
        "altitude_high": int(np.sum(positions[:, 2] > limits.max_altitude_m + tolerance)),
    }
