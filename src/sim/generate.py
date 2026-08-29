"""Generate labelled trajectory datasets.

# SIMULATION DATA -- not field validated

Produces flights by running an intent archetype's controller through the
clamped integrator, then applying the observation model. Every dataset it
writes carries the simulation notice, the archetype caveat, and the exact
parameters and seed needed to reproduce it.

The generator **verifies its own output is flyable** rather than assuming the
integrator was driven correctly: `kinematics.violations` is run on every
trajectory and a violation raises. A physically impossible track is not
training data, it is a bug.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.sim.kinematics import (
    KinematicLimits,
    altitude_barrier,
    flight_drift,
    step,
    violations,
)
from src.sim.observation import ObservationModel
from src.sim.patterns import (
    CONTROLLERS,
    INTENT_CLASSES,
    SIMULATION_NOTICE,
    initial_state,
    sample_params,
)
from src.sim.scenario import Scenario

ARCHETYPE_CAVEAT = (
    "Intent classes are AUTHORED ARCHETYPES, not observed behaviour. No corpus "
    "of real drone incursions with adjudicated intent exists for this project. "
    "A classifier trained on this data learns to invert this generator; its "
    "accuracy measures archetype separability, NOT intent recognition. See "
    "scripts/trajectory_separability.py and docs/phase5_sim.md."
)


@dataclass
class Trajectory:
    """One simulated flight."""

    intent: str
    intent_index: int
    positions: np.ndarray          # (T, 3) true path, ENU metres
    velocities: np.ndarray         # (T, 3) true velocity
    observed: np.ndarray           # (T, 3) tracked path, NaN where dropped
    valid: np.ndarray              # (T,) bool
    seed: int

    def to_metadata(self) -> dict[str, Any]:
        distance = np.linalg.norm(self.positions[:, :2], axis=1)
        return {
            "intent": self.intent,
            "intent_index": self.intent_index,
            "n_steps": int(len(self.positions)),
            "seed": self.seed,
            "min_distance_m": float(distance.min()),
            "max_distance_m": float(distance.max()),
            "dropped_samples": int((~self.valid).sum()),
        }


def simulate_one(intent: str, scenario: Scenario, limits: KinematicLimits,
                 observation: ObservationModel, seed: int,
                 variability: float = 1.0, drift_lateral: float = 0.088,
                 drift_vertical: float = 0.20) -> Trajectory:
    """Run one flight of a given intent archetype.

    `variability` scales the per-flight behavioural spread. 0.0 reproduces the
    degenerate fixed-parameter generator, whose classes a trivial baseline
    separates perfectly (1.0000); it is kept so that contrast is measurable.
    """
    if intent not in CONTROLLERS:
        raise ValueError(f"unknown intent {intent!r}, expected one of {INTENT_CLASSES}")
    rng = np.random.default_rng(seed)
    params = sample_params(intent, rng, variability)
    position, velocity = initial_state(intent, scenario, rng)
    controller = CONTROLLERS[intent]
    wind = np.asarray(scenario.wind_mps, dtype=np.float64)

    # Per-flight drift signature -- see kinematics.flight_drift. Amplitudes are
    # calibrated so mean heading-change rate and climb angle land in the same
    # range as real civilian ADS-B tracks.
    drift_phases = rng.uniform(0.0, 2 * np.pi, size=2)
    drift_periods = rng.uniform(25.0, 70.0, size=2)
    # Per-flight amplitude multipliers, lognormal so the spread ACROSS flights
    # is heavy-tailed: most flights hold course, a few manoeuvre a lot. A fixed
    # amplitude matched the real MEAN heading-change rate but not its spread
    # (real std 1.053 vs 0.453 simulated), and KL is a distribution comparison,
    # not a mean comparison. Normalized to unit mean so the calibrated
    # amplitudes above stay the average, not the floor.
    sigma_lateral, sigma_vertical = 0.95, 1.15
    drift_scale = np.array([
        float(rng.lognormal(-sigma_lateral ** 2 / 2, sigma_lateral)),
        float(rng.lognormal(-sigma_vertical ** 2 / 2, sigma_vertical)),
    ])

    n = scenario.n_steps
    positions = np.empty((n, 3))
    velocities = np.empty((n, 3))
    for i in range(n):
        positions[i] = position
        velocities[i] = velocity
        t = i * scenario.dt
        acceleration = np.asarray(
            controller(position, velocity, t, scenario, params, rng),
            dtype=np.float64)
        # Envelope keeping: decelerate before the altitude bounds rather than
        # letting the hard clamp zero the vertical rate instantaneously, which
        # would be an impossible acceleration.
        acceleration = acceleration + altitude_barrier(position, velocity, limits)
        speed = float(np.linalg.norm(velocity[:2]))
        if speed > 1e-6:
            heading = np.array([velocity[0] / speed, velocity[1] / speed, 0.0])
            acceleration = acceleration + flight_drift(
                t, drift_phases, heading, drift_lateral * drift_scale[0],
                drift_vertical * drift_scale[1], drift_periods)
        # Wind is a disturbance on the airframe, applied after the controller
        # commands -- the controller does not get to cancel it for free.
        acceleration = acceleration + wind * 0.1
        position, velocity = step(position, velocity, acceleration, scenario.dt, limits)

    breaches = violations(positions, scenario.dt, limits)
    if any(breaches.values()):
        raise RuntimeError(
            f"generated {intent!r} trajectory violates the kinematic envelope: "
            f"{breaches}. This is a generator bug -- a physically impossible "
            f"track must not become training data."
        )

    observed, valid = observation.apply(positions, rng)
    return Trajectory(
        intent=intent, intent_index=INTENT_CLASSES.index(intent),
        positions=positions, velocities=velocities,
        observed=observed, valid=valid, seed=seed,
    )


def generate_dataset(n_per_class: int, scenario: Scenario | None = None,
                     limits: KinematicLimits | None = None,
                     observation: ObservationModel | None = None,
                     seed: int = 0, variability: float = 1.0,
                     drift_lateral: float = 0.088,
                     drift_vertical: float = 0.20) -> list[Trajectory]:
    """Generate `n_per_class` flights for each intent archetype.

    Seeds are derived deterministically from the base seed, class index and
    flight index, so any single flight can be reproduced without regenerating
    the set.
    """
    scenario = scenario or Scenario()
    limits = limits or KinematicLimits()
    observation = observation or ObservationModel()
    trajectories: list[Trajectory] = []
    for class_index, intent in enumerate(INTENT_CLASSES):
        for flight in range(n_per_class):
            flight_seed = seed * 1_000_003 + class_index * 10_007 + flight
            trajectories.append(
                simulate_one(intent, scenario, limits, observation, flight_seed,
                             variability, drift_lateral, drift_vertical))
    return trajectories


def save_dataset(trajectories: list[Trajectory], out_dir: str | Path,
                 scenario: Scenario, limits: KinematicLimits,
                 observation: ObservationModel, seed: int,
                 variability: float = 1.0, drift_lateral: float = 0.088,
                 drift_vertical: float = 0.20) -> Path:
    """Write arrays plus a manifest carrying the provenance labels."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        out_dir / "trajectories.npz",
        positions=np.stack([t.positions for t in trajectories]),
        velocities=np.stack([t.velocities for t in trajectories]),
        observed=np.stack([t.observed for t in trajectories]),
        valid=np.stack([t.valid for t in trajectories]),
        labels=np.array([t.intent_index for t in trajectories], dtype=np.int64),
    )

    manifest = {
        "validation_status": SIMULATION_NOTICE,
        "archetype_caveat": ARCHETYPE_CAVEAT,
        "classes": INTENT_CLASSES,
        "n_trajectories": len(trajectories),
        "n_per_class": len(trajectories) // len(INTENT_CLASSES),
        "seed": seed,
        "behavioural_variability": variability,
        "drift": {
            "lateral_amplitude_mps2": drift_lateral,
            "vertical_amplitude_mps2": drift_vertical,
            "why": "calibrated against real civilian ADS-B: the uncalibrated simulator flew perfectly straight and level "
                   "(0.000 deg/s heading change, 0.000 deg climb angle) against 0.697 and 1.395 measured on 600 real flights",
        },
        "scenario": scenario.to_dict(),
        "kinematic_limits": {
            "max_speed_mps": limits.max_speed_mps,
            "max_accel_mps2": limits.max_accel_mps2,
            "max_climb_mps": limits.max_climb_mps,
            "max_descent_mps": limits.max_descent_mps,
            "min_altitude_m": limits.min_altitude_m,
            "max_altitude_m": limits.max_altitude_m,
            "source": "DJI Phantom 4 class -- same aircraft family as the "
                      "DroneRF corpus used in Phase 1",
        },
        "observation_model": observation.to_dict(),
        "trajectories": [t.to_metadata() for t in trajectories],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return out_dir
