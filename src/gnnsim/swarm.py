"""Multi-drone swarm scenario generator.

# ⚠️ SIMULATION DATA -- not field validated
# ⚠️ Coordination classes are AUTHORED ARCHETYPES, not observed behaviour

Project rule 2: GNN-SIM is simulation-only until the user says real field data
was used. There is no public corpus of real coordinated multi-drone incursions
with adjudicated coordination labels, so simulation is the only possible source
-- and the same warning Phase 5 earned applies with more force here, because a
*swarm* archetype is a second layer of invention on top of a per-drone one.

Each scenario is `n_drones` flights that share a clock and a site. What makes
them a swarm rather than a coincidence is the coupling between them, and that
coupling is what the classes below encode.

## The classes

* `independent`   -- N unrelated flights. The null hypothesis: no coordination
                     at all. A model that cannot separate this from real
                     coordination has learned nothing.
* `formation`     -- rigid geometry held while transiting; drones maintain
                     fixed offsets from a leader.
* `encirclement`  -- drones distribute around the asset at a common radius and
                     hold distinct bearings.
* `sequential`    -- drones take turns approaching; one closes while the others
                     stand off, then they swap.

`independent` exists specifically so the trivial-baseline check has something
meaningful to be wrong about. Phase 5 taught that a generator whose classes are
separable by construction produces a dataset nothing can fail at.

Per-drone motion reuses Phase 5's clamped integrator, so every drone in every
swarm is still physically flyable and is verified as such.
"""

from __future__ import annotations

from dataclasses import dataclass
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
from src.sim.scenario import Scenario

#: Fixed order; this is the label index order.
SWARM_CLASSES = ["independent", "formation", "encirclement", "sequential"]

SIMULATION_NOTICE = "SIMULATION DATA - not field validated"

ARCHETYPE_CAVEAT = (
    "Swarm coordination classes are AUTHORED ARCHETYPES, not observed "
    "behaviour. No public corpus of real coordinated drone incursions with "
    "adjudicated coordination labels exists. A classifier trained on this data "
    "learns to invert this generator; its accuracy measures archetype "
    "separability, NOT coordination recognition. This is a SECOND layer of "
    "invention on top of Phase 5's per-drone archetypes."
)


@dataclass(frozen=True)
class SwarmConfig:
    """Knobs that shape a swarm scenario.

    `jitter_m` is the important one for honesty: with zero jitter a formation is
    geometrically perfect and trivially detectable. Real coordination is sloppy,
    so the default is deliberately non-zero and it is swept in the OOD check.
    """

    n_drones: int = 5
    formation_spacing_m: float = 80.0
    encircle_radius_scale: float = 1.6
    jitter_m: float = 25.0
    leader_speed_mps: float = 12.0


def _seek(position, velocity, target, desired_speed, gain=1.0):
    offset = target - position
    distance = float(np.linalg.norm(offset))
    if distance < 1e-6:
        return -velocity * gain
    return ((offset / distance) * desired_speed - velocity) * gain


def _targets(coordination: str, t: float, scenario: Scenario, config: SwarmConfig,
             positions: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Where each drone is steering right now, given the coordination type."""
    n = len(positions)
    targets = np.zeros_like(positions)

    if coordination == "independent":
        # No coupling whatsoever -- each drone seeks its own fixed waypoint.
        return positions * 0.0 + _independent_waypoints(n, scenario, rng)

    if coordination == "formation":
        # Offsets from a moving leader, rigid in the leader's frame.
        leader = positions[0]
        heading = np.arctan2(-leader[1], -leader[0])
        forward = np.array([np.cos(heading), np.sin(heading), 0.0])
        lateral = np.array([-np.sin(heading), np.cos(heading), 0.0])
        targets[0] = np.array([0.0, 0.0, leader[2]])  # leader flies at the asset
        for i in range(1, n):
            rank = (i + 1) // 2
            side = 1.0 if i % 2 else -1.0
            targets[i] = (leader
                          - forward * config.formation_spacing_m * rank * 0.5
                          + lateral * config.formation_spacing_m * rank * side)
        return targets

    if coordination == "encirclement":
        # Distinct, evenly spaced bearings at a shared radius.
        radius = scenario.protected_radius_m * config.encircle_radius_scale
        for i in range(n):
            bearing = 2.0 * np.pi * i / n + 0.15 * t / scenario.duration_s
            targets[i] = np.array([radius * np.cos(bearing),
                                   radius * np.sin(bearing), positions[i, 2]])
        return targets

    if coordination == "sequential":
        # One drone closes at a time; the rest hold their standoff.
        slot = int((t / scenario.duration_s) * n) % n
        standoff = scenario.protected_radius_m * 2.0
        for i in range(n):
            if i == slot:
                targets[i] = np.array([0.0, 0.0, positions[i, 2]])
            else:
                bearing = np.arctan2(positions[i, 1], positions[i, 0])
                targets[i] = np.array([standoff * np.cos(bearing),
                                       standoff * np.sin(bearing),
                                       positions[i, 2]])
        return targets

    raise ValueError(f"unknown coordination {coordination!r}, "
                     f"expected one of {SWARM_CLASSES}")


def _independent_waypoints(n: int, scenario: Scenario,
                           rng: np.random.Generator) -> np.ndarray:
    bearings = rng.uniform(0, 2 * np.pi, size=n)
    ranges = rng.uniform(scenario.protected_radius_m,
                         scenario.approach_radius_m, size=n)
    altitudes = rng.uniform(30.0, 90.0, size=n)
    return np.stack([ranges * np.cos(bearings), ranges * np.sin(bearings),
                     altitudes], axis=1)


def simulate_swarm(coordination: str, scenario: Scenario, limits: KinematicLimits,
                   observation: ObservationModel, config: SwarmConfig,
                   seed: int) -> dict[str, Any]:
    """One swarm scenario -> true paths, observed tracks, validity mask."""
    if coordination not in SWARM_CLASSES:
        raise ValueError(f"unknown coordination {coordination!r}")
    rng = np.random.default_rng(seed)
    n = config.n_drones
    n_steps = scenario.n_steps

    bearings = rng.uniform(0, 2 * np.pi, size=n)
    ranges = rng.uniform(scenario.approach_radius_m * 0.6,
                         scenario.approach_radius_m, size=n)
    altitudes = rng.uniform(35.0, 85.0, size=n)
    positions = np.stack([ranges * np.cos(bearings), ranges * np.sin(bearings),
                          altitudes], axis=1)
    velocities = np.zeros((n, 3))
    for i in range(n):
        inward = -positions[i].copy()
        inward[2] = 0.0
        velocities[i] = inward / np.linalg.norm(inward) * config.leader_speed_mps

    drift_phases = rng.uniform(0, 2 * np.pi, size=(n, 2))
    drift_periods = rng.uniform(25.0, 70.0, size=(n, 2))
    fixed_waypoints = _independent_waypoints(n, scenario, rng)

    true_paths = np.empty((n, n_steps, 3))
    for k in range(n_steps):
        true_paths[:, k] = positions
        t = k * scenario.dt
        if coordination == "independent":
            targets = fixed_waypoints
        else:
            targets = _targets(coordination, t, scenario, config, positions, rng)

        for i in range(n):
            # Jitter keeps coordination sloppy: a geometrically perfect
            # formation would be trivially detectable and unlike reality.
            noisy_target = targets[i] + rng.normal(0.0, config.jitter_m, size=3)
            noisy_target[2] = np.clip(noisy_target[2], limits.min_altitude_m + 5,
                                      limits.max_altitude_m - 5)
            acceleration = _seek(positions[i], velocities[i], noisy_target,
                                 config.leader_speed_mps, gain=0.9)
            acceleration = acceleration + altitude_barrier(positions[i],
                                                           velocities[i], limits)
            speed = float(np.linalg.norm(velocities[i, :2]))
            if speed > 1e-6:
                heading = np.array([velocities[i, 0] / speed,
                                    velocities[i, 1] / speed, 0.0])
                acceleration = acceleration + flight_drift(
                    t, drift_phases[i], heading, 0.088, 0.20, drift_periods[i])
            positions[i], velocities[i] = step(positions[i], velocities[i],
                                               acceleration, scenario.dt, limits)

    for i in range(n):
        breaches = violations(true_paths[i], scenario.dt, limits)
        if any(breaches.values()):
            raise RuntimeError(
                f"swarm drone {i} in a {coordination!r} scenario violates the "
                f"kinematic envelope: {breaches}. A physically impossible track "
                f"must not become training data."
            )

    observed = np.empty_like(true_paths)
    valid = np.empty((n, n_steps), dtype=bool)
    for i in range(n):
        observed[i], valid[i] = observation.apply(true_paths[i], rng)

    return {
        "coordination": coordination,
        "coordination_index": SWARM_CLASSES.index(coordination),
        "positions": true_paths,
        "observed": observed,
        "valid": valid,
        "seed": seed,
        "n_drones": n,
    }
