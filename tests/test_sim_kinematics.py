"""Tests for the drone motion model's physical envelope.

Physical realizability is the one property of this simulator that is not an
authored assumption, so it is the one worth testing hard: a trajectory a real
quadcopter could not fly is useless as Phase 6 training data.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.sim.kinematics import (
    KinematicLimits,
    altitude_barrier,
    clamp_norm,
    step,
    violations,
)

LIMITS = KinematicLimits()


def test_clamp_norm_leaves_short_vectors_alone():
    v = np.array([1.0, 2.0, 3.0])
    assert np.allclose(clamp_norm(v, 100.0), v)


def test_clamp_norm_preserves_direction():
    v = np.array([30.0, 40.0, 0.0])  # norm 50
    clamped = clamp_norm(v, 10.0)
    assert np.linalg.norm(clamped) == pytest.approx(10.0)
    assert np.allclose(clamped / 10.0, v / 50.0)


def test_clamp_norm_handles_zero_vector():
    assert np.allclose(clamp_norm(np.zeros(3), 5.0), np.zeros(3))


def test_acceleration_is_capped():
    """A controller cannot ask for more thrust than the airframe has."""
    p, v = np.array([0.0, 0.0, 50.0]), np.zeros(3)
    huge = np.array([1000.0, 0.0, 0.0])
    _, velocity = step(p, v, huge, 0.1, LIMITS)
    assert np.linalg.norm(velocity) <= LIMITS.max_accel_mps2 * 0.1 + 1e-9


def test_horizontal_speed_is_capped():
    p, v = np.array([0.0, 0.0, 50.0]), np.array([100.0, 0.0, 0.0])
    _, velocity = step(p, v, np.zeros(3), 0.1, LIMITS)
    assert np.linalg.norm(velocity[:2]) <= LIMITS.max_speed_mps + 1e-9


def test_climb_and_descent_have_separate_limits():
    """A multirotor descends slower than it climbs -- own downwash."""
    assert LIMITS.max_descent_mps < LIMITS.max_climb_mps
    p = np.array([0.0, 0.0, 50.0])
    _, up = step(p, np.array([0.0, 0.0, 100.0]), np.zeros(3), 0.1, LIMITS)
    _, down = step(p, np.array([0.0, 0.0, -100.0]), np.zeros(3), 0.1, LIMITS)
    assert up[2] == pytest.approx(LIMITS.max_climb_mps)
    assert down[2] == pytest.approx(-LIMITS.max_descent_mps)


def test_altitude_floor_is_enforced_and_kills_downward_velocity():
    p = np.array([0.0, 0.0, LIMITS.min_altitude_m + 0.01])
    position, velocity = step(p, np.array([0.0, 0.0, -3.0]), np.zeros(3), 0.1, LIMITS)
    assert position[2] >= LIMITS.min_altitude_m - 1e-9
    assert velocity[2] >= 0.0


def test_altitude_ceiling_is_enforced():
    p = np.array([0.0, 0.0, LIMITS.max_altitude_m - 0.01])
    position, velocity = step(p, np.array([0.0, 0.0, 5.0]), np.zeros(3), 0.1, LIMITS)
    assert position[2] <= LIMITS.max_altitude_m + 1e-9
    assert velocity[2] <= 0.0


def test_invalid_limits_rejected():
    with pytest.raises(ValueError):
        KinematicLimits(max_speed_mps=-1.0)
    with pytest.raises(ValueError):
        KinematicLimits(min_altitude_m=200.0, max_altitude_m=100.0)


# --- the violations detector -------------------------------------------


def test_violations_clean_on_a_legal_path():
    positions = np.stack([np.array([i * 1.0, 0.0, 50.0]) for i in range(50)])
    assert sum(violations(positions, 1.0, LIMITS).values()) == 0


def test_violations_detects_excess_speed():
    positions = np.stack([np.array([i * 100.0, 0.0, 50.0]) for i in range(10)])
    assert violations(positions, 1.0, LIMITS)["speed"] > 0


def test_violations_detects_altitude_breach():
    positions = np.stack([np.array([0.0, 0.0, 500.0]) for _ in range(10)])
    assert violations(positions, 1.0, LIMITS)["altitude_high"] > 0


# --- altitude barrier ---------------------------------------------------


def test_barrier_is_inactive_in_mid_envelope():
    accel = altitude_barrier(np.array([0.0, 0.0, 60.0]), np.zeros(3), LIMITS)
    assert np.allclose(accel, np.zeros(3))


def test_barrier_pushes_up_near_the_floor():
    accel = altitude_barrier(np.array([0.0, 0.0, 5.0]), np.zeros(3), LIMITS)
    assert accel[2] > 0


def test_barrier_pushes_down_near_the_ceiling():
    accel = altitude_barrier(np.array([0.0, 0.0, 115.0]), np.zeros(3), LIMITS)
    assert accel[2] < 0


def test_barrier_only_acts_vertically():
    accel = altitude_barrier(np.array([0.0, 0.0, 5.0]), np.zeros(3), LIMITS)
    assert accel[0] == 0.0 and accel[1] == 0.0
