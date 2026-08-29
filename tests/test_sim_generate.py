"""Tests for archetype behaviour, dataset generation, and the trivial baseline.

The archetype tests assert the behaviours the classes CLAIM to have. They do
not validate that real drones behave this way -- nothing in this project can,
and docs/phase5_sim.md says so.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.common.baseline import SoftmaxRegression, standardize, stratified_split
from src.sim.features import FEATURE_NAMES, feature_matrix, trajectory_features
from src.sim.generate import (
    ARCHETYPE_CAVEAT,
    generate_dataset,
    save_dataset,
    simulate_one,
)
from src.sim.kinematics import KinematicLimits, violations
from src.sim.observation import ObservationModel
from src.sim.patterns import INTENT_CLASSES, SIMULATION_NOTICE, sample_params
from src.sim.scenario import Scenario

SCENARIO = Scenario(duration_s=60.0, sample_rate_hz=10.0)
LIMITS = KinematicLimits()
CLEAN = ObservationModel(position_noise_m=0.0, dropout_rate=0.0)


def fly(intent: str, seed: int = 0, observation=CLEAN):
    return simulate_one(intent, SCENARIO, LIMITS, observation, seed)


# --- archetype behaviour ------------------------------------------------


def test_all_four_classes_are_flyable():
    for intent in INTENT_CLASSES:
        traj = fly(intent)
        assert sum(violations(traj.positions, SCENARIO.dt, LIMITS).values()) == 0


def test_approach_ends_closer_than_it_starts():
    distance = np.linalg.norm(fly("approach", seed=3).positions[:, :2], axis=1)
    assert distance[-1] < distance[0]


def test_surveillance_holds_a_standoff_band():
    """An orbit keeps roughly constant range rather than closing."""
    distance = np.linalg.norm(fly("surveillance", seed=4).positions[:, :2], axis=1)
    second_half = distance[len(distance) // 2:]
    assert second_half.std() < 0.35 * second_half.mean()


def test_transit_leaves_again():
    """A transit's range is V-shaped: in, past, out."""
    distance = np.linalg.norm(fly("transit", seed=5).positions[:, :2], axis=1)
    assert distance[-1] > distance.min()


def test_evasive_turns_more_than_transit():
    def mean_turn(intent, seed):
        v = np.diff(fly(intent, seed).positions, axis=0)
        heading = np.arctan2(v[:, 1], v[:, 0])
        return np.abs((np.diff(heading) + np.pi) % (2 * np.pi) - np.pi).mean()
    assert mean_turn("evasive", 6) > mean_turn("transit", 6)


def test_unknown_intent_rejected():
    with pytest.raises(ValueError):
        fly("hostile_intent_we_never_defined")


# --- per-flight variability --------------------------------------------


def test_zero_variability_is_deterministic_across_flights():
    a = sample_params("approach", np.random.default_rng(1), variability=0.0)
    b = sample_params("approach", np.random.default_rng(2), variability=0.0)
    assert a == b


def test_variability_produces_different_parameters():
    a = sample_params("approach", np.random.default_rng(1), variability=1.0)
    b = sample_params("approach", np.random.default_rng(2), variability=1.0)
    assert a != b


def test_variability_widens_the_spread_of_trajectories():
    """The point of variability: class-conditional features must overlap more."""
    def spread(variability):
        trajs = [simulate_one("approach", SCENARIO, LIMITS, CLEAN, s, variability)
                 for s in range(12)]
        return np.std([np.linalg.norm(t.positions[:, :2], axis=1).min()
                       for t in trajs])
    assert spread(1.0) > spread(0.0)


# --- observation model --------------------------------------------------


def test_dropout_marks_samples_nan_and_never_interpolates():
    traj = fly("transit", seed=7, observation=ObservationModel(dropout_rate=0.3))
    assert np.isnan(traj.observed[~traj.valid]).all()
    assert not np.isnan(traj.observed[traj.valid]).any()


def test_track_always_starts_and_ends_valid():
    traj = fly("transit", seed=8, observation=ObservationModel(dropout_rate=0.9))
    assert traj.valid[0] and traj.valid[-1]


def test_noise_perturbs_but_does_not_replace_the_path():
    traj = fly("approach", seed=9, observation=ObservationModel(
        position_noise_m=2.0, dropout_rate=0.0))
    offset = np.linalg.norm(traj.observed - traj.positions, axis=1)
    assert 0.0 < offset.mean() < 20.0


def test_invalid_observation_parameters_rejected():
    with pytest.raises(ValueError):
        ObservationModel(dropout_rate=1.0)
    with pytest.raises(ValueError):
        ObservationModel(position_noise_m=-1.0)


# --- dataset generation -------------------------------------------------


def test_dataset_is_class_balanced():
    trajs = generate_dataset(3, SCENARIO, LIMITS, CLEAN, seed=0)
    counts = {c: sum(t.intent == c for t in trajs) for c in INTENT_CLASSES}
    assert set(counts.values()) == {3}


def test_generation_is_reproducible_from_the_seed():
    a = generate_dataset(2, SCENARIO, LIMITS, CLEAN, seed=42)
    b = generate_dataset(2, SCENARIO, LIMITS, CLEAN, seed=42)
    assert np.allclose(a[0].positions, b[0].positions)


def test_different_seeds_give_different_flights():
    a = generate_dataset(2, SCENARIO, LIMITS, CLEAN, seed=1)
    b = generate_dataset(2, SCENARIO, LIMITS, CLEAN, seed=2)
    assert not np.allclose(a[0].positions, b[0].positions)


def test_manifest_carries_the_simulation_and_archetype_labels(tmp_path):
    trajs = generate_dataset(2, SCENARIO, LIMITS, CLEAN, seed=0)
    out = save_dataset(trajs, tmp_path, SCENARIO, LIMITS, CLEAN, seed=0)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["validation_status"] == SIMULATION_NOTICE
    assert manifest["archetype_caveat"] == ARCHETYPE_CAVEAT
    assert "AUTHORED ARCHETYPES" in manifest["archetype_caveat"]


def test_saved_arrays_line_up_with_labels(tmp_path):
    trajs = generate_dataset(2, SCENARIO, LIMITS, CLEAN, seed=0)
    save_dataset(trajs, tmp_path, SCENARIO, LIMITS, CLEAN, seed=0)
    with np.load(tmp_path / "trajectories.npz") as data:
        assert len(data["labels"]) == len(trajs)
        assert data["positions"].shape[0] == len(trajs)
        assert data["positions"].shape[2] == 3


# --- features -----------------------------------------------------------


def test_feature_vector_has_the_declared_length():
    traj = fly("approach")
    assert len(trajectory_features(traj.observed, traj.valid, SCENARIO.dt)) \
        == len(FEATURE_NAMES)


def test_features_ignore_dropped_samples():
    """NaN must not leak into any feature."""
    traj = fly("transit", seed=11, observation=ObservationModel(dropout_rate=0.4))
    assert not np.isnan(trajectory_features(traj.observed, traj.valid,
                                            SCENARIO.dt)).any()


def test_too_short_a_track_returns_zeros_not_nan():
    observed = np.zeros((2, 3))
    valid = np.array([True, False])
    assert np.allclose(trajectory_features(observed, valid, 0.1), 0.0)


def test_approach_has_positive_mean_closing_speed():
    traj = fly("approach", seed=12)
    features = trajectory_features(traj.observed, traj.valid, SCENARIO.dt)
    assert features[FEATURE_NAMES.index("mean_closing_speed_mps")] > 0


# --- the trivial baseline itself ---------------------------------------


def test_softmax_regression_learns_a_separable_problem():
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(-3, 0.5, (80, 2)), rng.normal(3, 0.5, (80, 2))])
    y = np.array([0] * 80 + [1] * 80)
    model = SoftmaxRegression(n_classes=2, epochs=800).fit(x, y)
    assert (model.predict(x) == y).mean() > 0.95


def test_softmax_probabilities_sum_to_one():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(40, 3)), rng.integers(0, 3, 40)
    model = SoftmaxRegression(n_classes=3, epochs=100).fit(x, y)
    assert np.allclose(model.predict_proba(x).sum(axis=1), 1.0)


def test_softmax_is_numerically_stable_on_large_inputs():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(20, 2)) * 1e3
    model = SoftmaxRegression(n_classes=2, epochs=50).fit(x, rng.integers(0, 2, 20))
    assert np.isfinite(model.predict_proba(x)).all()


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        SoftmaxRegression(n_classes=2).predict(np.zeros((2, 2)))


def test_standardize_uses_train_statistics_on_test():
    train = np.array([[0.0], [10.0]])
    test = np.array([[5.0]])
    scaled_train, mean, std = standardize(train)
    scaled_test, _, _ = standardize(test, mean, std)
    assert scaled_train.mean() == pytest.approx(0.0)
    assert scaled_test[0, 0] == pytest.approx(0.0)


def test_standardize_survives_a_constant_column():
    scaled, _, _ = standardize(np.array([[1.0, 5.0], [1.0, 7.0]]))
    assert np.isfinite(scaled).all()


def test_stratified_split_balances_every_class():
    labels = np.array([0] * 40 + [1] * 40 + [2] * 40)
    train, test = stratified_split(labels, 0.25, seed=0)
    for label in (0, 1, 2):
        assert (labels[test] == label).sum() == 10
    assert set(train).isdisjoint(set(test))


def test_baseline_separates_the_archetypes_almost_perfectly():
    """THE headline Phase 5 finding, pinned as a test.

    If a trivial 8-feature model scores this high, a learned Phase 6 model on
    the same data is mostly re-deriving those features. Should the generator
    ever change enough to break this, the reporting rule in the docs needs
    revisiting -- so the test failing is informative, not merely annoying.
    """
    trajs = generate_dataset(40, SCENARIO, LIMITS, CLEAN, seed=0)
    features = feature_matrix(np.stack([t.observed for t in trajs]),
                              np.stack([t.valid for t in trajs]), SCENARIO.dt)
    labels = np.array([t.intent_index for t in trajs])
    train, test = stratified_split(labels, 0.3, seed=0)
    x_train, mean, std = standardize(features[train])
    x_test, _, _ = standardize(features[test], mean, std)
    model = SoftmaxRegression(n_classes=len(INTENT_CLASSES), epochs=2000,
                              seed=0).fit(x_train, labels[train])
    assert (model.predict(x_test) == labels[test]).mean() > 0.90


def test_high_variability_never_produces_negative_parameters():
    """Regression: variability 1.8 widened the interval below zero, and a
    negative jitter standard deviation crashed generation with `scale < 0`."""
    for intent in INTENT_CLASSES:
        for seed in range(60):
            params = sample_params(intent, np.random.default_rng(seed),
                                   variability=2.5)
            assert params.cruise_speed > 0
            assert params.orbit_speed > 0
            assert params.approach_speed > 0
            assert params.jitter > 0
            assert params.orbit_radius_scale > 1.0
            assert params.recentre_gain > 0


def test_generation_survives_high_variability():
    for intent in INTENT_CLASSES:
        simulate_one(intent, SCENARIO, LIMITS, CLEAN, seed=5, variability=2.0)


# --- drift, calibrated against real ADS-B -------------------------------


def _mean_over_flights(metric, n: int = 30) -> float:
    """Average a per-flight metric over several flights.

    Averaged deliberately: per-flight drift amplitude is lognormal, so any
    single flight can legitimately be almost perfectly straight. The claim
    being tested is about the population, matching how the ADS-B comparison is
    computed.
    """
    values = []
    for seed in range(n):
        traj = simulate_one("transit", Scenario(duration_s=120.0), LIMITS,
                            CLEAN, seed=seed)
        values.append(metric(np.diff(traj.positions, axis=0) / 0.1))
    return float(np.mean(values))


def test_drift_produces_nonzero_heading_change():
    """Without drift the simulator flew perfectly straight: 0.000 deg/s mean
    heading change against 0.697 measured on 600 real civilian flights."""
    def turn_rate(v):
        heading = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
        return np.abs((np.diff(heading) + 180.0) % 360.0 - 180.0).mean() / 0.1
    assert _mean_over_flights(turn_rate) > 0.2


def test_drift_produces_nonzero_climb_angle():
    def climb_angle(v):
        speed = np.linalg.norm(v[:, :2], axis=1)
        return np.abs(np.degrees(np.arctan2(v[:, 2],
                                            np.maximum(speed, 1e-6)))).mean()
    assert _mean_over_flights(climb_angle) > 0.2


def test_drift_can_be_disabled():
    traj = simulate_one("transit", Scenario(duration_s=60.0), LIMITS, CLEAN,
                        seed=0, drift_lateral=0.0, drift_vertical=0.0)
    v = np.diff(traj.positions, axis=0) / 0.1
    speed = np.linalg.norm(v[:, :2], axis=1)
    angle = np.abs(np.degrees(np.arctan2(v[:, 2], np.maximum(speed, 1e-6))))
    assert angle.mean() < 0.05


def test_drift_applies_to_every_class_not_just_the_benign_one():
    """Drift on one class only would be a spurious cue for a classifier."""
    for intent in INTENT_CLASSES:
        traj = simulate_one(intent, Scenario(duration_s=120.0), LIMITS, CLEAN,
                            seed=1)
        v = np.diff(traj.positions, axis=0) / 0.1
        speed = np.linalg.norm(v[:, :2], axis=1)
        angle = np.abs(np.degrees(np.arctan2(v[:, 2], np.maximum(speed, 1e-6))))
        assert angle.mean() > 0.0


def test_drift_spread_across_flights_is_heavy_tailed():
    """A fixed amplitude matched the real MEAN but not its spread. KL is a
    distribution comparison, so per-flight amplitude is lognormal."""
    turns = []
    for seed in range(40):
        traj = simulate_one("transit", Scenario(duration_s=120.0), LIMITS,
                            CLEAN, seed=seed)
        v = np.diff(traj.positions, axis=0) / 0.1
        heading = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
        turns.append(np.abs((np.diff(heading) + 180.0) % 360.0 - 180.0).mean() / 0.1)
    turns = np.array(turns)
    # Real ADS-B: mean 0.697, std 1.053 -> coefficient of variation ~1.5.
    assert turns.std() / turns.mean() > 0.8


def test_drift_still_respects_the_kinematic_envelope():
    for intent in INTENT_CLASSES:
        traj = simulate_one(intent, Scenario(duration_s=120.0), LIMITS, CLEAN,
                            seed=2)
        assert sum(violations(traj.positions, 0.1, LIMITS).values()) == 0


# --- scale-invariant features -------------------------------------------


def test_length_scale_normalizes_distance_features():
    traj = fly("approach", seed=13)
    raw = trajectory_features(traj.observed, traj.valid, SCENARIO.dt)
    scaled = trajectory_features(traj.observed, traj.valid, SCENARIO.dt,
                                 length_scale=200.0)
    for i in (FEATURE_NAMES.index("mean_distance_m"),
              FEATURE_NAMES.index("min_distance_m")):
        assert scaled[i] == pytest.approx(raw[i] / 200.0)


def test_length_scale_leaves_speed_features_untouched():
    traj = fly("approach", seed=14)
    raw = trajectory_features(traj.observed, traj.valid, SCENARIO.dt)
    scaled = trajectory_features(traj.observed, traj.valid, SCENARIO.dt, 200.0)
    i = FEATURE_NAMES.index("mean_speed_mps")
    assert scaled[i] == pytest.approx(raw[i])


def test_invalid_length_scale_rejected():
    traj = fly("transit", seed=15)
    with pytest.raises(ValueError):
        trajectory_features(traj.observed, traj.valid, SCENARIO.dt, length_scale=0.0)
