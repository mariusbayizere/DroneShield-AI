"""Tests for BICE's features, windowing, splitting and model.

SIMULATION ONLY. These test the machinery, not intent recognition -- Phase 5
established that a trivial baseline scores 1.0000 on this data, so no accuracy
number here would mean what it appears to.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.bice.dataset import BICEWindowDataset, split_flights
from src.bice.features import (
    ALTITUDE_SCALE_M,
    FEATURE_NAMES,
    MAX_SPEED_MPS,
    sequence_features,
)
from src.bice.model import BICEModel, TemporalSelfAttention, joint_loss
from src.sim.patterns import INTENT_CLASSES


def straight_track(n: int = 50, speed: float = 10.0, dt: float = 0.1):
    positions = np.stack([
        np.array([500.0 - speed * dt * i, 0.0, 60.0]) for i in range(n)])
    return positions, np.ones(n, dtype=bool)


# --- per-timestep features ---------------------------------------------


def test_feature_vector_shape_matches_declared_names():
    positions, valid = straight_track()
    features = sequence_features(positions, valid, 0.1, 200.0)
    assert features.shape == (len(positions), len(FEATURE_NAMES))


def test_distance_is_divided_by_the_protected_radius():
    """The Phase 5 finding: absolute distances encode one site's geometry."""
    positions, valid = straight_track()
    small = sequence_features(positions, valid, 0.1, 200.0)
    large = sequence_features(positions, valid, 0.1, 400.0)
    i = FEATURE_NAMES.index("distance_over_radius")
    assert np.allclose(small[:, i], large[:, i] * 2.0)


def test_altitude_is_NOT_divided_by_the_protected_radius():
    """Altitude is set by the airframe and regulations, not by site size.

    Scaling it by the radius would create a spurious dependence on the very
    parameter the representation is meant to be invariant to.
    """
    positions, valid = straight_track()
    small = sequence_features(positions, valid, 0.1, 200.0)
    large = sequence_features(positions, valid, 0.1, 400.0)
    i = FEATURE_NAMES.index("altitude_over_100m")
    assert np.allclose(small[:, i], large[:, i])
    assert small[0, i] == pytest.approx(60.0 / ALTITUDE_SCALE_M)


def test_speed_is_NOT_divided_by_the_protected_radius():
    positions, valid = straight_track()
    small = sequence_features(positions, valid, 0.1, 200.0)
    large = sequence_features(positions, valid, 0.1, 400.0)
    i = FEATURE_NAMES.index("speed_over_vmax")
    assert np.allclose(small[:, i], large[:, i])


def test_speed_matches_the_true_speed():
    positions, valid = straight_track(speed=10.0)
    features = sequence_features(positions, valid, 0.1, 200.0)
    i = FEATURE_NAMES.index("speed_over_vmax")
    assert features[-1, i] * MAX_SPEED_MPS == pytest.approx(10.0, abs=0.2)


def test_closing_speed_is_positive_when_approaching():
    positions, valid = straight_track(speed=10.0)  # flies toward the origin
    features = sequence_features(positions, valid, 0.1, 200.0)
    i = FEATURE_NAMES.index("closing_speed_over_vmax")
    assert features[-1, i] > 0


def test_bearing_is_a_continuous_sin_cos_pair():
    """A raw angle would jump by 2*pi at the wrap; the pair does not."""
    positions = np.stack([np.array([np.cos(a) * 300, np.sin(a) * 300, 50.0])
                          for a in np.linspace(-np.pi + 0.01, np.pi - 0.01, 40)])
    features = sequence_features(positions, np.ones(40, dtype=bool), 0.1, 200.0)
    s = FEATURE_NAMES.index("bearing_sin")
    c = FEATURE_NAMES.index("bearing_cos")
    assert np.allclose(features[:, s] ** 2 + features[:, c] ** 2, 1.0)
    assert np.abs(np.diff(features[:, s])).max() < 0.5


def test_dropouts_are_forward_filled_not_interpolated():
    """Interpolation would leak future information into the present."""
    positions, valid = straight_track(n=20)
    valid[10] = False
    observed = positions.copy()
    observed[10] = np.nan
    features = sequence_features(observed, valid, 0.1, 200.0)
    assert np.isfinite(features).all()
    i = FEATURE_NAMES.index("distance_over_radius")
    assert features[10, i] == pytest.approx(features[9, i])


def test_valid_channel_flags_dropped_samples():
    positions, valid = straight_track(n=20)
    valid[5] = False
    observed = positions.copy()
    observed[5] = np.nan
    features = sequence_features(observed, valid, 0.1, 200.0)
    v = FEATURE_NAMES.index("valid")
    assert features[5, v] == 0.0 and features[4, v] == 1.0


def test_leading_gap_does_not_produce_nan():
    positions, valid = straight_track(n=10)
    valid[0] = False
    observed = positions.copy()
    observed[0] = np.nan
    assert np.isfinite(sequence_features(observed, valid, 0.1, 200.0)).all()


def test_invalid_radius_rejected():
    positions, valid = straight_track()
    with pytest.raises(ValueError):
        sequence_features(positions, valid, 0.1, 0.0)


# --- splitting ----------------------------------------------------------


def test_split_is_by_flight_with_no_overlap():
    labels = np.repeat(np.arange(4), 50)
    splits = split_flights(len(labels), labels, seed=0)
    train, val, test = (set(splits[k].tolist()) for k in ("train", "val", "test"))
    assert train.isdisjoint(val) and train.isdisjoint(test) and val.isdisjoint(test)
    assert len(train | val | test) == len(labels)


def test_split_is_class_stratified():
    labels = np.repeat(np.arange(4), 50)
    splits = split_flights(len(labels), labels, seed=0)
    for name in ("train", "val", "test"):
        counts = np.bincount(labels[splits[name]], minlength=4)
        assert counts.min() > 0
        assert counts.max() - counts.min() <= 1


def test_split_is_reproducible():
    labels = np.repeat(np.arange(4), 20)
    a = split_flights(len(labels), labels, seed=7)
    b = split_flights(len(labels), labels, seed=7)
    assert np.array_equal(a["test"], b["test"])


# --- model --------------------------------------------------------------


def test_model_output_shapes():
    model = BICEModel()
    logits, displacement, weights = model(torch.randn(3, 300, 10))
    assert logits.shape == (3, len(INTENT_CLASSES))
    assert displacement.shape == (3, 3, 3)
    assert weights.shape == (3, 300)


def test_attention_weights_are_a_distribution_over_time():
    model = BICEModel()
    _, _, weights = model(torch.randn(2, 120, 10))
    assert torch.allclose(weights.sum(dim=1), torch.ones(2), atol=1e-5)
    assert (weights >= 0).all()


def test_lstm_is_bidirectional_with_the_configured_depth():
    model = BICEModel(hidden_size=128, num_layers=2)
    assert model.lstm.bidirectional is True
    assert model.lstm.num_layers == 2
    assert model.lstm.hidden_size == 128


def test_attention_head_count_must_divide_the_dimension():
    with pytest.raises(ValueError):
        TemporalSelfAttention(dim=100, heads=8)


def test_model_handles_variable_sequence_length():
    model = BICEModel()
    for length in (50, 300, 400):
        logits, _, weights = model(torch.randn(2, length, 10))
        assert logits.shape == (2, 4) and weights.shape == (2, length)


def test_joint_loss_combines_both_heads():
    logits = torch.randn(4, 4)
    displacement = torch.randn(4, 3, 3) * 100
    labels = torch.tensor([0, 1, 2, 3])
    targets = torch.randn(4, 3, 3) * 100
    total, parts = joint_loss(logits, displacement, labels, targets,
                              lambda_traj=0.4)
    assert total.item() == pytest.approx(
        parts["classification_loss"] + 0.4 * parts["trajectory_loss"], rel=1e-5)


def test_trajectory_loss_is_scaled_so_it_cannot_swamp_classification():
    """A 300 m error unscaled would contribute ~90,000 against a CE of ~1."""
    logits = torch.zeros(2, 4)
    labels = torch.tensor([0, 1])
    targets = torch.full((2, 3, 3), 300.0)
    _, parts = joint_loss(logits, torch.zeros(2, 3, 3), labels, targets)
    assert parts["trajectory_loss"] < 100.0


def test_perfect_prediction_gives_zero_trajectory_loss():
    targets = torch.randn(2, 3, 3) * 50
    _, parts = joint_loss(torch.zeros(2, 4), targets.clone(),
                          torch.tensor([0, 1]), targets)
    assert parts["trajectory_loss"] == pytest.approx(0.0, abs=1e-9)


def test_gradients_reach_both_heads():
    model = BICEModel()
    logits, displacement, _ = model(torch.randn(2, 60, 10))
    loss, _ = joint_loss(logits, displacement, torch.tensor([0, 1]),
                         torch.randn(2, 3, 3) * 10)
    loss.backward()
    assert model.classifier[-1].weight.grad is not None
    assert model.predictor[-1].weight.grad is not None
    assert model.lstm.weight_ih_l0.grad is not None


# --- windowed dataset ---------------------------------------------------


@pytest.fixture(scope="module")
def tiny_dataset(tmp_path_factory):
    """A small real generated dataset, long enough for a 30 s window + 120 s."""
    from src.sim.generate import generate_dataset, save_dataset
    from src.sim.kinematics import KinematicLimits
    from src.sim.observation import ObservationModel
    from src.sim.scenario import Scenario

    scenario = Scenario(duration_s=200.0, sample_rate_hz=10.0)
    limits, observation = KinematicLimits(), ObservationModel()
    root = tmp_path_factory.mktemp("bice_data")
    trajectories = generate_dataset(2, scenario, limits, observation, seed=0)
    save_dataset(trajectories, root, scenario, limits, observation, seed=0)
    return root


def test_dataset_windows_never_cross_flights(tiny_dataset):
    dataset = BICEWindowDataset(tiny_dataset, window_steps=300, stride_steps=300)
    n_steps = dataset.positions.shape[1]
    for flight, start in dataset.index:
        assert 0 <= start
        assert start + dataset.window_steps + dataset.max_horizon_steps <= n_steps


def test_dataset_item_shapes(tiny_dataset):
    dataset = BICEWindowDataset(tiny_dataset, window_steps=300, stride_steps=300)
    sequence, label, targets = dataset[0]
    assert sequence.shape == (300, len(FEATURE_NAMES))
    assert targets.shape == (3, 3)
    assert 0 <= int(label) < len(INTENT_CLASSES)


def test_targets_come_from_the_true_path_not_the_noisy_track(tiny_dataset):
    """Input is what the tracker saw; the target is where the drone went."""
    dataset = BICEWindowDataset(tiny_dataset, window_steps=300, stride_steps=300)
    flight, start = dataset.index[0]
    stop = start + dataset.window_steps
    _, _, targets = dataset[0]
    anchor = dataset.positions[flight, stop - 1]
    expected = dataset.positions[flight, stop - 1 + dataset.horizon_steps[0]] - anchor
    assert np.allclose(targets[0].numpy(), expected, atol=1e-4)


def test_dataset_rejects_flights_too_short_for_the_horizon(tiny_dataset):
    with pytest.raises(ValueError, match="Generate longer flights"):
        BICEWindowDataset(tiny_dataset, window_steps=1500, stride_steps=1500)


def test_window_labels_match_their_flights(tiny_dataset):
    dataset = BICEWindowDataset(tiny_dataset, window_steps=300, stride_steps=300)
    labels = dataset.window_labels()
    flights = dataset.window_flights()
    assert np.array_equal(labels, dataset.labels[flights])


def test_restricting_flight_ids_restricts_windows(tiny_dataset):
    everything = BICEWindowDataset(tiny_dataset, window_steps=300, stride_steps=300)
    subset = BICEWindowDataset(tiny_dataset, window_steps=300, stride_steps=300,
                               flight_ids=np.array([0, 1]))
    assert len(subset) < len(everything)
    assert set(subset.window_flights().tolist()) == {0, 1}


def test_scale_invariance_uses_the_dataset_own_radius(tiny_dataset):
    dataset = BICEWindowDataset(tiny_dataset, window_steps=300, stride_steps=300)
    assert dataset.protected_radius_m == \
        dataset.manifest["scenario"]["protected_radius_m"]


# --- the constant-velocity trajectory baseline --------------------------


def test_constant_velocity_baseline_is_exact_on_straight_flight(tmp_path):
    """A drone flying straight at constant speed is perfectly predicted by
    'assume it keeps doing that'. If the baseline cannot get this right, any
    comparison against BICE's RMSE is meaningless."""
    import importlib.util
    from pathlib import Path as _Path

    script = _Path(__file__).resolve().parents[1] / "scripts" / "eval_bice.py"
    spec = importlib.util.spec_from_file_location("eval_bice", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class FakeDataset:
        dt = 0.1
        window_steps = 50
        horizons_s = (30.0,)
        horizon_steps = [300]

        def __init__(self):
            n = 400
            speed = 10.0
            self.positions = np.stack([np.stack([
                np.array([speed * self.dt * i, 0.0, 50.0]) for i in range(n)])])
            self.observed = self.positions.copy()
            self.valid = np.ones((1, n), dtype=bool)
            self.index = [(0, 0)]

    rmse, travelled, stationary = module.constant_velocity_baseline(
        FakeDataset(), [0])
    assert rmse["30s"] < 1e-6
    assert travelled["30s"] == pytest.approx(10.0 * 30.0, rel=1e-6)
    # "stays put" is badly wrong on a moving target -- it should equal the
    # distance actually covered, which is the correct scale reference for RMSE.
    assert stationary["30s"] == pytest.approx(10.0 * 30.0, rel=1e-6)


def test_stationary_baseline_is_exact_on_a_hovering_drone(tmp_path):
    """Mirror case: a drone that does not move is perfectly predicted by
    'it stays put', and constant-velocity should match it too."""
    import importlib.util
    from pathlib import Path as _Path

    script = _Path(__file__).resolve().parents[1] / "scripts" / "eval_bice.py"
    spec = importlib.util.spec_from_file_location("eval_bice2", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Hovering:
        dt = 0.1
        window_steps = 50
        horizons_s = (30.0,)
        horizon_steps = [300]

        def __init__(self):
            n = 400
            self.positions = np.stack([np.stack([
                np.array([250.0, 0.0, 50.0]) for _ in range(n)])])
            self.observed = self.positions.copy()
            self.valid = np.ones((1, n), dtype=bool)
            self.index = [(0, 0)]

    rmse, travelled, stationary = module.constant_velocity_baseline(Hovering(), [0])
    assert stationary["30s"] < 1e-6
    assert rmse["30s"] < 1e-6
    assert travelled["30s"] < 1e-6
