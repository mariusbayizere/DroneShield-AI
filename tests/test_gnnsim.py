"""Tests for GNN-SIM: swarm generation, graph construction, features, model.

SIMULATION ONLY. A trivial 11-feature baseline already scores 0.9933 on this
data, so no accuracy figure here means what it appears to -- these test the
machinery.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.gnnsim.dataset import build_frame_edges, collate_graphs
from src.gnnsim.features import FEATURE_NAMES, swarm_features
from src.gnnsim.model import GNNSIMModel, SwarmGraphEncoder
from src.gnnsim.swarm import (
    ARCHETYPE_CAVEAT,
    SIMULATION_NOTICE,
    SWARM_CLASSES,
    SwarmConfig,
    simulate_swarm,
)
from src.sim.kinematics import KinematicLimits, violations
from src.sim.observation import ObservationModel
from src.sim.scenario import Scenario

SCENARIO = Scenario(duration_s=40.0, sample_rate_hz=10.0)
LIMITS = KinematicLimits()
CLEAN = ObservationModel(position_noise_m=0.0, dropout_rate=0.0)
CONFIG = SwarmConfig(n_drones=4)


def swarm(coordination: str, seed: int = 0, config: SwarmConfig = CONFIG):
    return simulate_swarm(coordination, SCENARIO, LIMITS, CLEAN, config, seed)


# --- swarm generation ---------------------------------------------------


def test_all_classes_generate_flyable_swarms():
    for coordination in SWARM_CLASSES:
        scenario = swarm(coordination)
        for drone in range(scenario["n_drones"]):
            breaches = violations(scenario["positions"][drone], SCENARIO.dt, LIMITS)
            assert sum(breaches.values()) == 0


def test_unknown_coordination_rejected():
    with pytest.raises(ValueError):
        swarm("telepathy")


def test_output_shapes():
    scenario = swarm("formation")
    assert scenario["positions"].shape == (4, SCENARIO.n_steps, 3)
    assert scenario["observed"].shape == scenario["positions"].shape
    assert scenario["valid"].shape == (4, SCENARIO.n_steps)


def test_generation_is_reproducible():
    a, b = swarm("encirclement", seed=5), swarm("encirclement", seed=5)
    assert np.allclose(a["positions"], b["positions"])


def test_different_seeds_differ():
    a, b = swarm("encirclement", seed=1), swarm("encirclement", seed=2)
    assert not np.allclose(a["positions"], b["positions"])


def test_formation_is_tighter_than_independent():
    """The archetypes must actually differ in the way they claim to."""
    def mean_pairwise(coordination):
        positions = swarm(coordination, seed=3)["positions"]
        pair = np.linalg.norm(positions[:, None, :, :2] - positions[None, :, :, :2],
                              axis=-1)
        upper = np.triu_indices(positions.shape[0], 1)
        return pair[upper].mean()
    assert mean_pairwise("formation") < mean_pairwise("independent")


def test_encirclement_spreads_bearings_more_than_formation():
    def bearing_spread(coordination):
        positions = swarm(coordination, seed=4)["positions"]
        bearings = np.arctan2(positions[:, :, 1], positions[:, :, 0])
        return float(1.0 - np.abs(np.mean(np.exp(1j * bearings), axis=0)).mean())
    assert bearing_spread("encirclement") > bearing_spread("formation")


def test_jitter_loosens_coordination():
    """Zero jitter would make formations geometrically perfect and unreal."""
    def spread(jitter):
        positions = swarm("formation", seed=6,
                          config=SwarmConfig(n_drones=4, jitter_m=jitter))["positions"]
        pair = np.linalg.norm(positions[:, None, :, :2] - positions[None, :, :, :2],
                              axis=-1)
        return pair[np.triu_indices(4, 1)].std()
    assert spread(60.0) > spread(5.0)


def test_archetype_caveat_names_the_second_layer_of_invention():
    assert "SECOND layer of invention" in ARCHETYPE_CAVEAT
    assert "AUTHORED ARCHETYPES" in ARCHETYPE_CAVEAT
    assert "not field validated" in SIMULATION_NOTICE


# --- graph construction -------------------------------------------------


def test_edges_join_only_pairs_within_the_radius():
    positions = np.array([[0.0, 0.0, 50.0], [100.0, 0.0, 50.0],
                          [900.0, 0.0, 50.0]])
    edge_index, weight = build_frame_edges(positions, edge_radius_m=500.0)
    pairs = set(map(tuple, edge_index.T.tolist()))
    assert (0, 1) in pairs and (1, 0) in pairs
    assert (0, 2) not in pairs and (2, 0) not in pairs
    assert weight.shape == (edge_index.shape[1], 1)


def test_no_self_loops():
    positions = np.zeros((4, 3))
    edge_index, _ = build_frame_edges(positions, 500.0)
    assert not any(a == b for a, b in edge_index.T.tolist())


def test_edge_weight_is_normalized_separation():
    positions = np.array([[0.0, 0.0, 0.0], [250.0, 0.0, 0.0]])
    _, weight = build_frame_edges(positions, edge_radius_m=500.0)
    assert weight.flatten()[0] == pytest.approx(0.5)


def test_widely_separated_drones_give_an_empty_graph():
    positions = np.array([[0.0, 0.0, 0.0], [10_000.0, 0.0, 0.0]])
    edge_index, _ = build_frame_edges(positions, 500.0)
    assert edge_index.shape[1] == 0


def test_collate_offsets_node_indices_so_batches_do_not_share_nodes():
    a = (torch.zeros(6, 10), torch.tensor([[0, 1], [1, 0]]),
         torch.zeros(2, 1), torch.tensor(0))
    b = (torch.zeros(6, 10), torch.tensor([[0, 1], [1, 0]]),
         torch.zeros(2, 1), torch.tensor(1))
    x, edge_index, edge_attr, labels = collate_graphs([a, b])
    assert x.shape == (12, 10)
    # The second scenario's edges must have been shifted past the first's nodes.
    assert edge_index[:, 2:].min() >= 6
    assert labels.tolist() == [0, 1]


# --- trivial swarm features --------------------------------------------


def test_feature_vector_length_matches_names():
    scenario = swarm("formation")
    features = swarm_features(scenario["observed"], scenario["valid"],
                              SCENARIO.dt, 200.0, 500.0)
    assert features.shape == (len(FEATURE_NAMES),)


def test_features_are_finite_with_dropouts():
    scenario = simulate_swarm("sequential", SCENARIO, LIMITS,
                              ObservationModel(dropout_rate=0.4), CONFIG, seed=7)
    features = swarm_features(scenario["observed"], scenario["valid"],
                              SCENARIO.dt, 200.0, 500.0)
    assert np.isfinite(features).all()


def test_distance_features_are_scale_invariant():
    """Phase 5: absolute distances encode one site's geometry."""
    scenario = swarm("formation", seed=8)
    small = swarm_features(scenario["observed"], scenario["valid"],
                           SCENARIO.dt, 200.0, 500.0)
    large = swarm_features(scenario["observed"], scenario["valid"],
                           SCENARIO.dt, 400.0, 500.0)
    i = FEATURE_NAMES.index("mean_pairwise_distance")
    assert small[i] == pytest.approx(large[i] * 2.0)


def test_speed_feature_is_not_scale_invariant():
    scenario = swarm("formation", seed=8)
    small = swarm_features(scenario["observed"], scenario["valid"],
                           SCENARIO.dt, 200.0, 500.0)
    large = swarm_features(scenario["observed"], scenario["valid"],
                           SCENARIO.dt, 400.0, 500.0)
    i = FEATURE_NAMES.index("mean_speed_mps")
    assert small[i] == pytest.approx(large[i])


# --- model --------------------------------------------------------------


def test_encoder_output_dimension_reflects_heads():
    encoder = SwarmGraphEncoder(input_dim=10, hidden_dim=16, layers=2, heads=4)
    assert encoder.output_dim == 16 * 4


def test_encoder_requires_at_least_one_layer():
    with pytest.raises(ValueError):
        SwarmGraphEncoder(layers=0)


def test_model_forward_shape():
    model = GNNSIMModel(n_drones=4, gat_hidden=16, gat_heads=4, lstm_hidden=32)
    frames, drones, batch = 5, 4, 2
    x = torch.randn(batch * frames * drones, 10)
    edge_index = torch.tensor([[0, 1], [1, 0]])
    edge_attr = torch.zeros(2, 1)
    logits = model(x, edge_index, edge_attr, batch, frames)
    assert logits.shape == (batch, len(SWARM_CLASSES))


def test_model_handles_a_graph_with_no_edges():
    """Drones scattered beyond the edge radius are a real scenario."""
    model = GNNSIMModel(n_drones=4, gat_hidden=16, gat_heads=4, lstm_hidden=32)
    x = torch.randn(1 * 3 * 4, 10)
    logits = model(x, torch.zeros((2, 0), dtype=torch.long),
                   torch.zeros((0, 1)), 1, 3)
    assert logits.shape == (1, len(SWARM_CLASSES))
    assert torch.isfinite(logits).all()


def test_gradients_flow_through_the_graph_encoder():
    model = GNNSIMModel(n_drones=4, gat_hidden=16, gat_heads=4, lstm_hidden=32)
    x = torch.randn(2 * 3 * 4, 10)
    logits = model(x, torch.tensor([[0, 1], [1, 0]]), torch.zeros(2, 1), 2, 3)
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
    assert model.encoder.layers[0].lin.weight.grad is not None
    assert model.lstm.weight_ih_l0.grad is not None
