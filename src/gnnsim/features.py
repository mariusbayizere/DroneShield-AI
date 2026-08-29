"""Trivial swarm-level summary features, for the baseline.

# SIMULATION DATA -- not field validated

Deliberately cheap: eleven numbers any engineer would think of in an afternoon,
computed from the observed tracks of a whole scenario. Their job is to answer,
BEFORE a graph network is trained, how much of the coordination signal is
available without any learned representation at all.

Phase 5 and Phase 6 both turned on this question, so it is asked first here
rather than last. If these features already separate the archetypes, then a
GAT's accuracy is measuring generator separability and must be quoted against
this number -- the ground rule 12 pattern, applied to GNN-SIM.

Distances are divided by the protected radius, for the reason Phase 5 measured:
absolute lengths encode one site's geometry and collapse under a geometry shift
(0.689 vs 0.899 scale-invariant).
"""

from __future__ import annotations

import numpy as np

FEATURE_NAMES = [
    "mean_pairwise_distance",        # how spread out the swarm is
    "std_pairwise_distance",
    "mean_nearest_neighbour",        # local tightness
    "nn_distance_stability",         # how CONSTANT tightness is -> rigid formation
    "mean_speed_mps",
    "speed_correlation",             # do they accelerate together?
    "heading_alignment",             # do they point the same way?
    "bearing_spread",                # circular spread around the asset
    "min_distance_to_asset",
    "closest_drone_dominance",       # one drone much closer -> sequential probing
    "mean_graph_degree",             # neighbours within the edge radius
]

VELOCITY_WINDOW_S = 1.0


def swarm_features(observed: np.ndarray, valid: np.ndarray, dt: float,
                   protected_radius_m: float, edge_radius_m: float) -> np.ndarray:
    """`(n_drones, T, 3)` observed tracks -> 11 summary features."""
    n_drones = observed.shape[0]
    track = observed.copy()
    # Forward-fill dropped samples; interpolation would use future information.
    for i in range(n_drones):
        last = None
        for k in range(track.shape[1]):
            if valid[i, k] and np.isfinite(track[i, k]).all():
                last = track[i, k].copy()
            elif last is not None:
                track[i, k] = last
            else:
                track[i, k] = 0.0

    stride = max(1, min(int(round(VELOCITY_WINDOW_S / dt)), track.shape[1] - 1))
    velocity = (track[:, stride:] - track[:, :-stride]) / (stride * dt)
    speed = np.linalg.norm(velocity[:, :, :2], axis=-1)

    delta = track[:, None, :, :2] - track[None, :, :, :2]
    pairwise = np.linalg.norm(delta, axis=-1)                  # (n, n, T)
    upper = np.triu_indices(n_drones, 1)
    pair_values = pairwise[upper] / protected_radius_m

    off_diagonal = pairwise + np.eye(n_drones)[:, :, None] * 1e9
    nearest = off_diagonal.min(axis=1) / protected_radius_m    # (n, T)

    # Speed correlation: do the drones change speed together?
    correlations = []
    for a in range(n_drones):
        for b in range(a + 1, n_drones):
            if speed[a].std() > 1e-6 and speed[b].std() > 1e-6:
                correlations.append(float(np.corrcoef(speed[a], speed[b])[0, 1]))
    speed_correlation = float(np.mean(correlations)) if correlations else 0.0

    heading = np.arctan2(velocity[:, :, 1], velocity[:, :, 0])
    alignment = []
    for a in range(n_drones):
        for b in range(a + 1, n_drones):
            alignment.append(float(np.mean(np.cos(heading[a] - heading[b]))))
    heading_alignment = float(np.mean(alignment)) if alignment else 0.0

    # Circular spread of bearings around the asset: encirclement spreads them
    # evenly, a formation clusters them.
    bearings = np.arctan2(track[:, :, 1], track[:, :, 0])
    resultant = np.abs(np.mean(np.exp(1j * bearings), axis=0))  # (T,)
    bearing_spread = float(1.0 - np.mean(resultant))

    distance_to_asset = np.linalg.norm(track[:, :, :2], axis=-1) / protected_radius_m
    sorted_distance = np.sort(distance_to_asset, axis=0)
    dominance = float(np.mean(sorted_distance[1] - sorted_distance[0])) \
        if n_drones > 1 else 0.0

    degree = float(np.mean(np.sum(pairwise < edge_radius_m, axis=1) - 1.0))

    return np.array([
        float(pair_values.mean()),
        float(pair_values.std()),
        float(nearest.mean()),
        float(-nearest.std(axis=1).mean()),   # negated: higher = more rigid
        float(speed.mean()),
        speed_correlation,
        heading_alignment,
        bearing_spread,
        float(distance_to_asset.min()),
        dominance,
        degree,
    ])


def feature_matrix(observed: np.ndarray, valid: np.ndarray, dt: float,
                   protected_radius_m: float, edge_radius_m: float) -> np.ndarray:
    """Features for a stack of scenarios -> (N, 11)."""
    return np.stack([
        swarm_features(observed[i], valid[i], dt, protected_radius_m, edge_radius_m)
        for i in range(len(observed))
    ])
