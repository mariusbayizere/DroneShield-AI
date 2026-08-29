#!/usr/bin/env python3
"""Generate labelled multi-drone swarm scenarios (Phase 7).

# ⚠️ SIMULATION DATA -- not field validated
# ⚠️ Coordination classes are AUTHORED ARCHETYPES (project rule 2)

Every drone is verified against the kinematic envelope before the scenario is
written; a physically impossible track raises rather than becoming training
data.

Usage:
    python scripts/generate_swarms.py
    python scripts/generate_swarms.py --n-per-class 250 --n-drones 5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_config  # noqa: E402
from src.gnnsim.swarm import (  # noqa: E402
    ARCHETYPE_CAVEAT,
    SIMULATION_NOTICE,
    SWARM_CLASSES,
    SwarmConfig,
    simulate_swarm,
)
from src.sim.kinematics import KinematicLimits  # noqa: E402
from src.sim.observation import ObservationModel  # noqa: E402
from src.sim.scenario import Scenario  # noqa: E402


def main() -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-per-class", type=int, default=250)
    parser.add_argument("--n-drones", type=int, default=5)
    parser.add_argument("--duration-s", type=float,
                        default=float(cfg.gnnsim.temporal_window_s))
    parser.add_argument("--protected-radius-m", type=float, default=200.0)
    parser.add_argument("--approach-radius-m", type=float, default=800.0)
    parser.add_argument("--jitter-m", type=float, default=25.0)
    parser.add_argument("--formation-spacing-m", type=float, default=80.0)
    parser.add_argument("--position-noise-m", type=float, default=2.0)
    parser.add_argument("--dropout-rate", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="data/sim/swarms/train")
    args = parser.parse_args()

    scenario = Scenario(protected_radius_m=args.protected_radius_m,
                        approach_radius_m=args.approach_radius_m,
                        duration_s=args.duration_s, sample_rate_hz=10.0)
    limits = KinematicLimits()
    observation = ObservationModel(position_noise_m=args.position_noise_m,
                                   dropout_rate=args.dropout_rate)
    config = SwarmConfig(n_drones=args.n_drones, jitter_m=args.jitter_m,
                         formation_spacing_m=args.formation_spacing_m)

    print(f"*** {SIMULATION_NOTICE} ***")
    print(f"classes  : {SWARM_CLASSES}")
    print(f"scenario : {args.n_drones} drones, {scenario.duration_s:.0f}s @ "
          f"{scenario.sample_rate_hz:.0f} Hz = {scenario.n_steps} steps")
    print(f"jitter   : {args.jitter_m} m   noise: {args.position_noise_m} m")
    print(f"generating {args.n_per_class} per class = "
          f"{args.n_per_class * len(SWARM_CLASSES)} scenarios", flush=True)

    started = time.perf_counter()
    scenarios = []
    for class_index, coordination in enumerate(SWARM_CLASSES):
        for k in range(args.n_per_class):
            seed = args.seed * 1_000_003 + class_index * 10_007 + k
            scenarios.append(simulate_swarm(coordination, scenario, limits,
                                            observation, config, seed))
        print(f"  {coordination}: done "
              f"({time.perf_counter() - started:.0f}s)", flush=True)
    elapsed = time.perf_counter() - started

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "swarms.npz",
        positions=np.stack([s["positions"] for s in scenarios]).astype(np.float32),
        observed=np.stack([s["observed"] for s in scenarios]).astype(np.float32),
        valid=np.stack([s["valid"] for s in scenarios]),
        labels=np.array([s["coordination_index"] for s in scenarios], dtype=np.int64),
    )
    (out / "manifest.json").write_text(json.dumps({
        "validation_status": SIMULATION_NOTICE,
        "archetype_caveat": ARCHETYPE_CAVEAT,
        "classes": SWARM_CLASSES,
        "n_scenarios": len(scenarios),
        "n_per_class": args.n_per_class,
        "n_drones": args.n_drones,
        "seed": args.seed,
        "scenario": scenario.to_dict(),
        "swarm_config": {
            "n_drones": config.n_drones,
            "formation_spacing_m": config.formation_spacing_m,
            "encircle_radius_scale": config.encircle_radius_scale,
            "jitter_m": config.jitter_m,
            "leader_speed_mps": config.leader_speed_mps,
        },
        "observation_model": observation.to_dict(),
        "edge_radius_m": float(cfg.gnnsim.edge_radius_m),
        "wall_clock_s": round(elapsed, 1),
    }, indent=2))

    print(f"\ngenerated {len(scenarios)} scenarios in {elapsed:.0f}s "
          f"({elapsed / len(scenarios) * 1000:.0f} ms each)")
    print(f"-> {out}")
    print(f"\n{ARCHETYPE_CAVEAT}")
    print("\nRun scripts/swarm_separability.py next -- it measures how much is "
          "trivially separable BEFORE any graph network is trained.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
