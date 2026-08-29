#!/usr/bin/env python3
"""Generate a labelled synthetic trajectory dataset (Phase 5).

# ⚠️ SIMULATION DATA -- not field validated
# ⚠️ Intent classes are AUTHORED ARCHETYPES, not observed behaviour

Writes `data/sim/trajectories/` with the arrays and a manifest recording the
scenario, kinematic limits, observation model and seed. Every flight is
verified against the kinematic envelope before it is written; a physically
impossible track raises rather than becoming training data.

Usage:
    python scripts/generate_trajectories.py
    python scripts/generate_trajectories.py --n-per-class 500 --duration-s 180
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_config  # noqa: E402
from src.sim.generate import ARCHETYPE_CAVEAT, generate_dataset, save_dataset  # noqa: E402
from src.sim.kinematics import KinematicLimits  # noqa: E402
from src.sim.observation import ObservationModel  # noqa: E402
from src.sim.patterns import INTENT_CLASSES, SIMULATION_NOTICE  # noqa: E402
from src.sim.scenario import Scenario  # noqa: E402


def main() -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-per-class", type=int, default=int(cfg.sim.n_per_class))
    parser.add_argument("--duration-s", type=float, default=float(cfg.sim.duration_s))
    parser.add_argument("--sample-rate-hz", type=float,
                        default=float(cfg.bice.sample_rate_hz))
    parser.add_argument("--protected-radius-m", type=float,
                        default=float(cfg.sim.protected_radius_m))
    parser.add_argument("--approach-radius-m", type=float,
                        default=float(cfg.sim.approach_radius_m))
    parser.add_argument("--wind-mps", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    parser.add_argument("--position-noise-m", type=float,
                        default=float(cfg.sim.position_noise_m))
    parser.add_argument("--dropout-rate", type=float,
                        default=float(cfg.sim.dropout_rate))
    parser.add_argument("--variability", type=float,
                        default=float(cfg.sim.variability),
                        help="per-flight behavioural spread. 0.0 gives the "
                             "degenerate fixed-parameter generator, whose "
                             "classes a trivial baseline separates perfectly")
    parser.add_argument("--drift-lateral", type=float,
                        default=float(cfg.sim.drift_lateral_mps2))
    parser.add_argument("--drift-vertical", type=float,
                        default=float(cfg.sim.drift_vertical_mps2))
    parser.add_argument("--seed", type=int, default=int(cfg.sim.seed))
    parser.add_argument("--out", default=str(cfg.sim.out_dir))
    args = parser.parse_args()

    scenario = Scenario(
        protected_radius_m=args.protected_radius_m,
        approach_radius_m=args.approach_radius_m,
        duration_s=args.duration_s,
        sample_rate_hz=args.sample_rate_hz,
        wind_mps=tuple(args.wind_mps),
    )
    limits = KinematicLimits()
    observation = ObservationModel(position_noise_m=args.position_noise_m,
                                   dropout_rate=args.dropout_rate)

    print(f"*** {SIMULATION_NOTICE} ***")
    print(f"classes    : {INTENT_CLASSES}")
    print(f"scenario   : {scenario.duration_s}s @ {scenario.sample_rate_hz} Hz "
          f"= {scenario.n_steps} steps; protected r={scenario.protected_radius_m} m")
    print(f"variability: {args.variability}")
    print(f"generating : {args.n_per_class} per class "
          f"= {args.n_per_class * len(INTENT_CLASSES)} flights")

    started = time.perf_counter()
    trajectories = generate_dataset(args.n_per_class, scenario, limits,
                                    observation, seed=args.seed,
                                    variability=args.variability,
                                    drift_lateral=args.drift_lateral,
                                    drift_vertical=args.drift_vertical)
    elapsed = time.perf_counter() - started
    out = save_dataset(trajectories, args.out, scenario, limits, observation,
                       seed=args.seed, variability=args.variability,
                       drift_lateral=args.drift_lateral,
                       drift_vertical=args.drift_vertical)

    print(f"\ngenerated {len(trajectories)} flights in {elapsed:.1f}s "
          f"({elapsed / len(trajectories) * 1000:.1f} ms each)")
    print(f"-> {out}")
    print(f"\n{ARCHETYPE_CAVEAT}")
    print("\nRun scripts/trajectory_separability.py next: it measures how much "
          "of this is trivially separable BEFORE any model is trained on it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
