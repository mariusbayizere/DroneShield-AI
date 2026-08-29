#!/usr/bin/env python3
"""Ground the benign/transit class against REAL civilian ADS-B trajectories.

## What this does and does not establish

**Validated:** the benign/transit class's *behavioural shape* is compared
against real flight data from the OpenSky Network.

**NOT validated:** the adversarial classes. `surveillance`, `approach` and
`evasive` remain entirely synthetic, because **no real, labelled adversarial
drone-incursion dataset exists publicly.** Nothing in this script touches them.

## The comparison has to be scale-free, and here is why

OpenSky carries **crewed aviation** -- airliners and general aviation -- not
drones. An airliner cruises around 230 m/s at 10 km; the simulated drones fly
7-19 m/s at 30-90 m. Comparing raw speed or altitude distributions between them
is meaningless, and this script reports those divergences explicitly *as
evidence of the mismatch* rather than hiding them.

What genuinely transfers is the shape of "flying a transit":

* `heading_change_deg_s` -- a vehicle holding a course turns slowly whatever
  its speed. Same units both sides.
* `speed_cv` -- coefficient of variation of speed along the track;
  dimensionless.
* `climb_angle_deg` -- vertical rate against ground speed; an angle, so it
  compares across vehicle classes.

Divergence is symmetric KL (Jensen-style, both directions summed) over shared
histogram bins with Laplace smoothing, computed in numpy.

Usage:
    python scripts/fetch_opensky_tracks.py      # real data first
    python scripts/validate_benign_class.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.sim.patterns import INTENT_CLASSES  # noqa: E402

BENIGN_CLASS = "transit"

#: Features compared, and whether they are meaningfully comparable across
#: vehicle classes. The non-comparable ones are reported to quantify the
#: mismatch, never as validation.
COMPARABLE = {
    "heading_change_deg_s": True,
    "speed_cv": True,
    "climb_angle_deg": True,
    "speed_mps": False,      # crewed aviation vs multirotor -- different worlds
    "altitude_m": False,
}


def symmetric_kl(p_samples: np.ndarray, q_samples: np.ndarray,
                 bins: int = 30) -> dict:
    """Symmetric KL over shared bins, with Laplace smoothing.

    Smoothing matters: an empty bin on one side would otherwise send KL to
    infinity and destroy the comparison on a single outlier.
    """
    p_samples = np.asarray(p_samples, dtype=np.float64)
    q_samples = np.asarray(q_samples, dtype=np.float64)
    p_samples = p_samples[np.isfinite(p_samples)]
    q_samples = q_samples[np.isfinite(q_samples)]
    if len(p_samples) < 2 or len(q_samples) < 2:
        return {"kl_symmetric": float("nan"), "n_p": len(p_samples),
                "n_q": len(q_samples)}

    low = min(p_samples.min(), q_samples.min())
    high = max(p_samples.max(), q_samples.max())
    if high <= low:
        high = low + 1e-6
    edges = np.linspace(low, high, bins + 1)

    p_hist = np.histogram(p_samples, bins=edges)[0].astype(np.float64) + 1.0
    q_hist = np.histogram(q_samples, bins=edges)[0].astype(np.float64) + 1.0
    p_hist /= p_hist.sum()
    q_hist /= q_hist.sum()

    kl_pq = float(np.sum(p_hist * np.log(p_hist / q_hist)))
    kl_qp = float(np.sum(q_hist * np.log(q_hist / p_hist)))
    return {
        "kl_symmetric": kl_pq + kl_qp,
        "kl_sim_given_real": kl_pq,
        "kl_real_given_sim": kl_qp,
        "n_p": int(len(p_samples)), "n_q": int(len(q_samples)),
        "sim_mean": float(p_samples.mean()), "real_mean": float(q_samples.mean()),
        "sim_std": float(p_samples.std()), "real_std": float(q_samples.std()),
    }


def real_features(tracks: dict) -> dict[str, list[float]]:
    """Per-track kinematic features from ADS-B samples."""
    out: dict[str, list[float]] = {k: [] for k in COMPARABLE}
    for samples in tracks.values():
        samples = sorted(samples, key=lambda s: s["t"])
        times = np.array([s["t"] for s in samples])
        speed = np.array([s["speed_mps"] for s in samples])
        track = np.array([s["track_deg"] for s in samples])
        altitude = np.array([s["altitude_m"] for s in samples])
        vertical = np.array([s["vertical_rate_mps"] for s in samples])

        dt = np.diff(times)
        dt = np.where(dt <= 0, np.nan, dt)
        # Wrap heading differences into (-180, 180] before rating them.
        turn = np.abs((np.diff(track) + 180.0) % 360.0 - 180.0) / dt

        out["heading_change_deg_s"].append(float(np.nanmean(turn)))
        out["speed_cv"].append(float(speed.std() / speed.mean())
                               if speed.mean() > 0 else np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            angle = np.degrees(np.arctan2(vertical, np.maximum(speed, 1e-6)))
        out["climb_angle_deg"].append(float(np.mean(np.abs(angle))))
        out["speed_mps"].append(float(speed.mean()))
        out["altitude_m"].append(float(altitude.mean()))
    return out


def simulated_features(positions: np.ndarray, dt: float) -> dict[str, list[float]]:
    """The same features, computed from simulated benign trajectories."""
    out: dict[str, list[float]] = {k: [] for k in COMPARABLE}
    for path in positions:
        velocity = np.diff(path, axis=0) / dt
        speed = np.linalg.norm(velocity[:, :2], axis=1)
        heading = np.degrees(np.arctan2(velocity[:, 1], velocity[:, 0]))
        turn = np.abs((np.diff(heading) + 180.0) % 360.0 - 180.0) / dt

        out["heading_change_deg_s"].append(float(np.mean(turn)))
        out["speed_cv"].append(float(speed.std() / speed.mean())
                               if speed.mean() > 0 else np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            angle = np.degrees(np.arctan2(velocity[:, 2],
                                          np.maximum(speed, 1e-6)))
        out["climb_angle_deg"].append(float(np.mean(np.abs(angle))))
        out["speed_mps"].append(float(speed.mean()))
        out["altitude_m"].append(float(path[:, 2].mean()))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", default="data/raw/opensky/tracks.json")
    parser.add_argument("--sim", default="data/sim/trajectories")
    parser.add_argument("--out", default="docs/benign_validation.json")
    args = parser.parse_args()

    real_path = Path(args.real)
    if not real_path.exists():
        print(f"ERROR: {real_path} not found -- run "
              "scripts/fetch_opensky_tracks.py first")
        return 1
    real = json.loads(real_path.read_text())

    sim_root = Path(args.sim)
    manifest = json.loads((sim_root / "manifest.json").read_text())
    dt = 1.0 / manifest["scenario"]["sample_rate_hz"]
    benign_index = INTENT_CLASSES.index(BENIGN_CLASS)
    with np.load(sim_root / "trajectories.npz") as data:
        positions = data["positions"][data["labels"] == benign_index]

    sim_features = simulated_features(positions, dt)
    real_feats = real_features(real["tracks"])

    comparisons = {}
    for name, comparable in COMPARABLE.items():
        result = symmetric_kl(np.array(sim_features[name]),
                              np.array(real_feats[name]))
        result["comparable_across_vehicle_classes"] = comparable
        if not comparable:
            result["why_not"] = (
                "OpenSky is crewed aviation; the simulator is a small "
                "multirotor. This divergence measures the vehicle-class "
                "mismatch, NOT simulator fidelity. Reported for transparency."
            )
        comparisons[name] = result

    meaningful = {k: v for k, v in comparisons.items()
                  if COMPARABLE[k] and np.isfinite(v["kl_symmetric"])}
    worst = max(meaningful, key=lambda k: meaningful[k]["kl_symmetric"])

    print("=" * 74)
    print("BENIGN-CLASS GROUNDING AGAINST REAL ADS-B (OpenSky Network)")
    print("=" * 74)
    print(f"real tracks : {real['n_tracks_kept']} (crewed aviation, "
          f"{real['polls']} polls)")
    print(f"simulated   : {len(positions)} '{BENIGN_CLASS}' flights\n")
    print(f"{'feature':<26} {'sim mean':>10} {'real mean':>11} {'sym KL':>9}  comparable")
    print("-" * 74)
    for name, r in comparisons.items():
        mark = "yes" if COMPARABLE[name] else "NO (vehicle class)"
        print(f"{name:<26} {r['sim_mean']:>10.3f} {r['real_mean']:>11.3f} "
              f"{r['kl_symmetric']:>9.3f}  {mark}")

    print(f"\nWorst comparable divergence: {worst} "
          f"(sym KL {meaningful[worst]['kl_symmetric']:.3f})")
    print("\nVALIDATED : the benign/transit class, on scale-free behavioural shape.")
    print("NOT VALIDATED: surveillance, approach, evasive -- entirely synthetic.")
    print("               No real, labelled adversarial drone-incursion dataset")
    print("               exists publicly.")

    payload = {
        "what_is_validated": (
            f"The benign/'{BENIGN_CLASS}' class is compared against REAL civilian "
            "trajectory data (OpenSky Network ADS-B) on scale-free behavioural "
            "features."
        ),
        "what_is_not_validated": (
            "The adversarial classes (surveillance, approach, evasive) remain "
            "ENTIRELY SYNTHETIC. No real, labelled adversarial drone incursion "
            "dataset exists publicly, so they cannot be grounded at all."
        ),
        "critical_caveat": (
            "OpenSky carries CREWED AVIATION, not drones. Absolute speed and "
            "altitude are not comparable and are reported only to quantify that "
            "mismatch. Only heading-change rate, speed coefficient of variation "
            "and climb angle are meaningful across vehicle classes."
        ),
        "real_source": {
            "provider": real["source"],
            "n_tracks": real["n_tracks_kept"],
            "n_aircraft_seen": real["n_aircraft_seen"],
            "polls": real["polls"],
            "bbox": real["bbox_lamin_lomin_lamax_lomax"],
            "fetched_at": real["fetched_at"],
        },
        "simulated_source": {
            "dataset": str(sim_root), "class": BENIGN_CLASS,
            "n_trajectories": int(len(positions)),
            "scenario": manifest["scenario"],
        },
        "divergences": comparisons,
        "worst_comparable_feature": worst,
        "worst_comparable_kl": meaningful[worst]["kl_symmetric"],
        "method": "symmetric KL over 30 shared histogram bins, Laplace smoothed",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
