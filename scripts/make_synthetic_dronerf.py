#!/usr/bin/env python3
"""Generate SYNTHETIC DroneRF-format CSVs for pipeline smoke tests.

This exists so the Phase 1 pipeline (prepare -> train -> eval -> benchmark)
can be run end to end without the real 40 GB download, and so CI-style tests
have a fixture. It writes files with the real naming convention
(``{BUI}{L|H}{index}.csv``) containing fabricated signals.

**Nothing produced by this script is real data.** Accuracy measured on it is
meaningless — it only proves the code path works. Real reported numbers must
come from the actual DroneRF download; see `docs/phase1_rf.md`.

Usage:
    python scripts/make_synthetic_dronerf.py --out data/raw/dronerf_synthetic
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# BUIs matching the ten classes the public DroneRF release is reported to
# contain: background, four Bebop modes, four AR modes, one Phantom mode.
DEFAULT_BUIS = [
    "00000",
    "10000",
    "10001",
    "10010",
    "10011",
    "10100",
    "10101",
    "10110",
    "10111",
    "11000",
]

VALUES_PER_ROW = 1000


def synth_half(bui: str, segment_index: int, half: str, n_samples: int, seed: int) -> np.ndarray:
    """Fabricate one segment half with a crude, BUI-dependent signature."""
    rng = np.random.default_rng(abs(hash((bui, segment_index, half, seed))) % (2**32))
    t = np.arange(n_samples, dtype=np.float32)
    signal = rng.normal(0.0, 1.0, size=n_samples).astype(np.float32)

    if bui[0] == "0":  # background RF only: noise, no carriers
        return signal * 40.0

    # Drone present: add a couple of tones whose frequencies depend on the
    # model bits and flight-mode bits, plus a slow amplitude modulation.
    model_bits = int(bui[1:3], 2)
    mode_bits = int(bui[3:5], 2)
    half_offset = 0.05 if half.upper() == "H" else 0.0

    for k, base in enumerate((0.08, 0.19)):
        freq = base + 0.03 * model_bits + 0.011 * mode_bits + half_offset + 0.004 * k
        phase = rng.uniform(0, 2 * np.pi)
        amp = 1.6 - 0.35 * k
        signal += (amp * np.sin(2 * np.pi * freq * t + phase)).astype(np.float32)

    envelope = 1.0 + 0.3 * np.sin(2 * np.pi * (1e-4 * (1 + mode_bits)) * t).astype(np.float32)
    return (signal * envelope * 40.0).astype(np.float32)


def write_csv(path: Path, values: np.ndarray) -> None:
    """Write samples as comma-separated rows, like the published files."""
    n_full = (values.size // VALUES_PER_ROW) * VALUES_PER_ROW
    rows = values[:n_full].reshape(-1, VALUES_PER_ROW)
    with open(path, "w") as f:
        np.savetxt(f, rows, delimiter=",", fmt="%.4f")
        if n_full < values.size:
            f.write(",".join(f"{v:.4f}" for v in values[n_full:]) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/raw/dronerf_synthetic", help="output directory")
    parser.add_argument("--buis", nargs="*", default=DEFAULT_BUIS, help="BUI codes to generate")
    parser.add_argument("--segments-per-bui", type=int, default=3)
    parser.add_argument("--samples", type=int, default=60000, help="samples per segment half")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    for bui in args.buis:
        for index in range(1, args.segments_per_bui + 1):
            for half in ("L", "H"):
                values = synth_half(bui, index, half, args.samples, args.seed)
                write_csv(out_dir / f"{bui}{half}{index}.csv", values)
                written += 1

    print(f"SYNTHETIC DATA (not real DroneRF) -- wrote {written} CSV files to {out_dir}")
    print("Any accuracy measured on this data is meaningless; use it for smoke tests only.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
