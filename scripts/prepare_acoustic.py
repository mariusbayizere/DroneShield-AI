#!/usr/bin/env python3
"""Cut one fixed-length window from every fetched DADS clip.

Run `scripts/fetch_dads.py` first.

One window per clip, not as many as each clip allows: no-drone clips average
7.25 s and drone clips 0.60 s, so "all available windows" would hand the
model ~14 windows per no-drone clip against 1 per drone clip, and clip
duration -- not acoustic content -- would set the class balance.

Clips shorter than the window are dropped and counted per class in the
manifest. Padding was rejected: a zero-padded tail is a visible artifact in
the spectrogram, which puts duration straight back into the features.

Usage:
    python scripts/prepare_acoustic.py
    python scripts/prepare_acoustic.py --raw-dir data/raw/dads --out data/processed/dads
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.acoustic.dataset import prepare_windows  # noqa: E402
from src.common.config import load_config  # noqa: E402


def main() -> int:
    cfg = load_config().acoustic
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default=cfg.dataset.raw_dir)
    parser.add_argument("--out", default=cfg.dataset.processed_dir)
    parser.add_argument("--window-samples", type=int, default=cfg.log_mel.window_samples)
    args = parser.parse_args()

    seconds = args.window_samples / cfg.sample_rate_hz
    print(f"Window: {args.window_samples} samples ({seconds:.3f} s at {cfg.sample_rate_hz} Hz)")
    started = time.perf_counter()
    manifest = prepare_windows(args.raw_dir, args.out, args.window_samples)
    print(f"\nPrepared {manifest['n_windows']} windows in {time.perf_counter()-started:.1f}s")
    print(f"  kept   : {manifest['kept_per_class']}")
    print(f"  dropped (shorter than window): {manifest['dropped_short_per_class'] or 'none'}")
    print(f"  groups : {len(set(manifest['group_ids']))}")
    print(f"  -> {Path(args.out) / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
