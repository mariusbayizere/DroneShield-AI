#!/usr/bin/env python3
"""Cut the DroneRF CSVs into fixed-length windows on disk.

The raw download is >40 GB of CSV text across 454 files (227 segments x 2
receiver halves). Parsing that repeatedly during training would dominate
runtime, so this runs once: read each segment's L/H pair, cut it into
`rf.dataset.windows_per_segment` standardized windows, and write a per-segment
`.npy` shard plus a `manifest.json`.

Memory stays near one segment half (~4 MB as float32 for the real 1e6-sample
files) — nothing loads the dataset as a whole.

The shards are task-agnostic: they store raw windows and the BUI, so switching
between the binary / drone_type / flight_mode tasks needs no re-preparation.

Usage:
    python scripts/prepare_dronerf.py
    python scripts/prepare_dronerf.py --raw-dir data/raw/dronerf_synthetic \
        --out data/processed/dronerf_synthetic --windows-per-segment 3
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_config  # noqa: E402
from src.rf.dataset import (  # noqa: E402
    discover_segments,
    extract_windows,
    find_unpaired,
    read_part,
    write_manifest,
)
from src.rf.labels import decode_bui  # noqa: E402
from src.rf.preprocess import window_samples_for  # noqa: E402


def main() -> int:
    cfg = load_config()
    ds_cfg = cfg.rf.dataset
    stft_cfg = cfg.rf.stft

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default=ds_cfg.raw_dir)
    parser.add_argument("--out", default=ds_cfg.processed_dir)
    parser.add_argument("--windows-per-segment", type=int, default=ds_cfg.windows_per_segment)
    parser.add_argument(
        "--window-samples",
        type=int,
        default=None,
        help="raw samples per window (default: derived from rf.stft)",
    )
    parser.add_argument("--limit", type=int, default=None, help="only process N segments")
    parser.add_argument("--overwrite", action="store_true", help="re-write existing shards")
    args = parser.parse_args()

    window_samples = args.window_samples or int(
        stft_cfg.window_samples
        if "window_samples" in stft_cfg
        else window_samples_for(stft_cfg.n_fft, stft_cfg.hop_length, stft_cfg.frames)
    )

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    segments = discover_segments(raw_dir)
    unpaired = find_unpaired(raw_dir)
    if unpaired:
        print(f"WARNING: skipping {len(unpaired)} CSV file(s) with no L/H partner:")
        for path in unpaired[:5]:
            print(f"  {path.name}")
        if len(unpaired) > 5:
            print(f"  ... and {len(unpaired) - 5} more")
    if not segments:
        print(f"ERROR: no DroneRF L/H CSV pairs found under {raw_dir}")
        print("Expected filenames like 00000L1.csv / 00000H1.csv -- see docs/phase1_rf.md")
        return 1
    if args.limit:
        segments = segments[: args.limit]

    print(f"Found {len(segments)} paired segments in {raw_dir}")
    print(f"Window: {window_samples} samples, up to {args.windows_per_segment} per segment")

    entries = []
    started = time.perf_counter()
    for i, ref in enumerate(segments, start=1):
        try:
            decode_bui(ref.bui)  # fail early on an unexpected BUI code
        except ValueError as exc:
            print(f"  SKIP {ref.segment_id}: {exc}")
            continue

        shard_name = f"{ref.segment_id}.npy"
        shard_path = out_dir / shard_name
        if shard_path.exists() and not args.overwrite:
            n_windows = int(np.load(shard_path, mmap_mode="r").shape[0])
        else:
            low = read_part(ref.low_path)
            high = read_part(ref.high_path)
            windows = extract_windows(low, high, window_samples, args.windows_per_segment)
            if windows.shape[0] == 0:
                print(
                    f"  SKIP {ref.segment_id}: only {min(low.size, high.size)} samples, "
                    f"need {window_samples}"
                )
                continue
            np.save(shard_path, windows)
            n_windows = int(windows.shape[0])
            del low, high, windows

        entries.append(
            {
                "segment_id": ref.segment_id,
                "bui": ref.bui,
                "index": ref.index,
                "shard": shard_name,
                "n_windows": n_windows,
            }
        )
        if i % 20 == 0 or i == len(segments):
            elapsed = time.perf_counter() - started
            print(f"  [{i}/{len(segments)}] {elapsed:6.1f}s elapsed")

    if not entries:
        print("ERROR: no segments produced any windows")
        return 1

    total_windows = sum(e["n_windows"] for e in entries)
    manifest_path = write_manifest(
        out_dir,
        {
            "source_raw_dir": str(raw_dir.resolve()),
            "window_samples": window_samples,
            "windows_per_segment": args.windows_per_segment,
            "n_segments": len(entries),
            "n_windows": total_windows,
            "stft": dict(stft_cfg.to_dict()),
            "sample_rate_hz": cfg.rf.sample_rate_hz,
            "segments": entries,
        },
    )

    by_bui: dict[str, int] = {}
    for entry in entries:
        by_bui[entry["bui"]] = by_bui.get(entry["bui"], 0) + 1
    print(f"\nWrote {len(entries)} shards / {total_windows} windows -> {manifest_path}")
    print("Segments per BUI:")
    for bui in sorted(by_bui):
        info = decode_bui(bui)
        name = "background" if not info.drone_present else f"{info.model} {info.mode_name}"
        print(f"  {bui}  {name:24s} {by_bui[bui]:4d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
