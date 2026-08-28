#!/usr/bin/env python3
"""Fetch a balanced subset of the DADS drone-audio dataset over HTTP Range.

Why a subset, and why not a plain download:

* The Hugging Face size endpoint reports 6.81 GB. The real LFS objects are
  ~1.3 GB per shard across 39 shards -- roughly 50 GB. On this machine's
  ~270 KB/s link that is over a day of downloading.
* The corpus is **sorted by label**: all 16,729 no-drone clips occupy shards
  0-3, and every later shard is pure drone. Taking "the first few shards"
  yields a single-class dataset.

Parquet keeps its footer at the end, so `HttpRangeFile` can read a shard's
metadata for ~0.07 MB and then fetch only chosen row groups. Each row group's
label statistics say which class it holds without downloading it, so a
balanced, source-diverse subset costs only the groups actually used.

Groups are spread across as many shards as possible: clips adjacent in the
file are very likely segments of the same source recording, and spreading the
selection is what keeps the subset from being a handful of recordings.

Usage:
    python scripts/fetch_dads.py --groups-per-class 20
    python scripts/fetch_dads.py --groups-per-class 5 --out data/raw/dads_small
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import scipy.io.wavfile as wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.acoustic.hf_range import HttpRangeFile  # noqa: E402

DATASET = "geronimobasso/drone-audio-detection-samples"
N_SHARDS = 39
SHARD_URL = (
    "https://huggingface.co/datasets/{d}/resolve/main/data/train-{s:05d}-of-{n:05d}.parquet"
)


def shard_url(shard: int) -> str:
    return SHARD_URL.format(d=DATASET, s=shard, n=N_SHARDS)


def scan_shard(shard: int) -> tuple[list[dict], float]:
    """Row-group index for one shard, from metadata only (~0.07 MB)."""
    handle = HttpRangeFile(shard_url(shard))
    parquet = pq.ParquetFile(handle)
    meta = parquet.metadata
    label_col = next(
        i for i in range(meta.num_columns) if meta.schema.column(i).path.endswith("label")
    )
    groups = []
    for g in range(meta.num_row_groups):
        column = meta.row_group(g).column(label_col)
        stats = column.statistics
        if stats is None or not stats.has_min_max or stats.min != stats.max:
            continue  # skip mixed/unknown groups: we want unambiguous labels
        groups.append(
            {
                "shard": shard,
                "row_group": g,
                "label": int(stats.min),
                "n_rows": meta.row_group(g).num_rows,
                "bytes": meta.row_group(g).total_byte_size,
            }
        )
    return groups, handle.n_bytes / 1e6


def pick_spread(groups: list[dict], count: int) -> list[dict]:
    """Choose `count` groups spread as evenly as possible across shards."""
    if count >= len(groups):
        return groups
    by_shard: dict[int, list[dict]] = {}
    for g in groups:
        by_shard.setdefault(g["shard"], []).append(g)
    picked, shards = [], sorted(by_shard)
    round_index = 0
    while len(picked) < count:
        progressed = False
        for s in shards:
            if len(picked) >= count:
                break
            bucket = by_shard[s]
            if round_index < len(bucket):
                picked.append(bucket[round_index])
                progressed = True
        if not progressed:
            break
        round_index += 1
    return picked


def fetch_group(entry: dict, out_dir: Path) -> dict:
    """Download one row group and store decoded waveforms as one .npz."""
    name = f"s{entry['shard']:02d}_g{entry['row_group']:03d}"
    path = out_dir / f"{name}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            return {**entry, "file": path.name, "n_clips": len(z["offsets"]) - 1,
                    "cached": True}

    handle = HttpRangeFile(shard_url(entry["shard"]))
    table = pq.ParquetFile(handle).read_row_group(entry["row_group"])
    audio = table.column("audio").to_pylist()
    labels = table.column("label").to_pylist()

    waves, offsets, paths, kept_labels = [], [0], [], []
    for item, label in zip(audio, labels):
        raw = item.get("bytes")
        if not raw:
            continue
        rate, samples = wavfile.read(io.BytesIO(raw))
        samples = np.asarray(samples)
        if samples.ndim > 1:  # collapse any stereo to mono
            samples = samples.mean(axis=1)
        waves.append(samples.astype(np.int16))
        offsets.append(offsets[-1] + samples.size)
        paths.append(item.get("path") or "")
        kept_labels.append(int(label))
        if rate != 16000:  # the release is uniformly 16 kHz; refuse surprises
            raise ValueError(f"unexpected sample rate {rate} in {item.get('path')}")

    np.savez(
        path,
        audio=np.concatenate(waves) if waves else np.zeros(0, np.int16),
        offsets=np.asarray(offsets, np.int64),
        labels=np.asarray(kept_labels, np.int8),
    )
    return {
        **entry,
        "file": path.name,
        "n_clips": len(waves),
        "paths": paths,
        "downloaded_mb": round(handle.n_bytes / 1e6, 2),
        "cached": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups-per-class", type=int, default=20)
    parser.add_argument("--out", default="data/raw/dads")
    parser.add_argument("--scan-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    index_path = out_dir / "row_group_index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
        print(f"row-group index: reusing {index_path} ({len(index)} groups)")
    else:
        print(f"scanning {N_SHARDS} shards (metadata only)...")
        partial = out_dir / "row_group_index.partial.json"
        index = json.loads(partial.read_text()) if partial.exists() else []
        done = {g["shard"] for g in index}
        cost, started = 0.0, time.perf_counter()
        for shard in range(N_SHARDS):
            if shard in done:
                continue
            groups, mb = scan_shard(shard)
            index.extend(groups)
            cost += mb
            # Persist after every shard: a reset mid-scan must not restart it.
            partial.write_text(json.dumps(index))
            print(f"  shard {shard:2d}: {len(groups):3d} usable groups", flush=True)
        index_path.write_text(json.dumps(index, indent=2))
        partial.unlink(missing_ok=True)
        print(f"scanned in {time.perf_counter()-started:.0f}s for {cost:.2f} MB -> {index_path}")

    per_class = {0: [g for g in index if g["label"] == 0],
                 1: [g for g in index if g["label"] == 1]}
    print(f"\navailable groups: class0 {len(per_class[0])}, class1 {len(per_class[1])}")
    for label in (0, 1):
        shards = sorted({g["shard"] for g in per_class[label]})
        print(f"  class {label} spans shards {shards[0]}-{shards[-1]} ({len(shards)} shards)")

    selection = []
    for label in (0, 1):
        chosen = pick_spread(per_class[label], args.groups_per_class)
        selection.extend(chosen)
        rows = sum(g["n_rows"] for g in chosen)
        mb = sum(g["bytes"] for g in chosen) / 1e6
        print(f"  -> class {label}: {len(chosen)} groups, ~{rows} clips, ~{mb:.0f} MB "
              f"across shards {sorted({g['shard'] for g in chosen})}")
    if args.scan_only:
        return 0

    total_mb = sum(g["bytes"] for g in selection) / 1e6
    print(f"\nfetching {len(selection)} row groups (~{total_mb:.0f} MB)...")
    manifest, started = [], time.perf_counter()
    for i, entry in enumerate(selection, 1):
        record = fetch_group(entry, out_dir)
        manifest.append(record)
        tag = "cached" if record.get("cached") else f"{record.get('downloaded_mb', 0):.0f} MB"
        print(f"  [{i}/{len(selection)}] s{entry['shard']:02d} g{entry['row_group']:03d} "
              f"label={entry['label']} clips={record['n_clips']} ({tag}) "
              f"{time.perf_counter()-started:.0f}s elapsed", flush=True)

    summary = {
        "dataset": DATASET,
        "note": "SUBSET of DADS selected by row group; not the full 180,320-clip corpus",
        "groups_per_class": args.groups_per_class,
        "n_groups": len(manifest),
        "n_clips": sum(m["n_clips"] for m in manifest),
        "clips_per_label": {
            str(l): sum(m["n_clips"] for m in manifest if m["label"] == l) for l in (0, 1)
        },
        "groups": manifest,
    }
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {summary['n_clips']} clips {summary['clips_per_label']} -> {out_dir}/manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
