#!/usr/bin/env python3
"""Unpack DUT Anti-UAV and convert it to the YOLO layout ultralytics expects.

Run `scripts/fetch_dut_antiuav.py` first.

Produces:

    data/processed/dut_antiuav/
      images/{train,val,test}/NNNNN.jpg
      labels/{train,val,test}/NNNNN.txt
      data.yaml

and a `manifest.json` recording per-split image and box counts, every
conversion warning, and any image whose annotation could not be used --
dropping is a sampling decision and has to be visible, not silent.

Usage:
    python scripts/prepare_dut.py
    python scripts/prepare_dut.py --splits val
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.visual.convert import CLASSES, copy_verified, parse_voc, write_label  # noqa: E402


def unpack(zip_path: Path, work_dir: Path, split: str) -> Path:
    """Extract a split archive once; reuse it if already unpacked."""
    target = work_dir / split
    marker = target / ".unpacked"
    if marker.exists():
        print(f"  {split}: already unpacked", flush=True)
        return target
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(target)
    marker.touch()
    return target


def find_pairs(root: Path) -> list[tuple[Path, Path]]:
    """Match `img/NNNNN.jpg` to `xml/NNNNN.xml`, whatever the nesting depth."""
    images = {p.stem: p for p in root.rglob("img/*.jpg")}
    annotations = {p.stem: p for p in root.rglob("xml/*.xml")}
    common = sorted(set(images) & set(annotations))
    return [(images[k], annotations[k]) for k in common]


def convert_split(pairs, out_dir: Path, split: str) -> dict:
    image_dir = out_dir / "images" / split
    label_dir = out_dir / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    # A `.partial` left behind by an interrupted copy is dead weight: the
    # rename never happened, so nothing references it.
    stale = [p for p in image_dir.glob("*.partial")]
    for path in stale:
        path.unlink()

    warnings: Counter = Counter()
    failures: list[str] = []
    copies: Counter = Counter()
    n_boxes = 0
    n_images = 0
    n_empty = 0

    for image_path, xml_path in pairs:
        try:
            _, _, boxes, notes = parse_voc(xml_path)
        except Exception as exc:  # a malformed annotation must not be silent
            failures.append(f"{xml_path.name}: {type(exc).__name__}: {exc}")
            continue
        for note in notes:
            warnings[note] += 1
        copies[copy_verified(image_path, image_dir / image_path.name)] += 1
        write_label(label_dir / f"{image_path.stem}.txt", boxes)
        n_images += 1
        n_boxes += len(boxes)
        n_empty += int(not boxes)

    return {
        "split": split,
        "images": n_images,
        "boxes": n_boxes,
        "images_without_boxes": n_empty,
        "warnings": dict(warnings),
        "failures": failures,
        # "repaired" is the interesting one: it counts destination images that
        # were the wrong size, i.e. truncated by an earlier interrupted run.
        "images_copied": copies["copied"],
        "images_repaired": copies["repaired"],
        "images_reused": copies["reused"],
        "stale_partials_removed": len(stale),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default="data/raw/dut_antiuav")
    parser.add_argument("--out", default="data/processed/dut_antiuav")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = parser.parse_args()

    raw_dir, out_dir = Path(args.raw_dir), Path(args.out)
    work_dir = raw_dir / "unpacked"
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    started = time.perf_counter()
    for split in args.splits:
        zip_path = raw_dir / f"{split}.zip"
        if not zip_path.exists():
            print(f"  {split}: {zip_path} missing, skipping", flush=True)
            continue
        print(f"[{time.strftime('%T')}] {split}: unpacking", flush=True)
        root = unpack(zip_path, work_dir, split)
        pairs = find_pairs(root)
        print(f"  {split}: {len(pairs)} image/annotation pairs", flush=True)
        summary = convert_split(pairs, out_dir, split)
        summaries.append(summary)
        print(f"  {split}: {summary['images']} images, {summary['boxes']} boxes, "
              f"{summary['images_without_boxes']} with no box, "
              f"{len(summary['failures'])} failed", flush=True)
        print(f"  {split}: copied {summary['images_copied']}, "
              f"reused {summary['images_reused']}, "
              f"REPAIRED {summary['images_repaired']} "
              f"(wrong size on disk), stale .partial removed "
              f"{summary['stale_partials_removed']}", flush=True)
        if summary["warnings"]:
            print(f"  {split}: warnings {summary['warnings']}", flush=True)

    if not summaries:
        print("ERROR: no splits converted -- run scripts/fetch_dut_antiuav.py first")
        return 1

    present = [s["split"] for s in summaries]
    data_yaml = out_dir / "data.yaml"
    lines = [
        "# DUT Anti-UAV, converted from Pascal VOC by scripts/prepare_dut.py",
        f"path: {out_dir.resolve()}",
    ]
    for split in ("train", "val", "test"):
        if split in present:
            lines.append(f"{split}: images/{split}")
    lines += ["names:"] + [f"  {i}: {name}" for i, name in enumerate(CLASSES)]
    data_yaml.write_text("\n".join(lines) + "\n")

    manifest = {
        "source": "DUT Anti-UAV (github.com/wangdongdut/DUT-Anti-UAV), MIT licence",
        "annotation_format_in": "Pascal VOC XML",
        "annotation_format_out": "YOLO (class cx cy w h, normalized)",
        "classes": CLASSES,
        "splits": summaries,
        "total_images": sum(s["images"] for s in summaries),
        "total_boxes": sum(s["boxes"] for s in summaries),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nConverted {manifest['total_images']} images / {manifest['total_boxes']} boxes "
          f"in {time.perf_counter()-started:.0f}s")
    print(f"  -> {data_yaml}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
