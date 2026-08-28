#!/usr/bin/env python3
"""Download the DUT Anti-UAV detection dataset from Google Drive.

DUT Anti-UAV (github.com/wangdongdut/DUT-Anti-UAV, MIT licence): 10,000
ground-level images containing drones, with 10,109 annotated drone positions,
35+ drone models, resolutions from 240x160 to 5616x3744, across day/night/
dawn/dusk and varied weather.

This is the on-task dataset for Layer 3. VisDrone2021-DET -- also named in
the project rules -- is images captured *from* a drone with boxes on
pedestrians and cars; a model trained on it detects ground objects from an
aerial view, which cannot contribute to the same drone-presence decision the
RF and acoustic layers feed. See docs/phase3_visual.md.

Google Drive serves files this large behind a virus-scan interstitial rather
than the bytes. This resolves it the way a browser does: fetch the page, read
the confirm token and uuid out of the form, and re-request. No account, no
extra dependency.

Usage:
    python scripts/fetch_dut_antiuav.py
    python scripts/fetch_dut_antiuav.py --splits val --out data/raw/dut_antiuav
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

DRIVE_IDS = {
    "train": "1RVsSGPUKTdmoyoPTBTWwroyulLek1eTj",
    "val": "1333uEQfGuqTKslRkkeLSCxylh6AQ0X6n",
    "test": "1L1zeW1EMDLlXHClSDcCjl3rs_A6sVai0",
}
BASE = "https://drive.usercontent.google.com/download"


def curl(args: list[str], timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(["curl", "-sL", "--max-time", str(timeout), *args],
                          capture_output=True, text=False)


def confirmed_url(file_id: str) -> tuple[str, int]:
    """Resolve the interstitial to a direct URL, and report the byte size."""
    page = curl([f"{BASE}?id={file_id}&export=download"]).stdout.decode("utf-8", "replace")
    uuid = re.search(r'name="uuid"\s+value="([^"]+)"', page)
    if not uuid:
        # Small files are served directly, with no interstitial.
        return f"{BASE}?id={file_id}&export=download", -1
    url = f"{BASE}?id={file_id}&export=download&confirm=t&uuid={uuid.group(1)}"
    headers = curl(["-I", url]).stdout.decode("utf-8", "replace")
    size = re.findall(r"(?im)^content-length:\s*(\d+)", headers)
    return url, int(size[-1]) if size else -1


def download(split: str, out_dir: Path, retries: int = 5) -> Path:
    """Fetch one split, resuming a partial file rather than restarting it."""
    target = out_dir / f"{split}.zip"
    url, size = confirmed_url(DRIVE_IDS[split])
    if size > 0:
        print(f"  {split}: {size:,} bytes ({size/1e6:.0f} MB)", flush=True)

    for attempt in range(retries):
        have = target.stat().st_size if target.exists() else 0
        if size > 0 and have == size:
            print(f"  {split}: already complete", flush=True)
            return target
        if have:
            print(f"  {split}: resuming at {have/1e6:.0f} MB", flush=True)
        # -C - resumes; this link drops connections often enough that
        # restarting a 745 MB download on every reset would never finish.
        result = subprocess.run(
            ["curl", "-sL", "--max-time", "7200", "-C", "-", "-o", str(target), url]
        )
        have = target.stat().st_size if target.exists() else 0
        if size <= 0 or have == size:
            return target
        print(f"  {split}: got {have/1e6:.0f}/{size/1e6:.0f} MB "
              f"(curl rc={result.returncode}), retrying", flush=True)
        time.sleep(5 * (attempt + 1))

    raise RuntimeError(f"{split}: incomplete after {retries} attempts")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", default=["val", "test", "train"],
                        choices=list(DRIVE_IDS))
    parser.add_argument("--out", default="data/raw/dut_antiuav")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    # Smallest first, so a problem surfaces in minutes rather than an hour.
    for split in args.splits:
        print(f"[{time.strftime('%T')}] {split}", flush=True)
        path = download(split, out_dir)
        print(f"  -> {path} ({path.stat().st_size/1e6:.0f} MB, "
              f"{time.perf_counter()-started:.0f}s elapsed)", flush=True)
    print(f"\nDone in {time.perf_counter()-started:.0f}s -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
