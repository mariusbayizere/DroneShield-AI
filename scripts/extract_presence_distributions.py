#!/usr/bin/env python3
"""Extract each detector's REAL presence-probability distribution on its own
held-out test set, split by true class.

These distributions are the only genuinely empirical input to
`scripts/fusion_monte_carlo.py`. Everything downstream of them is assumption.

Each modality is evaluated on **its own** test split, reconstructed exactly:
RF and acoustic read the segment/group ids stored in their checkpoints, and
visual uses the DUT test split. The three sets are unrelated to one another --
different drones, sites, and clocks -- which is precisely why the events in the
Monte Carlo have to be synthetically paired.

## A gap you must know about before using the output

**DUT Anti-UAV has no drone-free images in its test split** (0 of 2,200), so
there is NO empirical no-drone distribution for the visual modality. The
visual false-positive behaviour cannot be sampled from data; the Monte Carlo
has to assume it, and says so loudly. This is a hard limit of the corpus, not
of this script.

Usage:
    python scripts/extract_presence_distributions.py
    python scripts/extract_presence_distributions.py --limit 200   # smoke test
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.acoustic.dataset import AcousticWindowDataset  # noqa: E402
from src.acoustic.model import AcousticCNN  # noqa: E402
from src.common.config import load_config  # noqa: E402
from src.common.presence import NO_DRONE_LABEL  # noqa: E402
from src.rf.dataset import RFWindowDataset  # noqa: E402
from src.rf.model import RFSpectrogramCNN  # noqa: E402


def summarize(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std()),
        "min": float(array.min()),
        "p05": float(np.percentile(array, 5)),
        "p25": float(np.percentile(array, 25)),
        "median": float(np.median(array)),
        "p75": float(np.percentile(array, 75)),
        "p95": float(np.percentile(array, 95)),
        "max": float(array.max()),
    }


@torch.inference_mode()
def softmax_presence(model, loader, classes: list[str], limit: int | None):
    """Run a classifier over a loader, returning (presence, is_drone) arrays."""
    try:
        no_drone_index = classes.index(NO_DRONE_LABEL)
    except ValueError:
        raise SystemExit(f"class list {classes} has no {NO_DRONE_LABEL!r} entry")

    model.eval()
    presence: list[float] = []
    truth: list[int] = []
    for batch, targets in loader:
        probs = torch.softmax(model(batch), dim=-1)
        # P(drone present) = 1 - P(no_drone). Correct for binary and
        # multi-class drone vocabularies alike -- see src/common/presence.py.
        presence.extend((1.0 - probs[:, no_drone_index]).tolist())
        truth.extend((targets != no_drone_index).to(torch.int64).tolist())
        if limit and len(presence) >= limit:
            break
    if limit:
        presence, truth = presence[:limit], truth[:limit]
    return np.asarray(presence), np.asarray(truth)


def extract_rf(cfg, split: str, limit: int | None) -> dict:
    ckpt_path = Path("weights/rf_cnn_run3.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    classes, stft = list(ckpt["classes"]), ckpt["stft"]
    dataset = RFWindowDataset(
        Path(ckpt["manifest"]), task=ckpt["task"], n_fft=stft["n_fft"],
        hop_length=stft["hop_length"], stft_window=stft.get("window", "hann"),
        segment_ids=ckpt["splits"][split], classes=classes,
    )
    model = RFSpectrogramCNN(**ckpt["hyperparameters"])
    model.load_state_dict(ckpt["state_dict"])
    presence, truth = softmax_presence(
        model, DataLoader(dataset, batch_size=32, shuffle=False), classes, limit)
    return {
        "modality": "rf",
        "checkpoint": str(ckpt_path),
        "dataset": "DroneRF",
        "split": split,
        "task": ckpt["task"],
        "classes": classes,
        "note": "presence = 1 - P(no_drone); the deployed model is drone_type, "
                "so this collapses 3 drone classes into presence",
        "drone_present": summarize(presence[truth == 1].tolist()),
        "no_drone": summarize(presence[truth == 0].tolist()),
        "samples": {
            "drone_present": [round(v, 6) for v in presence[truth == 1].tolist()],
            "no_drone": [round(v, 6) for v in presence[truth == 0].tolist()],
        },
    }


def extract_acoustic(cfg, split: str, limit: int | None) -> dict:
    ckpt_path = Path(cfg.acoustic.weights_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    classes, mel = list(ckpt["classes"]), ckpt["log_mel"]
    dataset = AcousticWindowDataset(
        Path(ckpt["manifest"]), sample_rate=mel["sample_rate"], n_fft=mel["n_fft"],
        hop_length=mel["hop_length"], n_mels=mel["n_mels"],
        stft_window=mel.get("window", "hann"), group_ids=ckpt["splits"][split],
    )
    model = AcousticCNN(**ckpt["hyperparameters"])
    model.load_state_dict(ckpt["state_dict"])
    presence, truth = softmax_presence(
        model, DataLoader(dataset, batch_size=64, shuffle=False), classes, limit)
    return {
        "modality": "acoustic",
        "checkpoint": str(ckpt_path),
        "dataset": "DADS (subset)",
        "split": split,
        "classes": classes,
        "note": "CONFOUNDED CORPUS: DADS draws no-drone audio from environmental "
                "corpora and drone audio from drone recordings, so this "
                "separation partly reflects recording provenance, not drone "
                "presence. A 4-feature baseline scores 0.9325 on this split.",
        "drone_present": summarize(presence[truth == 1].tolist()),
        "no_drone": summarize(presence[truth == 0].tolist()),
        "samples": {
            "drone_present": [round(v, 6) for v in presence[truth == 1].tolist()],
            "no_drone": [round(v, 6) for v in presence[truth == 0].tolist()],
        },
    }


def extract_visual(cfg, split: str, limit: int | None) -> dict:
    from ultralytics import YOLO

    root = Path("data/processed/dut_antiuav")
    images = sorted((root / "images" / split).glob("*.jpg"))
    labels_dir = root / "labels" / split
    if limit:
        images = images[:limit]

    model = YOLO(str(cfg.visual.weights_path))
    threshold = cfg.visual.conf_threshold
    drone_present: list[float] = []
    no_drone: list[float] = []

    for start in range(0, len(images), 8):
        chunk = images[start : start + 8]
        results = model.predict([str(p) for p in chunk], imgsz=cfg.visual.input_size,
                                conf=threshold, device="cpu", verbose=False)
        for path, result in zip(chunk, results):
            scores = result.boxes.conf.tolist()
            # Same rule as VisualDetector: best surviving box, else 0.0.
            presence = max(scores) if scores else 0.0
            label_path = labels_dir / f"{path.stem}.txt"
            has_drone = label_path.exists() and bool(label_path.read_text().strip())
            (drone_present if has_drone else no_drone).append(presence)
        if start and start % 400 == 0:
            print(f"  visual {start}/{len(images)}", flush=True)

    return {
        "modality": "visual",
        "checkpoint": str(cfg.visual.weights_path),
        "dataset": "DUT Anti-UAV",
        "split": split,
        "conf_threshold": threshold,
        "note": "presence = best surviving box score, else 0.0",
        "CRITICAL_GAP": (
            f"DUT's {split} split contains {len(no_drone)} drone-free images. "
            "With none, there is NO empirical no-drone distribution for this "
            "modality: its false-positive behaviour cannot be sampled from data "
            "and must be ASSUMED by any downstream simulation."
        ),
        "drone_present": summarize(drone_present),
        "no_drone": summarize(no_drone),
        "samples": {
            "drone_present": [round(v, 6) for v in drone_present],
            "no_drone": [round(v, 6) for v in no_drone],
        },
    }


def main() -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default="docs/presence_distributions.json")
    parser.add_argument("--modalities", nargs="+",
                        default=["rf", "acoustic", "visual"])
    args = parser.parse_args()

    started = time.perf_counter()
    extracted = {}
    for name in args.modalities:
        print(f"[{time.strftime('%T')}] extracting {name} ...", flush=True)
        extractor = {"rf": extract_rf, "acoustic": extract_acoustic,
                     "visual": extract_visual}[name]
        extracted[name] = extractor(cfg, args.split, args.limit)
        d, n = extracted[name]["drone_present"], extracted[name]["no_drone"]
        print(f"  {name}: drone_present n={d.get('n',0)} mean={d.get('mean',float('nan')):.4f} | "
              f"no_drone n={n.get('n',0)} mean={n.get('mean',float('nan')):.4f}", flush=True)

    payload = {
        "purpose": "Real per-modality presence-probability distributions, the "
                   "empirical input to scripts/fusion_monte_carlo.py",
        "provenance": (
            "Each modality was evaluated on ITS OWN held-out test set (RF and "
            "acoustic read the split ids stored in their checkpoints). The three "
            "sets are unrelated -- different drones, sites and clocks -- so any "
            "pairing of them into 'events' is synthetic."
        ),
        "split": args.split,
        "extracted_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "wall_clock_s": round(time.perf_counter() - started, 1),
        "modalities": extracted,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
