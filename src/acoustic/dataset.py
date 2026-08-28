"""DADS clip discovery, windowing, and the PyTorch dataset.

Two properties of this corpus drive every decision here.

**Clip duration leaks the label.** No-drone clips average 7.25 s (2.3-14.8 s);
drone clips average 0.60 s (0.5-3.7 s). The classes barely overlap, so a
model handed whole clips -- or handed a variable number of windows per clip
-- can score almost perfectly off duration alone while learning nothing about
drones. Two rules follow:

1. Windows are short enough for the shortest usable drone clip, so no class
   needs padding. Padding was rejected: a zero-padded tail is a visible
   artifact in the spectrogram, which puts duration straight back in.
2. **Exactly one window per clip.** Taking every available window would give
   a 7 s clip ~14 windows against a drone clip's 1, so duration would leak
   back through window counts and set the class balance by clip length.

**There is no source-recording id.** The parquet rows carry only audio and a
label, and DADS aggregates clips from several upstream corpora. Splitting by
clip would risk putting near-duplicate segments of one recording in both
train and test. Splits are therefore by **row group** -- clips adjacent in
the file almost certainly share a source. This is a heuristic, not a
guarantee, and it is reported as such rather than claimed leakage-free.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.acoustic.preprocess import preprocess_window, standardize_waveform

MANIFEST_NAME = "manifest.json"
PREPARED_NAME = "windows.npz"
CLASSES = ["no_drone", "drone"]


def label_name(label: int) -> str:
    """DADS ships integer labels; 0 = no drone, 1 = drone (any type)."""
    return CLASSES[int(label)]


def discover_groups(raw_dir: str | Path) -> list[Path]:
    """Fetched row-group files, in deterministic order."""
    return sorted(Path(raw_dir).glob("s*_g*.npz"))


def load_group(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(audio, offsets, labels)` for one fetched row group."""
    with np.load(path) as data:
        return data["audio"], data["offsets"], data["labels"]


def center_window(clip: np.ndarray, window_samples: int) -> np.ndarray | None:
    """The centre `window_samples` of a clip, or None if the clip is shorter.

    Centre rather than start: many clips begin with lead-in silence, and a
    fixed rule keeps preparation reproducible without a seed.
    """
    if clip.size < window_samples:
        return None
    start = (clip.size - window_samples) // 2
    return clip[start : start + window_samples]


def prepare_windows(
    raw_dir: str | Path,
    out_dir: str | Path,
    window_samples: int,
) -> dict:
    """Cut one centred window from every clip and write a single shard.

    Returns a manifest dict (also written to `out_dir/manifest.json`) that
    records how many clips were dropped for being shorter than the window,
    per class -- dropping is a sampling decision and must be visible.
    """
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    windows: list[np.ndarray] = []
    labels: list[int] = []
    group_ids: list[str] = []
    dropped: dict[str, int] = defaultdict(int)
    kept: dict[str, int] = defaultdict(int)

    for path in discover_groups(raw_dir):
        audio, offsets, group_labels = load_group(path)
        group_id = path.stem
        for i, label in enumerate(group_labels):
            clip = audio[offsets[i] : offsets[i + 1]]
            window = center_window(clip, window_samples)
            name = label_name(label)
            if window is None:
                dropped[name] += 1
                continue
            windows.append(standardize_waveform(window.astype(np.float32)))
            labels.append(int(label))
            group_ids.append(group_id)
            kept[name] += 1

    if not windows:
        raise ValueError(f"no clips in {raw_dir} were long enough for {window_samples} samples")

    np.savez(
        out_dir / PREPARED_NAME,
        windows=np.stack(windows).astype(np.float32),
        labels=np.asarray(labels, dtype=np.int64),
    )
    manifest = {
        "source_raw_dir": str(raw_dir.resolve()),
        "window_samples": window_samples,
        "n_windows": len(windows),
        "windows_per_clip": 1,
        "kept_per_class": dict(kept),
        "dropped_short_per_class": dict(dropped),
        "group_ids": group_ids,
        "classes": CLASSES,
        "grouping": "split by row group (source-recording proxy), never by clip",
    }
    (out_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2))
    return manifest


def split_groups(
    group_ids: list[str],
    labels: list[int],
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> dict[str, list[str]]:
    """Group-aware, per-class split of *row groups* into train/val/test.

    Mirrors `src/rf/dataset.split_segments`: each class is split
    independently so both survive in every split, and the unit is the group,
    never the individual window.
    """
    if not 0 <= val_fraction < 1 or not 0 <= test_fraction < 1:
        raise ValueError("val_fraction and test_fraction must be in [0, 1)")
    if val_fraction + test_fraction >= 1:
        raise ValueError("val_fraction + test_fraction must leave data for training")

    # A group is single-class by construction (row groups were selected on
    # pure label statistics); use its majority label defensively anyway.
    group_label: dict[str, int] = {}
    tally: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for group, label in zip(group_ids, labels):
        tally[group][int(label)] += 1
    for group, counts in tally.items():
        group_label[group] = max(counts, key=counts.get)

    by_label: dict[int, list[str]] = defaultdict(list)
    for group, label in group_label.items():
        by_label[label].append(group)

    rng = np.random.default_rng(seed)
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for label in sorted(by_label):
        members = sorted(by_label[label])
        rng.shuffle(members)
        n = len(members)
        n_test = int(round(n * test_fraction))
        n_val = int(round(n * val_fraction))
        while n_test + n_val >= n and (n_test or n_val):
            if n_test >= n_val:
                n_test -= 1
            else:
                n_val -= 1
        splits["test"].extend(members[:n_test])
        splits["val"].extend(members[n_test : n_test + n_val])
        splits["train"].extend(members[n_test + n_val :])
    return {name: sorted(ids) for name, ids in splits.items()}


class AcousticWindowDataset(Dataset):
    """Prepared windows -> `(log-mel spectrogram, label index)` pairs.

    The shard is memory-mapped and spectrograms are computed on demand with
    the same `preprocess_window` the detector uses, so there is no
    train/serve skew.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        sample_rate: int,
        n_fft: int,
        hop_length: int,
        n_mels: int,
        stft_window: str = "hann",
        group_ids: list[str] | None = None,
    ):
        manifest_path = Path(manifest_path)
        self.manifest = json.loads(manifest_path.read_text())
        self.root = manifest_path.parent
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.stft_window = stft_window
        self.classes = list(self.manifest.get("classes", CLASSES))

        # Keep the archive handle: closing it invalidates the memory maps.
        self._archive = np.load(self.root / PREPARED_NAME, mmap_mode="r")
        self._windows = self._archive["windows"]
        self._labels = self._archive["labels"]

        all_groups = self.manifest["group_ids"]
        if group_ids is None:
            self._index = list(range(len(all_groups)))
        else:
            keep = set(group_ids)
            self._index = [i for i, g in enumerate(all_groups) if g in keep]
        if not self._index:
            raise ValueError(f"no windows selected from {manifest_path}")

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self._index[idx]
        window = np.asarray(self._windows[row], dtype=np.float32)
        spec = preprocess_window(
            window,
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            window=self.stft_window,
            standardize_input=False,  # prepared windows are already standardized
        )
        return spec, int(self._labels[row])

    def label_counts(self) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for i in self._index:
            counts[self.classes[int(self._labels[i])]] += 1
        return dict(counts)

    def window_labels(self) -> list[int]:
        return [int(self._labels[i]) for i in self._index]

    def window_group_ids(self) -> list[str]:
        groups = self.manifest["group_ids"]
        return [groups[i] for i in self._index]
