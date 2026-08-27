"""DroneRF dataset discovery, windowing, and PyTorch dataset.

Layout of the real download (Mendeley doi:10.17632/f4c2b4n755.1): a flat
directory of 454 CSV files named ``{BUI}{L|H}{segment_number}.csv`` — 227
segments, each recorded by two receivers (L = lower 40 MHz half of the
2.4 GHz band, H = upper half), 10,000,000 samples per half. ~45 GB total,
so nothing here ever loads more than one segment-half at a time.

Two stages:

1. **Preparation** (`scripts/prepare_dronerf.py`): each segment's L/H pair is
   cut into fixed-length windows, standardized, and written to a per-segment
   `.npy` shard plus a `manifest.json`. Task-agnostic — the shards store raw
   windows and the BUI, so switching between the binary / drone_type /
   flight_mode tasks does not require re-preparing.
2. **Training / eval**: `RFWindowDataset` memory-maps those shards and turns
   each window into a spectrogram on demand (see `src/rf/preprocess.py`).

Splits are grouped **by segment**, never by window: windows cut from the same
0.25 s recording are near-duplicates, so a random per-window split would leak
train data into test and inflate accuracy. See `split_segments`.
"""

from __future__ import annotations

import io
import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.rf.labels import label_for_bui, order_labels
from src.rf.preprocess import preprocess_window, standardize_raw

# The Data in Brief paper writes the convention as "11010H3.csv", but the
# actual Mendeley release names its files "11010H_3.csv" -- underscore before
# the segment index, which is 0-based. Accept both; the real files have it.
FILENAME_PATTERN = re.compile(
    r"^(?P<bui>[01]{5})(?P<half>[LH])_?(?P<index>\d+)\.csv$", re.IGNORECASE
)

MANIFEST_NAME = "manifest.json"


@dataclass(frozen=True)
class SegmentRef:
    """One DroneRF segment: a paired (L, H) set of CSV files."""

    bui: str
    index: int
    low_path: Path
    high_path: Path

    @property
    def segment_id(self) -> str:
        return f"{self.bui}_{self.index}"


def discover_segments(raw_dir: str | Path) -> list[SegmentRef]:
    """Find all complete L/H CSV pairs under `raw_dir`.

    Files that do not match the DroneRF naming convention are ignored; a BUI
    half without its partner is skipped (reported by the caller), because a
    single receiver half covers only 40 of the 80 MHz.
    """
    raw_dir = Path(raw_dir)
    if not raw_dir.is_dir():
        raise FileNotFoundError(
            f"DroneRF raw directory not found: {raw_dir}\n"
            "Download the dataset (doi:10.17632/f4c2b4n755.1) and unpack the "
            "CSV files there — see docs/phase1_rf.md."
        )

    halves: dict[tuple[str, int], dict[str, Path]] = defaultdict(dict)
    for path in sorted(raw_dir.rglob("*.csv")):
        match = FILENAME_PATTERN.match(path.name)
        if match is None:
            continue
        key = (match.group("bui"), int(match.group("index")))
        halves[key][match.group("half").upper()] = path

    segments = []
    for (bui, index), parts in sorted(halves.items()):
        if "L" in parts and "H" in parts:
            segments.append(
                SegmentRef(bui=bui, index=index, low_path=parts["L"], high_path=parts["H"])
            )
    return segments


def find_unpaired(raw_dir: str | Path) -> list[Path]:
    """Return DroneRF-named CSVs whose L/H partner is missing."""
    raw_dir = Path(raw_dir)
    halves: dict[tuple[str, int], dict[str, Path]] = defaultdict(dict)
    for path in sorted(raw_dir.rglob("*.csv")):
        match = FILENAME_PATTERN.match(path.name)
        if match is None:
            continue
        halves[(match.group("bui"), int(match.group("index")))][match.group("half").upper()] = path
    return [
        next(iter(parts.values())) for parts in halves.values() if len(parts) < 2
    ]


# Every newline byte becomes a comma, so a file laid out as one giant row and
# a file laid out as many short rows both reduce to a single flat separator.
_NEWLINES_TO_COMMA = bytes.maketrans(b"\r\n", b",,")


def read_part(path: str | Path) -> np.ndarray:
    """Read one DroneRF CSV half into a flat float32 array.

    The published files store a segment half as comma-separated samples; we
    flatten whatever row/column shape the file uses rather than assuming one,
    since that detail is not guaranteed by the dataset documentation.

    The real release writes each half as **one line of 10,000,000 values**.
    Parsing that with the obvious ``pd.read_csv(path, header=None)`` asks
    pandas for a 1-row x 10,000,000-column frame, which costs gigabytes of
    per-column overhead and effectively never finishes. Normalizing newlines
    to commas and declaring the comma to be the *line terminator* inverts the
    shape -- 10,000,000 rows x 1 column -- which pandas handles in seconds and
    under 0.3 GB, while still reading a multi-row file correctly.
    """
    raw = Path(path).read_bytes().translate(_NEWLINES_TO_COMMA)
    frame = pd.read_csv(
        io.BytesIO(raw), header=None, dtype=np.float32, lineterminator=","
    )
    values = frame.to_numpy(dtype=np.float32).ravel()
    # Trailing/blank fields left by the newline translation parse as NaN.
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError(f"no numeric samples parsed from {path}")
    return values


def extract_windows(
    low: np.ndarray,
    high: np.ndarray,
    window_samples: int,
    max_windows: int,
) -> np.ndarray:
    """Cut a segment's L/H pair into up to `max_windows` standardized windows.

    Window starts are evenly spaced across the usable length (deterministic,
    so preparation is reproducible without a seed) and each window is
    standardized per channel, matching `preprocess_window`'s expectations for
    already-standardized input.

    Returns:
        `(n_windows, 2, window_samples)` float32 array. Empty with shape
        `(0, 2, window_samples)` if the segment is shorter than one window.
    """
    usable = int(min(low.size, high.size))
    if usable < window_samples or max_windows < 1:
        return np.zeros((0, 2, window_samples), dtype=np.float32)

    n_possible = usable // window_samples
    n_windows = int(min(max_windows, n_possible))
    last_start = usable - window_samples
    starts = (
        np.linspace(0, last_start, n_windows).astype(np.int64)
        if n_windows > 1
        else np.array([0], dtype=np.int64)
    )

    windows = np.empty((n_windows, 2, window_samples), dtype=np.float32)
    for i, start in enumerate(starts):
        stop = start + window_samples
        windows[i] = standardize_raw(np.stack([low[start:stop], high[start:stop]]))
    return windows


def split_segments(
    segment_ids: list[str],
    labels: list[str],
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> dict[str, list[str]]:
    """Group-aware, per-class split of *segments* into train/val/test.

    Splitting by segment (not by window) is what keeps the reported numbers
    honest: windows from one recording are highly correlated. Each class is
    split independently so rare classes (Phantom has 21 of 227 segments) are
    present in every split where the count allows it.
    """
    if not 0 <= val_fraction < 1 or not 0 <= test_fraction < 1:
        raise ValueError("val_fraction and test_fraction must be in [0, 1)")
    if val_fraction + test_fraction >= 1:
        raise ValueError("val_fraction + test_fraction must leave data for training")

    rng = np.random.default_rng(seed)
    by_label: dict[str, list[str]] = defaultdict(list)
    for segment_id, label in zip(segment_ids, labels):
        by_label[label].append(segment_id)

    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for label in sorted(by_label):
        members = sorted(by_label[label])
        rng.shuffle(members)
        n = len(members)
        n_test = int(round(n * test_fraction))
        n_val = int(round(n * val_fraction))
        # Guarantee at least one training segment per class; only then reserve
        # held-out segments, so a 1-segment class trains rather than vanishing.
        while n_test + n_val >= n and (n_test or n_val):
            if n_test >= n_val:
                n_test -= 1
            else:
                n_val -= 1
        splits["test"].extend(members[:n_test])
        splits["val"].extend(members[n_test : n_test + n_val])
        splits["train"].extend(members[n_test + n_val :])
    return {name: sorted(ids) for name, ids in splits.items()}


class RFWindowDataset(Dataset):
    """Prepared DroneRF windows -> (spectrogram, label index) pairs.

    Shards are opened lazily with `mmap_mode="r"` and cached per worker, so
    peak RSS stays near one shard regardless of dataset size — necessary on
    the 16 GB CPU-only target, and doubly so on this 8 GB dev box.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        task: str,
        n_fft: int,
        hop_length: int,
        stft_window: str = "hann",
        segment_ids: list[str] | None = None,
        classes: list[str] | None = None,
    ):
        manifest_path = Path(manifest_path)
        with open(manifest_path) as f:
            self.manifest = json.load(f)
        self.root = manifest_path.parent
        self.task = task
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.stft_window = stft_window

        keep = set(segment_ids) if segment_ids is not None else None
        entries = [
            entry
            for entry in self.manifest["segments"]
            if keep is None or entry["segment_id"] in keep
        ]
        if not entries:
            raise ValueError(f"no segments selected from {manifest_path}")

        self.entries = entries
        self.segment_labels = {
            entry["segment_id"]: label_for_bui(entry["bui"], task) for entry in entries
        }
        self.classes = classes or order_labels(set(self.segment_labels.values()), task)
        self.class_to_index = {name: i for i, name in enumerate(self.classes)}

        missing = sorted(set(self.segment_labels.values()) - set(self.class_to_index))
        if missing:
            raise ValueError(f"labels {missing} present in data but absent from classes")

        # Flat index: (entry position, window position within that shard).
        self._index: list[tuple[int, int]] = [
            (i, w) for i, entry in enumerate(entries) for w in range(entry["n_windows"])
        ]
        self._shards: dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self._index)

    def _shard(self, entry_pos: int) -> np.ndarray:
        shard = self._shards.get(entry_pos)
        if shard is None:
            shard = np.load(self.root / self.entries[entry_pos]["shard"], mmap_mode="r")
            self._shards[entry_pos] = shard
        return shard

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        entry_pos, window_pos = self._index[idx]
        entry = self.entries[entry_pos]
        window = np.asarray(self._shard(entry_pos)[window_pos], dtype=np.float32)
        spec = preprocess_window(
            window,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.stft_window,
            standardize_input=False,  # shards are already standardized
        )
        return spec, self.class_to_index[self.segment_labels[entry["segment_id"]]]

    def label_counts(self) -> dict[str, int]:
        """Window counts per class label (for class weighting and reporting)."""
        counts: dict[str, int] = defaultdict(int)
        for entry in self.entries:
            counts[self.segment_labels[entry["segment_id"]]] += entry["n_windows"]
        return dict(counts)

    def window_labels(self) -> list[int]:
        """Class index of every window, in dataset order."""
        return [
            self.class_to_index[self.segment_labels[self.entries[pos]["segment_id"]]]
            for pos, _ in self._index
        ]

    def window_segment_ids(self) -> list[str]:
        """Segment id of every window, in dataset order.

        Pairs with `window_labels()` to let an evaluator group per-window
        predictions back into the recordings they came from -- the unit an
        operator actually cares about. Only meaningful alongside a
        `DataLoader(shuffle=False)`.
        """
        return [self.entries[pos]["segment_id"] for pos, _ in self._index]


def write_manifest(out_dir: str | Path, payload: dict) -> Path:
    """Write a preparation manifest and return its path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / MANIFEST_NAME
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    return path


def segment_ref_to_dict(ref: SegmentRef) -> dict:
    """JSON-friendly view of a `SegmentRef` (paths become strings)."""
    data = asdict(ref)
    data["low_path"] = str(ref.low_path)
    data["high_path"] = str(ref.high_path)
    data["segment_id"] = ref.segment_id
    return data
