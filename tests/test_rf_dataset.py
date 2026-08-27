"""DroneRF discovery, windowing, splitting, and dataset (src/rf/dataset.py).

All fixtures are synthetic files in DroneRF's naming convention -- no real
dataset is required to run these.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from src.rf.dataset import (
    MANIFEST_NAME,
    RFWindowDataset,
    discover_segments,
    extract_windows,
    find_unpaired,
    read_part,
    split_segments,
    write_manifest,
)
from src.rf.preprocess import window_samples_for

N_FFT = 64
HOP = 32
FRAMES = 8
WINDOW = window_samples_for(N_FFT, HOP, FRAMES)  # 288 samples


def write_csv(path, values, values_per_row=64):
    """Write samples as comma-separated rows, like the published files."""
    n_full = (values.size // values_per_row) * values_per_row
    np.savetxt(path, values[:n_full].reshape(-1, values_per_row), delimiter=",", fmt="%.4f")


def make_raw_dir(
    tmp_path, buis=("00000", "10000", "11000"), segments=2, n_samples=1024, separator="_"
):
    raw = tmp_path / "raw"
    raw.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for bui in buis:
        for index in range(1, segments + 1):
            for half in ("L", "H"):
                values = rng.normal(0, 1, size=n_samples).astype(np.float32)
                write_csv(raw / f"{bui}{half}{separator}{index}.csv", values)
    return raw


# ---------------------------------------------------------------- discovery


@pytest.mark.parametrize("separator", ["_", ""])
def test_discover_pairs_l_and_h_halves(tmp_path, separator):
    """The Mendeley release uses '00000H_0.csv'; the paper writes '00000H0.csv'."""
    raw = make_raw_dir(tmp_path, separator=separator)
    segments = discover_segments(raw)
    assert len(segments) == 6  # 3 BUIs x 2 segments
    for ref in segments:
        assert ref.low_path.name.endswith(f"L{separator}{ref.index}.csv")
        assert ref.high_path.name.endswith(f"H{separator}{ref.index}.csv")
    assert {s.segment_id for s in segments} == {
        "00000_1", "00000_2", "10000_1", "10000_2", "11000_1", "11000_2",
    }


def test_segment_id_is_naming_independent(tmp_path):
    """Both filename forms must yield the same segment ids, so a mixed
    directory cannot silently produce two entries for one recording."""
    underscored = discover_segments(make_raw_dir(tmp_path / "a", separator="_"))
    plain = discover_segments(make_raw_dir(tmp_path / "b", separator=""))
    assert {s.segment_id for s in underscored} == {s.segment_id for s in plain}


def test_discover_finds_csvs_in_subdirectories(tmp_path):
    """Some DroneRF archives unpack into a per-archive subfolder."""
    raw = tmp_path / "raw"
    (raw / "RF Data_10000_L").mkdir(parents=True)
    (raw / "RF Data_10000_H").mkdir(parents=True)
    rng = np.random.default_rng(0)
    write_csv(raw / "RF Data_10000_L" / "10000L_0.csv", rng.normal(0, 1, 512).astype(np.float32))
    write_csv(raw / "RF Data_10000_H" / "10000H_0.csv", rng.normal(0, 1, 512).astype(np.float32))
    segments = discover_segments(raw)
    assert [s.segment_id for s in segments] == ["10000_0"]


def test_discover_ignores_non_dronerf_filenames(tmp_path):
    raw = make_raw_dir(tmp_path, buis=("00000",), segments=1)
    (raw / "README.csv").write_text("1,2,3\n")
    (raw / "notes.txt").write_text("hello")
    assert len(discover_segments(raw)) == 1


def test_unpaired_half_is_skipped_not_silently_used(tmp_path):
    raw = make_raw_dir(tmp_path, buis=("00000",), segments=1)
    rng = np.random.default_rng(1)
    write_csv(raw / "10000L7.csv", rng.normal(0, 1, 1024).astype(np.float32))  # no H partner
    assert len(discover_segments(raw)) == 1
    assert [p.name for p in find_unpaired(raw)] == ["10000L7.csv"]


def test_missing_raw_dir_gives_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="doi:10.17632"):
        discover_segments(tmp_path / "nope")


# ------------------------------------------------------------------ reading


def test_read_part_flattens_multi_row_csv(tmp_path):
    path = tmp_path / "00000L1.csv"
    values = np.arange(256, dtype=np.float32)
    write_csv(path, values, values_per_row=32)
    assert np.allclose(read_part(path), values)


def test_read_part_handles_single_row_csv(tmp_path):
    path = tmp_path / "00000H1.csv"
    values = np.arange(100, dtype=np.float32)
    path.write_text(",".join(str(v) for v in values) + "\n")
    assert np.allclose(read_part(path), values)


def test_read_part_handles_wide_single_row_csv(tmp_path):
    """The real DroneRF release stores each half as ONE line of 10,000,000
    values. Reading that as a 1-row frame asks pandas for ten million
    columns, which costs gigabytes and effectively hangs; the loader must
    stay linear in value count, not column count. A narrow single-row file
    does not exercise this -- the cost is in the column dimension -- so this
    test keeps the row deliberately wide.
    """
    path = tmp_path / "00000H2.csv"
    values = np.arange(200_000, dtype=np.float32)
    path.write_text(",".join("%.4f" % v for v in values))
    parsed = read_part(path)
    assert parsed.size == 200_000
    assert np.allclose(parsed, values)


def test_read_part_handles_crlf_and_trailing_separators(tmp_path):
    """Real files are CRLF-terminated; translating newlines to separators
    must not emit a spurious trailing sample."""
    path = tmp_path / "00000L2.csv"
    path.write_bytes(b"1.5,2.5,3.5\r\n4.5,5.5,6.5\r\n")
    assert np.allclose(read_part(path), [1.5, 2.5, 3.5, 4.5, 5.5, 6.5])


# ---------------------------------------------------------------- windowing


def test_extract_windows_shape_and_standardization():
    rng = np.random.default_rng(2)
    low = rng.normal(5.0, 3.0, 4096).astype(np.float32)
    high = rng.normal(-2.0, 7.0, 4096).astype(np.float32)
    windows = extract_windows(low, high, WINDOW, max_windows=4)

    assert windows.shape == (4, 2, WINDOW)
    assert np.isfinite(windows).all()
    # Each window/channel is standardized, so gain and offset are gone.
    assert np.allclose(windows.mean(axis=-1), 0.0, atol=1e-4)
    assert np.allclose(windows.std(axis=-1), 1.0, atol=1e-3)


def test_extract_windows_is_capped_by_available_samples():
    signal = np.zeros(WINDOW * 3, dtype=np.float32)
    assert extract_windows(signal, signal, WINDOW, max_windows=100).shape[0] == 3


def test_extract_windows_returns_empty_when_segment_too_short():
    short = np.zeros(WINDOW - 1, dtype=np.float32)
    out = extract_windows(short, short, WINDOW, max_windows=4)
    assert out.shape == (0, 2, WINDOW)


def test_extract_windows_is_deterministic():
    rng = np.random.default_rng(3)
    low = rng.normal(0, 1, 4096).astype(np.float32)
    high = rng.normal(0, 1, 4096).astype(np.float32)
    assert np.array_equal(
        extract_windows(low, high, WINDOW, 5), extract_windows(low, high, WINDOW, 5)
    )


# ----------------------------------------------------------------- splitting


def test_split_is_by_segment_with_no_overlap():
    ids = [f"seg{i}" for i in range(20)]
    labels = ["a"] * 10 + ["b"] * 10
    splits = split_segments(ids, labels, val_fraction=0.2, test_fraction=0.2, seed=0)

    all_ids = splits["train"] + splits["val"] + splits["test"]
    assert sorted(all_ids) == sorted(ids)          # nothing lost
    assert len(all_ids) == len(set(all_ids))       # nothing duplicated across splits


def test_split_keeps_every_class_in_train():
    ids = [f"seg{i}" for i in range(12)]
    labels = ["a"] * 5 + ["b"] * 5 + ["rare"] * 2
    splits = split_segments(ids, labels, 0.25, 0.25, seed=1)
    label_of = dict(zip(ids, labels))
    assert set(label_of[i] for i in splits["train"]) == {"a", "b", "rare"}


def test_single_segment_class_goes_to_train_not_test():
    ids = ["a1", "a2", "a3", "a4", "solo"]
    labels = ["a", "a", "a", "a", "rare"]
    splits = split_segments(ids, labels, 0.2, 0.2, seed=0)
    assert "solo" in splits["train"]


def test_split_is_reproducible_by_seed():
    ids = [f"seg{i}" for i in range(30)]
    labels = ["a", "b", "c"] * 10
    first = split_segments(ids, labels, 0.2, 0.2, seed=7)
    assert first == split_segments(ids, labels, 0.2, 0.2, seed=7)
    assert first != split_segments(ids, labels, 0.2, 0.2, seed=8)


def test_split_rejects_fractions_leaving_no_training_data():
    with pytest.raises(ValueError, match="leave data for training"):
        split_segments(["a"], ["x"], val_fraction=0.6, test_fraction=0.5, seed=0)


# ------------------------------------------------------------------ dataset


def make_prepared_dir(tmp_path, buis=("00000", "10000", "11000"), segments=2, n_windows=3):
    """Build shards + manifest directly, without running the prep script."""
    out = tmp_path / "processed"
    out.mkdir()
    rng = np.random.default_rng(4)
    entries = []
    for bui in buis:
        for index in range(1, segments + 1):
            segment_id = f"{bui}_{index}"
            shard = f"{segment_id}.npy"
            np.save(out / shard, rng.normal(0, 1, (n_windows, 2, WINDOW)).astype(np.float32))
            entries.append(
                {
                    "segment_id": segment_id,
                    "bui": bui,
                    "index": index,
                    "shard": shard,
                    "n_windows": n_windows,
                }
            )
    write_manifest(
        out,
        {
            "source_raw_dir": "synthetic",
            "window_samples": WINDOW,
            "windows_per_segment": n_windows,
            "n_segments": len(entries),
            "n_windows": len(entries) * n_windows,
            "stft": {"n_fft": N_FFT, "hop_length": HOP, "window": "hann", "frames": FRAMES},
            "sample_rate_hz": 40000000,
            "segments": entries,
        },
    )
    return out / MANIFEST_NAME


def test_dataset_yields_spectrogram_and_label(tmp_path):
    manifest = make_prepared_dir(tmp_path)
    ds = RFWindowDataset(manifest, task="drone_type", n_fft=N_FFT, hop_length=HOP)

    assert len(ds) == 3 * 2 * 3  # 3 BUIs x 2 segments x 3 windows
    spec, label = ds[0]
    assert spec.shape == (2, N_FFT // 2 + 1, FRAMES)
    assert spec.dtype == torch.float32
    assert torch.isfinite(spec).all()
    assert isinstance(label, int)
    assert 0 <= label < len(ds.classes)


def test_dataset_class_list_is_canonically_ordered(tmp_path):
    manifest = make_prepared_dir(tmp_path)
    ds = RFWindowDataset(manifest, task="drone_type", n_fft=N_FFT, hop_length=HOP)
    assert ds.classes == ["no_drone", "bebop", "phantom"]


def test_dataset_labels_follow_the_selected_task(tmp_path):
    manifest = make_prepared_dir(tmp_path)
    binary = RFWindowDataset(manifest, task="binary", n_fft=N_FFT, hop_length=HOP)
    assert binary.classes == ["no_drone", "drone"]
    assert binary.label_counts() == {"no_drone": 6, "drone": 12}


def test_dataset_honors_segment_id_filter(tmp_path):
    manifest = make_prepared_dir(tmp_path)
    subset = RFWindowDataset(
        manifest,
        task="drone_type",
        n_fft=N_FFT,
        hop_length=HOP,
        segment_ids=["00000_1", "10000_1"],
        classes=["no_drone", "bebop", "phantom"],
    )
    assert len(subset) == 6
    assert subset.label_counts() == {"no_drone": 3, "bebop": 3}


def test_dataset_window_labels_align_with_getitem(tmp_path):
    manifest = make_prepared_dir(tmp_path)
    ds = RFWindowDataset(manifest, task="drone_type", n_fft=N_FFT, hop_length=HOP)
    labels = ds.window_labels()
    assert len(labels) == len(ds)
    for i in (0, len(ds) // 2, len(ds) - 1):
        assert ds[i][1] == labels[i]


def test_dataset_rejects_class_list_missing_a_present_label(tmp_path):
    manifest = make_prepared_dir(tmp_path)
    with pytest.raises(ValueError, match="absent from classes"):
        RFWindowDataset(
            manifest,
            task="drone_type",
            n_fft=N_FFT,
            hop_length=HOP,
            classes=["no_drone", "bebop"],  # phantom is in the data
        )


def test_dataset_rejects_empty_selection(tmp_path):
    manifest = make_prepared_dir(tmp_path)
    with pytest.raises(ValueError, match="no segments selected"):
        RFWindowDataset(
            manifest, task="binary", n_fft=N_FFT, hop_length=HOP, segment_ids=["nope_1"]
        )


def test_manifest_is_valid_json_with_expected_keys(tmp_path):
    manifest = make_prepared_dir(tmp_path)
    with open(manifest) as f:
        payload = json.load(f)
    for key in ("window_samples", "stft", "segments", "n_windows", "source_raw_dir"):
        assert key in payload


def test_window_segment_ids_aligns_with_window_labels(tmp_path):
    """Per-segment voting depends on these two lists being in the same
    dataset order, element for element."""
    manifest = make_prepared_dir(tmp_path)
    ds = RFWindowDataset(manifest, task="drone_type", n_fft=N_FFT, hop_length=HOP)
    ids = ds.window_segment_ids()
    labels = ds.window_labels()
    assert len(ids) == len(labels) == len(ds)
    # every window of a segment carries that segment's label
    by_segment = {}
    for sid, lab in zip(ids, labels):
        by_segment.setdefault(sid, set()).add(lab)
    assert all(len(v) == 1 for v in by_segment.values())
