"""Tests for DADS windowing, splitting, and the PyTorch dataset.

The load-bearing tests here are the anti-leakage ones. This corpus separates
its classes by clip duration (no-drone ~7.25 s, drone ~0.60 s), so a careless
pipeline scores near-perfectly while learning nothing.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from src.acoustic.dataset import (
    AcousticWindowDataset,
    center_window,
    label_name,
    prepare_windows,
    split_groups,
)

SR = 16000
N_FFT, HOP, N_MELS = 256, 64, 32
WINDOW = 1024


def write_group(raw, name, labels, durations, sample_rate=SR, seed=0):
    """Write a fetched-row-group .npz with the given clip durations."""
    rng = np.random.default_rng(seed)
    clips = [(rng.normal(0, 3000, int(d * sample_rate))).astype(np.int16) for d in durations]
    offsets = np.concatenate([[0], np.cumsum([c.size for c in clips])]).astype(np.int64)
    np.savez(
        raw / f"{name}.npz",
        audio=np.concatenate(clips).astype(np.int16),
        offsets=offsets,
        labels=np.asarray(labels, dtype=np.int8),
    )


def make_raw(tmp_path, n_groups_per_class=3, clips=4):
    raw = tmp_path / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for g in range(n_groups_per_class):
        # class 0 = long clips, class 1 = short clips -- the real asymmetry
        write_group(raw, f"s00_g{g:03d}", [0] * clips, [0.5] * clips, seed=g)
        write_group(raw, f"s10_g{g:03d}", [1] * clips, [0.1] * clips, seed=100 + g)
    return raw


# ----------------------------------------------------------- windowing


def test_center_window_returns_none_when_too_short():
    assert center_window(np.zeros(500, np.float32), 1024) is None


def test_center_window_is_centred_and_exact_length():
    clip = np.arange(3000, dtype=np.float32)
    w = center_window(clip, 1000)
    assert w.size == 1000
    assert w[0] == (3000 - 1000) // 2


def test_center_window_is_deterministic():
    clip = np.arange(5000, dtype=np.float32)
    assert np.array_equal(center_window(clip, 999), center_window(clip, 999))


def test_label_names():
    assert label_name(0) == "no_drone" and label_name(1) == "drone"


# -------------------------------------------------- one window per clip


def test_exactly_one_window_per_clip_regardless_of_duration(tmp_path):
    """The anti-leak rule: a 10x longer clip must not yield more windows,
    or clip duration sets the class balance."""
    raw = tmp_path / "raw"
    raw.mkdir()
    write_group(raw, "s00_g000", [0] * 3, [2.0, 2.0, 2.0])   # long
    write_group(raw, "s10_g000", [1] * 3, [0.2, 0.2, 0.2])   # 10x shorter
    manifest = prepare_windows(raw, tmp_path / "out", window_samples=WINDOW)
    assert manifest["windows_per_clip"] == 1
    assert manifest["kept_per_class"] == {"no_drone": 3, "drone": 3}


def test_short_clips_are_dropped_and_counted(tmp_path):
    """Dropping is a sampling decision; it must be visible in the manifest,
    not silent."""
    raw = tmp_path / "raw"
    raw.mkdir()
    write_group(raw, "s00_g000", [0, 0, 0], [1.0, 0.01, 1.0])  # middle is too short
    manifest = prepare_windows(raw, tmp_path / "out", window_samples=WINDOW)
    assert manifest["kept_per_class"]["no_drone"] == 2
    assert manifest["dropped_short_per_class"]["no_drone"] == 1


def test_prepare_raises_when_nothing_is_long_enough(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    write_group(raw, "s00_g000", [0, 0], [0.001, 0.001])
    with pytest.raises(ValueError, match="long enough"):
        prepare_windows(raw, tmp_path / "out", window_samples=WINDOW)


def test_prepared_windows_are_uniform_length(tmp_path):
    raw = make_raw(tmp_path)
    prepare_windows(raw, tmp_path / "out", window_samples=WINDOW)
    with np.load(tmp_path / "out" / "windows.npz") as z:
        assert z["windows"].shape[1] == WINDOW


def test_prepared_windows_are_standardized(tmp_path):
    """Absolute level is not a drone cue and must not survive preparation."""
    raw = make_raw(tmp_path)
    prepare_windows(raw, tmp_path / "out", window_samples=WINDOW)
    with np.load(tmp_path / "out" / "windows.npz") as z:
        w = z["windows"]
    assert np.allclose(w.mean(axis=1), 0, atol=1e-5)
    assert np.allclose(w.std(axis=1), 1, atol=1e-3)


# ------------------------------------------------------------ splitting


def test_split_is_by_group_never_by_window(tmp_path):
    groups = [f"g{i}" for i in range(10) for _ in range(5)]
    labels = [i % 2 for i in range(10) for _ in range(5)]
    splits = split_groups(groups, labels, 0.2, 0.2, seed=0)
    everywhere = splits["train"] + splits["val"] + splits["test"]
    assert len(everywhere) == len(set(everywhere)) == 10  # each group in exactly one


def test_split_keeps_both_classes_in_every_split():
    groups = [f"g{i}" for i in range(20)]
    labels = [i % 2 for i in range(20)]
    splits = split_groups(groups, labels, 0.2, 0.2, seed=0)
    lookup = dict(zip(groups, labels))
    for name in ("train", "val", "test"):
        present = {lookup[g] for g in splits[name]}
        assert present == {0, 1}, f"{name} lost a class"


def test_split_is_deterministic_for_a_seed():
    groups = [f"g{i}" for i in range(12)]
    labels = [i % 2 for i in range(12)]
    a = split_groups(groups, labels, 0.2, 0.2, seed=7)
    b = split_groups(groups, labels, 0.2, 0.2, seed=7)
    assert a == b


def test_split_rejects_impossible_fractions():
    with pytest.raises(ValueError, match="leave data for training"):
        split_groups(["g0"], [0], 0.6, 0.5, seed=0)


def test_single_group_class_still_trains():
    """A class with one group must land in train rather than vanish."""
    splits = split_groups(["a", "b", "c", "solo"], [0, 0, 0, 1], 0.25, 0.25, seed=0)
    assert "solo" in splits["train"]


# ------------------------------------------------------------- dataset


def test_dataset_yields_spectrogram_and_label(tmp_path):
    raw = make_raw(tmp_path)
    prepare_windows(raw, tmp_path / "out", window_samples=WINDOW)
    ds = AcousticWindowDataset(tmp_path / "out" / "manifest.json", SR, N_FFT, HOP, N_MELS)
    spec, label = ds[0]
    assert spec.shape[0] == 1 and spec.shape[1] == N_MELS
    assert label in (0, 1)
    assert torch.isfinite(spec).all()


def test_dataset_honours_group_filter(tmp_path):
    raw = make_raw(tmp_path)
    manifest = prepare_windows(raw, tmp_path / "out", window_samples=WINDOW)
    keep = sorted({g for g in manifest["group_ids"]})[:2]
    ds = AcousticWindowDataset(
        tmp_path / "out" / "manifest.json", SR, N_FFT, HOP, N_MELS, group_ids=keep
    )
    assert set(ds.window_group_ids()) == set(keep)


def test_dataset_rejects_empty_selection(tmp_path):
    raw = make_raw(tmp_path)
    prepare_windows(raw, tmp_path / "out", window_samples=WINDOW)
    with pytest.raises(ValueError, match="no windows selected"):
        AcousticWindowDataset(
            tmp_path / "out" / "manifest.json", SR, N_FFT, HOP, N_MELS, group_ids=["nope"]
        )


def test_dataset_label_counts_match_manifest(tmp_path):
    raw = make_raw(tmp_path)
    manifest = prepare_windows(raw, tmp_path / "out", window_samples=WINDOW)
    ds = AcousticWindowDataset(tmp_path / "out" / "manifest.json", SR, N_FFT, HOP, N_MELS)
    assert ds.label_counts() == manifest["kept_per_class"]


def test_dataset_labels_align_with_getitem(tmp_path):
    raw = make_raw(tmp_path)
    prepare_windows(raw, tmp_path / "out", window_samples=WINDOW)
    ds = AcousticWindowDataset(tmp_path / "out" / "manifest.json", SR, N_FFT, HOP, N_MELS)
    listed = ds.window_labels()
    for i in range(len(ds)):
        assert ds[i][1] == listed[i]


def test_manifest_records_the_grouping_caveat(tmp_path):
    """The split is a heuristic; the manifest must say so."""
    raw = make_raw(tmp_path)
    manifest = prepare_windows(raw, tmp_path / "out", window_samples=WINDOW)
    assert "row group" in manifest["grouping"]
