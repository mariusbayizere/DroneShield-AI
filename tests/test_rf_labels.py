"""BUI decoding and task label mapping (src/rf/labels.py)."""

from __future__ import annotations

import pytest

from src.rf.labels import (
    NO_DRONE_LABEL,
    TASKS,
    canonical_label_order,
    decode_bui,
    label_for_bui,
    order_labels,
)


def test_background_bui_has_no_drone():
    info = decode_bui("00000")
    assert info.drone_present is False
    assert info.model is None
    assert info.mode_index is None
    assert info.mode_name is None


@pytest.mark.parametrize(
    "bui,model,mode_index",
    [
        ("10000", "bebop", 1),
        ("10001", "bebop", 2),
        ("10010", "bebop", 3),
        ("10011", "bebop", 4),
        ("10100", "ar", 1),
        ("10111", "ar", 4),
        ("11000", "phantom", 1),
    ],
)
def test_decode_known_buis(bui, model, mode_index):
    info = decode_bui(bui)
    assert info.drone_present is True
    assert info.model == model
    assert info.mode_index == mode_index


def test_decode_matches_paper_example():
    """Data-in-Brief example: BUI 11010 is 'Phantom drone, flight mode 3'."""
    info = decode_bui("11010")
    assert info.model == "phantom"
    assert info.mode_index == 3


@pytest.mark.parametrize("bad", ["", "0000", "000000", "10002", "abcde", "1101"])
def test_decode_rejects_malformed_bui(bad):
    with pytest.raises(ValueError):
        decode_bui(bad)


def test_decode_rejects_undefined_model_bits():
    # Bits '11' name a fourth drone model; the dataset defines only three.
    with pytest.raises(ValueError, match="undefined drone-model bits"):
        decode_bui("11100")


def test_binary_task_collapses_all_drones():
    assert label_for_bui("00000", "binary") == NO_DRONE_LABEL
    for bui in ("10000", "10011", "10100", "11000"):
        assert label_for_bui(bui, "binary") == "drone"


def test_drone_type_task():
    assert label_for_bui("00000", "drone_type") == NO_DRONE_LABEL
    assert label_for_bui("10010", "drone_type") == "bebop"
    assert label_for_bui("10101", "drone_type") == "ar"
    assert label_for_bui("11000", "drone_type") == "phantom"


def test_flight_mode_task_is_model_and_mode():
    assert label_for_bui("10000", "flight_mode") == "bebop_connected"
    assert label_for_bui("10001", "flight_mode") == "bebop_hovering"
    assert label_for_bui("10010", "flight_mode") == "bebop_flying"
    assert label_for_bui("10011", "flight_mode") == "bebop_flying_video"
    assert label_for_bui("00000", "flight_mode") == NO_DRONE_LABEL


def test_unknown_task_rejected():
    with pytest.raises(ValueError, match="Unknown task"):
        label_for_bui("10000", "not_a_task")


@pytest.mark.parametrize("task", TASKS)
def test_canonical_order_starts_with_no_drone_and_is_unique(task):
    order = canonical_label_order(task)
    assert order[0] == NO_DRONE_LABEL
    assert len(order) == len(set(order))


def test_order_labels_follows_canonical_order_not_alphabetical():
    observed = {"phantom", "no_drone", "ar", "bebop"}
    assert order_labels(observed, "drone_type") == ["no_drone", "bebop", "ar", "phantom"]


def test_order_labels_puts_unknown_labels_last():
    ordered = order_labels({"zebra", "bebop", "no_drone"}, "drone_type")
    assert ordered == ["no_drone", "bebop", "zebra"]


def test_every_canonical_flight_mode_label_is_reachable():
    """Each BUI the dataset can contain maps into the canonical label list."""
    order = set(canonical_label_order("flight_mode"))
    for model_bits in ("00", "01", "10"):
        for mode_bits in ("00", "01", "10", "11"):
            assert label_for_bui(f"1{model_bits}{mode_bits}", "flight_mode") in order
