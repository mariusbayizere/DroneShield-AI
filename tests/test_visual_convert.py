"""Tests for DUT Anti-UAV Pascal VOC -> YOLO conversion.

The clamping and normalization tests matter because both failure modes are
silent: a normalized coordinate above 1.0 is accepted by the training loop
and skews the loss rather than raising.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.visual.convert import CLASSES, Box, copy_verified, parse_voc, write_label

VOC_TEMPLATE = """<annotation>
  <folder>val</folder>
  <filename>{filename}</filename>
  <size><width>{width}</width><height>{height}</height><depth>3</depth></size>
  <segmented>0</segmented>
  {objects}
</annotation>
"""
OBJECT_TEMPLATE = """<object>
    <name>{name}</name><pose>Unspecified</pose><truncated>0</truncated><difficult>0</difficult>
    <bndbox><xmin>{xmin}</xmin><ymin>{ymin}</ymin><xmax>{xmax}</xmax><ymax>{ymax}</ymax></bndbox>
  </object>"""


def write_voc(tmp_path, width=500, height=400, objects=((0, 0, 100, 80, "UAV"),), name="a.xml"):
    body = "\n  ".join(
        OBJECT_TEMPLATE.format(name=o[4], xmin=o[0], ymin=o[1], xmax=o[2], ymax=o[3])
        for o in objects
    )
    path = tmp_path / name
    path.write_text(VOC_TEMPLATE.format(filename="a.jpg", width=width, height=height,
                                        objects=body))
    return path


def test_single_class_is_uav():
    assert CLASSES == ["UAV"]


def test_normalizes_to_centre_and_size():
    """Hand-checked against the real 00001.xml: 527x300, box 258,52..370,122."""
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        path = write_voc(Path(d), 527, 300, ((258, 52, 370, 122, "UAV"),))
        _, _, boxes, _ = parse_voc(path)
    assert len(boxes) == 1
    box = boxes[0]
    assert box.cx == pytest.approx((258 + 370) / 2 / 527)
    assert box.cy == pytest.approx((52 + 122) / 2 / 300)
    assert box.w == pytest.approx((370 - 258) / 527)
    assert box.h == pytest.approx((122 - 52) / 300)


def test_all_coordinates_stay_in_unit_range(tmp_path):
    path = write_voc(tmp_path, 640, 480, ((10, 20, 630, 470, "UAV"),))
    _, _, boxes, _ = parse_voc(path)
    for value in (boxes[0].cx, boxes[0].cy, boxes[0].w, boxes[0].h):
        assert 0.0 <= value <= 1.0


def test_out_of_bounds_box_is_clamped_and_reported(tmp_path):
    """VOC boxes sometimes exceed the frame; >1.0 normalized is accepted
    silently downstream, so it must be clamped and surfaced."""
    path = write_voc(tmp_path, 100, 100, ((-5, -5, 120, 120, "UAV"),))
    _, _, boxes, warnings = parse_voc(path)
    assert boxes[0].cx == pytest.approx(0.5) and boxes[0].w == pytest.approx(1.0)
    assert any("clamped" in w for w in warnings)


def test_degenerate_box_is_dropped_not_emitted(tmp_path):
    path = write_voc(tmp_path, 100, 100, ((50, 50, 50, 60, "UAV"),))
    _, _, boxes, warnings = parse_voc(path)
    assert boxes == []
    assert any("degenerate" in w for w in warnings)


def test_unknown_class_is_skipped_with_a_warning(tmp_path):
    path = write_voc(tmp_path, 100, 100, ((10, 10, 20, 20, "bird"),))
    _, _, boxes, warnings = parse_voc(path)
    assert boxes == []
    assert any("bird" in w for w in warnings)


def test_multiple_objects_all_convert(tmp_path):
    path = write_voc(tmp_path, 200, 200,
                     ((10, 10, 50, 50, "UAV"), (100, 100, 150, 150, "UAV")))
    _, _, boxes, _ = parse_voc(path)
    assert len(boxes) == 2


def test_image_size_is_returned(tmp_path):
    path = write_voc(tmp_path, 321, 234)
    width, height, _, _ = parse_voc(path)
    assert (width, height) == (321, 234)


def test_bad_image_size_raises(tmp_path):
    path = write_voc(tmp_path, 0, 100)
    with pytest.raises(ValueError, match="bad image size"):
        parse_voc(path)


def test_line_format_is_yolo(tmp_path):
    path = write_voc(tmp_path, 100, 100, ((0, 0, 50, 50, "UAV"),))
    _, _, boxes, _ = parse_voc(path)
    parts = boxes[0].to_line().split()
    assert len(parts) == 5 and parts[0] == "0"
    assert all(0.0 <= float(p) <= 1.0 for p in parts[1:])


def test_write_label_roundtrips(tmp_path):
    out = tmp_path / "a.txt"
    write_label(out, [Box(0, 0.5, 0.5, 0.2, 0.2)])
    assert out.read_text().strip() == "0 0.500000 0.500000 0.200000 0.200000"


def test_empty_label_file_is_written_for_background_images(tmp_path):
    """An image with no boxes is a background example, not a missing label."""
    out = tmp_path / "empty.txt"
    write_label(out, [])
    assert out.exists() and out.read_text() == ""


# --- resume safety -------------------------------------------------------
#
# These cover the crash-and-rerun path. `prepare_dut.py` originally skipped a
# copy whenever the destination existed, which meant a file truncated by an
# interrupted run was never repaired -- it stayed in the training set at the
# wrong length forever.


def test_copy_verified_copies_a_missing_file(tmp_path):
    source = tmp_path / "src.jpg"
    source.write_bytes(b"\xff\xd8payload\xff\xd9")
    destination = tmp_path / "dst.jpg"
    assert copy_verified(source, destination) == "copied"
    assert destination.read_bytes() == source.read_bytes()


def test_copy_verified_reuses_an_identical_file(tmp_path):
    source = tmp_path / "src.jpg"
    source.write_bytes(b"same")
    destination = tmp_path / "dst.jpg"
    destination.write_bytes(b"same")
    assert copy_verified(source, destination) == "reused"


def test_copy_verified_repairs_a_truncated_destination(tmp_path):
    """The regression this exists for: a short file must not be skipped."""
    source = tmp_path / "src.jpg"
    source.write_bytes(b"\xff\xd8" + b"x" * 500 + b"\xff\xd9")
    destination = tmp_path / "dst.jpg"
    destination.write_bytes(b"\xff\xd8" + b"x" * 120)  # interrupted mid-copy

    assert copy_verified(source, destination) == "repaired"
    assert destination.read_bytes() == source.read_bytes()


def test_copy_verified_leaves_no_partial_behind(tmp_path):
    source = tmp_path / "src.jpg"
    source.write_bytes(b"bytes")
    copy_verified(source, tmp_path / "dst.jpg")
    assert list(tmp_path.glob("*.partial")) == []


def test_copy_verified_never_exposes_a_half_written_destination(tmp_path):
    """The destination name must only ever point at a complete file.

    Simulated by failing the copy partway: the destination must be untouched
    rather than holding a prefix of the new bytes.
    """
    import shutil as shutil_module

    source = tmp_path / "src.jpg"
    source.write_bytes(b"new-and-longer-content")
    destination = tmp_path / "dst.jpg"
    destination.write_bytes(b"old")

    real_copy = shutil_module.copy2

    def exploding_copy(src, dst, *args, **kwargs):
        Path(dst).write_bytes(b"new-and-")  # partial write, then crash
        raise OSError("simulated interruption")

    shutil_module.copy2 = exploding_copy
    try:
        with pytest.raises(OSError):
            copy_verified(source, destination)
    finally:
        shutil_module.copy2 = real_copy

    assert destination.read_bytes() == b"old"
    assert copy_verified(source, destination) == "repaired"
    assert destination.read_bytes() == source.read_bytes()


def test_write_label_leaves_no_partial_behind(tmp_path):
    out = tmp_path / "a.txt"
    write_label(out, [Box(0, 0.5, 0.5, 0.2, 0.2)])
    assert list(tmp_path.glob("*.partial")) == []


def test_write_label_overwrites_an_existing_file_completely(tmp_path):
    out = tmp_path / "a.txt"
    write_label(out, [Box(0, 0.5, 0.5, 0.2, 0.2), Box(0, 0.1, 0.1, 0.1, 0.1)])
    write_label(out, [])
    assert out.read_text() == ""
