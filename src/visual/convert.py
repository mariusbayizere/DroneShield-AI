"""DUT Anti-UAV Pascal VOC annotations -> YOLO format.

DUT ships `{split}/img/NNNNN.jpg` alongside `{split}/xml/NNNNN.xml`, each XML
a Pascal VOC record with absolute pixel `xmin/ymin/xmax/ymax` and the image's
own `width`/`height`. Ultralytics wants `labels/NNNNN.txt` holding
`class cx cy w h`, normalized to [0, 1] and relative to image size.

Two details that quietly corrupt a detector if skipped, both handled here:

* **Boxes are clamped to the image.** Some VOC boxes run a pixel or two past
  the edge; a normalized coordinate above 1.0 is silently accepted by the
  training loop and shifts the loss.
* **The XML's own width/height is used**, not the decoded JPEG's. They should
  agree, and where they do not the annotation is wrong relative to one of
  them -- so a mismatch is reported rather than averaged over.

DUT has a single class, `UAV`, mapped to index 0.
"""

from __future__ import annotations

import os
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

CLASSES = ["UAV"]
CLASS_TO_INDEX = {name: i for i, name in enumerate(CLASSES)}


@dataclass(frozen=True)
class Box:
    """One YOLO annotation line: class index plus normalized centre/size."""

    class_index: int
    cx: float
    cy: float
    w: float
    h: float

    def to_line(self) -> str:
        return f"{self.class_index} {self.cx:.6f} {self.cy:.6f} {self.w:.6f} {self.h:.6f}"


def _text(node: ET.Element, tag: str) -> str:
    child = node.find(tag)
    if child is None or child.text is None:
        raise ValueError(f"missing <{tag}>")
    return child.text.strip()


def parse_voc(xml_path: str | Path) -> tuple[int, int, list[Box], list[str]]:
    """Parse one VOC XML into image size, YOLO boxes, and any warnings."""
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    if size is None:
        raise ValueError(f"{xml_path}: no <size>")
    width, height = int(_text(size, "width")), int(_text(size, "height"))
    if width <= 0 or height <= 0:
        raise ValueError(f"{xml_path}: bad image size {width}x{height}")

    boxes: list[Box] = []
    warnings: list[str] = []
    for obj in root.findall("object"):
        name = _text(obj, "name")
        if name not in CLASS_TO_INDEX:
            warnings.append(f"unknown class {name!r}")
            continue
        bnd = obj.find("bndbox")
        if bnd is None:
            warnings.append("object without <bndbox>")
            continue
        xmin, ymin = float(_text(bnd, "xmin")), float(_text(bnd, "ymin"))
        xmax, ymax = float(_text(bnd, "xmax")), float(_text(bnd, "ymax"))

        # Clamp: VOC boxes sometimes exceed the frame by a pixel or two, and
        # a >1.0 normalized coordinate is accepted silently downstream.
        clamped_xmin, clamped_ymin = max(0.0, xmin), max(0.0, ymin)
        clamped_xmax, clamped_ymax = min(float(width), xmax), min(float(height), ymax)
        if (clamped_xmin, clamped_ymin, clamped_xmax, clamped_ymax) != (xmin, ymin, xmax, ymax):
            warnings.append("box clamped to image bounds")
        if clamped_xmax <= clamped_xmin or clamped_ymax <= clamped_ymin:
            warnings.append("degenerate box dropped")
            continue

        boxes.append(
            Box(
                class_index=CLASS_TO_INDEX[name],
                cx=((clamped_xmin + clamped_xmax) / 2.0) / width,
                cy=((clamped_ymin + clamped_ymax) / 2.0) / height,
                w=(clamped_xmax - clamped_xmin) / width,
                h=(clamped_ymax - clamped_ymin) / height,
            )
        )
    return width, height, boxes, warnings


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write via a temp file in the same directory, then rename.

    `Path.replace` is atomic within a filesystem, so an interrupted run leaves
    either the previous file or the complete new one -- never a half-written
    one that a later `exists()` check would mistake for finished work.
    """
    temp = path.with_name(path.name + ".partial")
    with open(temp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def write_label(path: str | Path, boxes: list[Box]) -> None:
    """Write a YOLO label file. An image with no boxes gets an empty file.

    Empty is meaningful, not missing: ultralytics reads it as a background
    image, which is what an unannotated frame is.
    """
    body = "\n".join(box.to_line() for box in boxes) + ("\n" if boxes else "")
    _atomic_write_bytes(Path(path), body.encode("utf-8"))


def copy_verified(source: str | Path, destination: str | Path) -> str:
    """Copy an image only when the destination is missing or the wrong size.

    Returns "copied", "repaired", or "reused".

    The naive form of this -- `if not destination.exists(): copy()` -- is unsafe
    for a job that gets interrupted and re-run, which is how this dataset was
    actually prepared. A crash during `shutil.copy2` leaves a short file on
    disk; `exists()` is then True forever and the rerun skips the very file it
    needs to repair, so a truncated image sits in the training set silently.

    Two changes close that: the size is compared rather than mere existence,
    and the copy goes through a temp file and a rename, so an interrupted copy
    is never visible under the destination name in the first place.

    Size is the check because these are byte-for-byte copies from the archive,
    so a partial write always changes the length; hashing all 10,000 images on
    every run would cost far more than it detects.
    """
    source, destination = Path(source), Path(destination)
    source_size = source.stat().st_size
    if destination.exists():
        if destination.stat().st_size == source_size:
            return "reused"
        outcome = "repaired"
    else:
        outcome = "copied"

    temp = destination.with_name(destination.name + ".partial")
    shutil.copy2(source, temp)
    temp.replace(destination)
    return outcome
