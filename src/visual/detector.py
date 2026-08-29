"""Visual detector (Layer 3): an image in, `ModalityOutput` out.

The module fusion talks to. Wraps an ultralytics YOLO model and reports the
wall-clock cost of the whole inference path in `ModalityOutput.latency_ms`.

Unlike RF and acoustic, a detector returns *boxes*, not one class. Fusion
consumes a single presence decision per observation, so this collapses the
detection set the same way `binary_presence_report` collapses the acoustic
classes:

* `class_label` is `drone` if any box clears the confidence threshold, else
  `no_drone` -- the same vocabulary the other two layers emit, so fusion
  needs no per-module glue (project rule 4).
* `confidence` is the highest box score, or `1 - highest` when nothing clears
  the threshold, so it always reads as confidence in the reported label.
* The boxes themselves are preserved in `metadata["detections"]`, because
  discarding localisation would throw away the one thing this layer can
  contribute that RF and acoustic cannot.

`VisualDetector.pretrained()` loads COCO-pretrained YOLOv8 for latency
benchmarking and plumbing tests. It is tagged
`metadata["weights"] = "coco_pretrained_not_finetuned"` -- COCO has no drone
class, so its predictions on this task are meaningless and must never be
reported as detection performance.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from src.common.config import Config, load_config
from src.common.schema import ModalityOutput

MODALITY = "visual"
CLASSES = ["no_drone", "drone"]


class VisualDetector:
    """Runs a YOLO drone detector and emits `ModalityOutput`."""

    def __init__(
        self,
        model,
        imgsz: int,
        conf_threshold: float,
        weights_source: str = "unknown",
        class_names: dict[int, str] | None = None,
    ):
        self.model = model
        self.imgsz = imgsz
        self.conf_threshold = conf_threshold
        self.weights_source = weights_source
        self.class_names = class_names or {0: "UAV"}

    @classmethod
    def from_checkpoint(
        cls, path: str | Path, config: Config | None = None
    ) -> "VisualDetector":
        from ultralytics import YOLO

        cfg = (config or load_config()).visual
        model = YOLO(str(path))
        return cls(
            model=model,
            imgsz=cfg.input_size,
            conf_threshold=cfg.conf_threshold,
            weights_source=str(path),
            class_names=dict(getattr(model, "names", {0: "UAV"})),
        )

    @classmethod
    def pretrained(cls, config: Config | None = None) -> "VisualDetector":
        """COCO-pretrained YOLOv8, for latency benchmarks only.

        COCO has no drone class; anything this predicts about drones is
        noise, and the weights tag says so.
        """
        from ultralytics import YOLO

        cfg = (config or load_config()).visual
        model = YOLO(f"{cfg.model_name}.pt")
        return cls(
            model=model,
            imgsz=cfg.input_size,
            conf_threshold=cfg.conf_threshold,
            weights_source="coco_pretrained_not_finetuned",
            class_names=dict(getattr(model, "names", {})),
        )

    def predict_boxes(self, image) -> list[dict[str, Any]]:
        """Run the model and return boxes above the confidence threshold."""
        results = self.model.predict(
            image, imgsz=self.imgsz, conf=self.conf_threshold,
            device="cpu", verbose=False,
        )
        detections: list[dict[str, Any]] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for xyxy, conf, cls in zip(
                boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()
            ):
                detections.append(
                    {
                        "xyxy": [round(float(v), 2) for v in xyxy],
                        "confidence": float(conf),
                        "class": self.class_names.get(int(cls), str(int(cls))),
                    }
                )
        return detections

    def detect(
        self,
        image,
        timestamp: float | None = None,
        source: str | None = None,
    ) -> ModalityOutput:
        """Classify one image for drone presence and emit a `ModalityOutput`.

        Args:
            image: anything ultralytics accepts -- path, numpy array, PIL image.
            timestamp: capture time in epoch seconds; fusion aligns modalities
                on this field, so pass a real one when you have it.
            source: optional identifier (filename, camera id) for metadata.
        """
        start = time.perf_counter()
        detections = self.predict_boxes(image)
        latency_ms = (time.perf_counter() - start) * 1000.0

        if detections:
            best = max(d["confidence"] for d in detections)
            label, confidence = "drone", best
        else:
            # No box cleared the threshold: report confidence in *absence*.
            label, confidence = "no_drone", 1.0 - self.conf_threshold

        metadata: dict[str, Any] = {
            "weights": self.weights_source,
            "imgsz": self.imgsz,
            "conf_threshold": self.conf_threshold,
            "n_detections": len(detections),
            "detections": detections,
            # P(drone present) for fusion: the best surviving box score, or 0.0
            # when nothing cleared the threshold. NOT `confidence`, which for a
            # `no_drone` verdict reports confidence in ABSENCE.
            #
            # 0.0 is a floor, not a calibrated zero: boxes below
            # `conf_threshold` were already discarded by `predict_boxes`, so a
            # weak-but-real detection is deliberately not carried through.
            "presence_probability": (
                max(d["confidence"] for d in detections) if detections else 0.0
            ),
        }
        if source is not None:
            metadata["source"] = source
        if isinstance(image, np.ndarray):
            metadata["image_shape"] = list(image.shape)

        return ModalityOutput(
            modality=MODALITY,
            confidence=float(np.clip(confidence, 0.0, 1.0)),
            class_label=label,
            timestamp=time.time() if timestamp is None else timestamp,
            latency_ms=latency_ms,
            metadata=metadata,
        )
