"""Shared output schema for all detection modalities.

Every detection module (RF, acoustic, visual, and future modules) MUST emit
its results as a `ModalityOutput`. This lets the fusion engine (Layer 4)
consume any modality without per-module glue code.
"""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, Field, field_validator


class ModalityOutput(BaseModel):
    """Canonical output emitted by every detection module.

    Attributes:
        modality: Which sensing modality produced this output, e.g.
            "rf", "acoustic", "visual".
        confidence: Model confidence in `class_label`, in [0, 1].
        class_label: Predicted class (e.g. "drone_2.4ghz", "single_uav",
            "no_uav", "quadcopter").
        timestamp: Unix epoch seconds when the underlying observation was
            captured (not when this object was constructed).
        latency_ms: Measured wall-clock inference latency in milliseconds
            for producing this output (preprocessing + model forward pass).
        metadata: Modality-specific extra fields (e.g. band, bearing_deg,
            bounding_box, snr_db). Free-form but must be JSON-serializable.
    """

    modality: str = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)
    class_label: str = Field(..., min_length=1)
    timestamp: float = Field(default_factory=time.time)
    latency_ms: float = Field(..., ge=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("modality")
    @classmethod
    def _normalize_modality(cls, v: str) -> str:
        return v.strip().lower()

    model_config = {
        "extra": "forbid",
        "json_schema_extra": {
            "example": {
                "modality": "rf",
                "confidence": 0.93,
                "class_label": "drone_2.4ghz",
                "timestamp": 1735000000.123,
                "latency_ms": 18.4,
                "metadata": {"band": "2.4GHz", "snr_db": 12.1},
            }
        },
    }
