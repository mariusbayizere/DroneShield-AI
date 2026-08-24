"""Dummy detection module used only to validate the Phase 0 pipeline wiring.

Real modules (src/rf, src/acoustic, src/visual) will implement the same
shape: some processing that ends in a `ModalityOutput`. This one just
fabricates a plausible-looking detection with a fixed latency measurement,
so we can confirm the schema and fusion stub work end to end before any
real model exists.
"""

from __future__ import annotations

import time

from src.common.schema import ModalityOutput


def emit_dummy_detection(modality: str = "dummy", confidence: float = 0.8) -> ModalityOutput:
    """Fabricate a `ModalityOutput` with measured (not hardcoded) latency."""
    start = time.perf_counter()
    # Placeholder "inference": real modules replace this with a model call.
    class_label = "drone" if confidence >= 0.5 else "no_drone"
    latency_ms = (time.perf_counter() - start) * 1000.0
    return ModalityOutput(
        modality=modality,
        confidence=confidence,
        class_label=class_label,
        latency_ms=latency_ms,
        metadata={"source": "phase0_stub"},
    )
