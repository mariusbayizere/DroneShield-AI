"""Phase 0 end-to-end pipeline test: dummy module -> schema -> stub fusion.

This is not a real accuracy test -- it exists to prove the plumbing works:
any module that emits a `ModalityOutput` can be consumed by the fusion layer
without module-specific glue code.
"""

from __future__ import annotations

import pytest

from src.common.dummy_emitter import emit_dummy_detection
from src.common.schema import ModalityOutput
from src.fusion.stub_fusion import stub_fuse


def test_dummy_module_emits_valid_schema():
    out = emit_dummy_detection(modality="rf", confidence=0.8)
    assert isinstance(out, ModalityOutput)
    assert out.modality == "rf"
    assert out.latency_ms >= 0.0


def test_stub_fusion_consumes_dummy_outputs_no_glue_code():
    outputs = [
        emit_dummy_detection(modality="rf", confidence=0.8),
        emit_dummy_detection(modality="acoustic", confidence=0.6),
        emit_dummy_detection(modality="visual", confidence=0.4),
    ]
    fused = stub_fuse(outputs)
    assert 0.0 <= fused <= 1.0
    assert fused == pytest.approx(0.6)


def test_stub_fusion_empty_input():
    assert stub_fuse([]) == 0.0
