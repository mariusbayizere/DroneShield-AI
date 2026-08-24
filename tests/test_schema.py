"""Unit tests for the shared ModalityOutput schema."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.common.schema import ModalityOutput


def test_valid_modality_output_roundtrip():
    out = ModalityOutput(
        modality="RF",
        confidence=0.93,
        class_label="drone_2.4ghz",
        latency_ms=18.4,
        metadata={"band": "2.4GHz"},
    )
    assert out.modality == "rf"  # normalized to lowercase
    assert out.class_label == "drone_2.4ghz"
    assert out.metadata["band"] == "2.4GHz"
    assert out.timestamp > 0


def test_confidence_must_be_in_unit_interval():
    with pytest.raises(ValidationError):
        ModalityOutput(
            modality="acoustic",
            confidence=1.5,
            class_label="single_uav",
            latency_ms=34.0,
        )
    with pytest.raises(ValidationError):
        ModalityOutput(
            modality="acoustic",
            confidence=-0.1,
            class_label="single_uav",
            latency_ms=34.0,
        )


def test_latency_must_be_non_negative():
    with pytest.raises(ValidationError):
        ModalityOutput(
            modality="visual",
            confidence=0.5,
            class_label="quadcopter",
            latency_ms=-1.0,
        )


def test_extra_fields_rejected():
    with pytest.raises(ValidationError):
        ModalityOutput(
            modality="visual",
            confidence=0.5,
            class_label="quadcopter",
            latency_ms=10.0,
            unexpected_field="nope",
        )


def test_default_metadata_is_independent_empty_dict():
    a = ModalityOutput(modality="rf", confidence=0.1, class_label="noise", latency_ms=1.0)
    b = ModalityOutput(modality="rf", confidence=0.1, class_label="noise", latency_ms=1.0)
    a.metadata["x"] = 1
    assert b.metadata == {}
