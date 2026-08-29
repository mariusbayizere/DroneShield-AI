"""Tests for the sliding-window buffer's async behaviour specifically.

Time is injected via `clock`, never slept on, so these are deterministic.

SIMULATION ONLY -- exercises buffering logic, not detection performance.
"""

from __future__ import annotations

import pytest

from src.common.schema import ModalityOutput
from src.fusion.buffer import SlidingWindowFusion
from src.fusion.context import NullContext
from src.fusion.engine import FusionEngine

T0 = 1_700_000_000.0


def out(modality: str, presence: float, offset_ms: float = 0.0) -> ModalityOutput:
    return ModalityOutput(
        modality=modality, confidence=0.5, class_label="drone",
        timestamp=T0 + offset_ms / 1000.0, latency_ms=1.0,
        metadata={"presence_probability": presence},
    )


def buffer(window_ms: float = 500.0, now: float = T0) -> SlidingWindowFusion:
    return SlidingWindowFusion(
        engine=FusionEngine(alpha=0.35, beta=0.25, gamma=0.30, delta=0.10,
                            context_provider=NullContext()),
        window_ms=window_ms, clock=lambda: now,
    )


# --- window membership --------------------------------------------------


def test_output_inside_window_is_included():
    b = buffer(); b.add(out("rf", 0.8, offset_ms=-200))
    assert b.modalities_present() == {"rf"}


def test_output_older_than_window_is_excluded():
    b = buffer(); b.add(out("rf", 0.8, offset_ms=-800))
    assert b.modalities_present() == set()


def test_boundary_output_exactly_at_window_edge_is_included():
    b = buffer(window_ms=500.0); b.add(out("rf", 0.8, offset_ms=-500))
    assert b.modalities_present() == {"rf"}


def test_window_length_is_configurable():
    b = buffer(window_ms=1000.0); b.add(out("rf", 0.8, offset_ms=-800))
    assert b.modalities_present() == {"rf"}


def test_zero_or_negative_window_is_rejected():
    with pytest.raises(ValueError):
        SlidingWindowFusion(window_ms=0.0)


# --- eviction -----------------------------------------------------------


def test_evict_expired_drops_only_stale_entries():
    b = buffer()
    b.extend([out("rf", 0.9, offset_ms=-900), out("acoustic", 0.5, offset_ms=-100)])
    assert b.evict_expired() == 1
    assert len(b) == 1


def test_eviction_handles_out_of_order_arrival():
    """A slow modality appends an OLDER observation after a fast one.

    Visual takes ~92 ms and acoustic ~4 ms, so the buffer is not sorted by
    timestamp. Eviction must filter, not pop from the front.
    """
    b = buffer()
    b.add(out("acoustic", 0.5, offset_ms=-50))    # fast, recent
    b.add(out("visual", 0.9, offset_ms=-900))     # slow, stale observation
    b.add(out("rf", 0.7, offset_ms=-100))
    assert b.evict_expired() == 1
    assert b.modalities_present() == {"acoustic", "rf"}


def test_eviction_is_idempotent():
    b = buffer(); b.add(out("rf", 0.9, offset_ms=-900))
    assert b.evict_expired() == 1
    assert b.evict_expired() == 0


# --- fusing without blocking -------------------------------------------


def test_fuses_whatever_arrived_without_waiting_for_the_slowest():
    """The core async requirement: don't block on visual (~92 ms)."""
    b = buffer()
    b.extend([out("rf", 0.85), out("acoustic", 0.90)])
    fused = b.fuse_now()
    assert fused is not None
    assert set(fused.present_terms) == {"rf", "acoustic"}
    assert "visual" in fused.missing_terms


def test_empty_window_returns_none_not_a_zero_threat():
    """No evidence differs from evidence of no drone."""
    assert buffer().fuse_now() is None


def test_window_that_expired_entirely_returns_none():
    b = buffer(); b.add(out("rf", 0.99, offset_ms=-900))
    assert b.fuse_now() is None


def test_stale_modality_does_not_contribute():
    b = buffer()
    b.extend([out("rf", 0.99, offset_ms=-800), out("acoustic", 0.20)])
    fused = b.fuse_now()
    assert fused.present_terms == ["acoustic"]
    assert fused.threat_score == pytest.approx(0.20)


def test_late_visual_arrival_changes_the_next_fusion():
    """Sequence: fuse early on rf+acoustic, then the camera lands."""
    b = buffer()
    b.extend([out("rf", 0.85), out("acoustic", 0.90)])
    early = b.fuse_now()
    b.add(out("visual", 0.10, offset_ms=-92))
    late = b.fuse_now()
    assert "visual" in late.present_terms
    assert late.threat_score < early.threat_score


# --- fuse_when_ready ----------------------------------------------------


def test_fuse_when_ready_waits_for_required_modality():
    b = buffer(); b.add(out("acoustic", 0.9))
    assert b.fuse_when_ready(required={"visual"}) is None


def test_fuse_when_ready_fires_once_requirement_met():
    b = buffer(); b.extend([out("acoustic", 0.9), out("visual", 0.8)])
    fused = b.fuse_when_ready(required={"visual"})
    assert fused is not None and "visual" in fused.present_terms


def test_fuse_when_ready_with_no_requirement_matches_fuse_now():
    b = buffer(); b.add(out("rf", 0.6))
    assert b.fuse_when_ready().threat_score == pytest.approx(b.fuse_now().threat_score)


def test_required_modality_that_went_stale_does_not_count():
    b = buffer()
    b.extend([out("visual", 0.9, offset_ms=-900), out("acoustic", 0.5)])
    assert b.fuse_when_ready(required={"visual"}) is None


# --- ordering and duplicates -------------------------------------------


def test_duplicate_modality_in_window_uses_most_recent():
    b = buffer()
    b.extend([out("acoustic", 0.20, offset_ms=-300), out("acoustic", 0.90)])
    assert b.fuse_now().threat_score == pytest.approx(0.90)


def test_buffer_length_counts_raw_entries_not_modalities():
    b = buffer()
    b.extend([out("acoustic", 0.2), out("acoustic", 0.3), out("rf", 0.4)])
    assert len(b) == 3
    assert b.modalities_present() == {"acoustic", "rf"}


def test_clock_advance_expires_the_window():
    """One buffer, time moving forward: entries fall out as `now` advances."""
    b = SlidingWindowFusion(
        engine=FusionEngine(context_provider=NullContext()),
        window_ms=500.0, clock=lambda: T0)
    b.add(out("rf", 0.9))
    assert b.fuse_now(now=T0 + 0.2) is not None
    assert b.fuse_now(now=T0 + 0.9) is None
