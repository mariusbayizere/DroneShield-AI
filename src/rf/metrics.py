"""Backwards-compatible re-export of the shared metrics module.

These metrics were written for Phase 1 but are modality-agnostic -- confusion
matrix, P-R-F1, balanced accuracy, binary collapse, group voting -- and
Phase 2 needs the same ones. They now live in `src/common/metrics.py`.

This shim stays because `scripts/eval_rf.py`, the Phase 1 tests, and any
existing analysis import `src.rf.metrics`; moving the module without it would
break reproducibility of results already committed and pushed.
"""

from src.common.metrics import (  # noqa: F401
    binary_presence_report,
    classification_report,
    confusion_matrix,
    format_binary_report,
    format_confusion_matrix,
    format_report,
    segment_vote_report,
)

__all__ = [
    "binary_presence_report",
    "classification_report",
    "confusion_matrix",
    "format_binary_report",
    "format_confusion_matrix",
    "format_report",
    "segment_vote_report",
]
