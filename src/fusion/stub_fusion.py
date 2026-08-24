"""Placeholder fusion logic for Phase 0.

This is deliberately trivial: it exists only to prove that a `ModalityOutput`
produced by any detection module can flow into the fusion engine with no
per-module glue code. The real evidence-weighted fusion (T = alpha*R +
beta*A + gamma*V + delta*C_context) is implemented in Phase 4.
"""

from __future__ import annotations

from src.common.schema import ModalityOutput


def stub_fuse(outputs: list[ModalityOutput]) -> float:
    """Average confidence across whatever modalities reported in.

    Not the real fusion formula -- just enough to validate the pipeline
    wiring (module -> schema -> fusion) end to end.
    """
    if not outputs:
        return 0.0
    return sum(o.confidence for o in outputs) / len(outputs)
