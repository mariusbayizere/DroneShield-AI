"""Sliding time-window buffer for asynchronous modality arrivals.

# SIMULATION DATA -- not field validated (see docs/phase4_fusion.md)

The three layers do not report at the same rate. Measured on this project's
hardware, end to end including preprocessing:

| modality | measured latency |
|---|---|
| acoustic | 3.87 ms |
| rf | 54.4 ms |
| visual | 91.75 ms |

Visual is ~24x acoustic. Blocking a fused decision until the camera reports
would throw away the fact that two other sensors already answered, and would
put the system's response time at the mercy of its slowest element.

So this buffer holds recent `ModalityOutput`s and fuses **whatever arrived
inside a sliding window** (the design document specifies 500 ms). A window
that closes with only rf and acoustic present produces a real fused score over
those two, with the visual weight renormalized away and `missing_terms`
recording what was absent.

## Window membership is decided by the observation timestamp

`ModalityOutput.timestamp` is the time the underlying observation was
*captured*, not when inference finished. That is the correct key: two sensors
observing the same instant belong in the same window even though their results
land tens of milliseconds apart. Buffering on arrival time instead would
scatter one physical event across windows purely because the camera is slow.

This does mean a caller who passes `timestamp=None` (defaulting to "now" at
the end of inference) gets a slightly late timestamp -- 92 ms late for visual.
Real deployments should pass the true capture time; the detectors all accept
it, and `docs/phase4_fusion.md` records this as a caveat of the demo harness
rather than pretending it away.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Callable, Iterable

from src.common.config import Config, load_config
from src.common.schema import ModalityOutput
from src.fusion.engine import FusedThreat, FusionEngine


class SlidingWindowFusion:
    """Buffers asynchronous modality outputs and fuses over a time window."""

    def __init__(
        self,
        engine: FusionEngine | None = None,
        window_ms: float | None = None,
        config: Config | None = None,
        clock: Callable[[], float] = time.time,
    ):
        cfg = config or load_config()
        self.engine = engine or FusionEngine(config=cfg)
        self.window_ms = cfg.fusion.window_ms if window_ms is None else window_ms
        if self.window_ms <= 0:
            raise ValueError(f"window_ms must be positive, got {self.window_ms}")
        # Injectable so tests drive time deterministically instead of sleeping.
        self.clock = clock
        self._buffer: deque[ModalityOutput] = deque()

    # -- ingestion -----------------------------------------------------

    def add(self, output: ModalityOutput) -> None:
        """Add one modality output to the buffer."""
        self._buffer.append(output)

    def extend(self, outputs: Iterable[ModalityOutput]) -> None:
        for output in outputs:
            self.add(output)

    # -- window management ---------------------------------------------

    def window_start(self, now: float | None = None) -> float:
        now = self.clock() if now is None else now
        return now - self.window_ms / 1000.0

    def evict_expired(self, now: float | None = None) -> int:
        """Drop outputs older than the window. Returns how many were dropped.

        Eviction is by observation timestamp, matching window membership.
        """
        cutoff = self.window_start(now)
        dropped = 0
        # The buffer is not necessarily sorted -- a slow modality can append an
        # older observation after a fast one -- so filter rather than popleft.
        kept = deque(o for o in self._buffer if o.timestamp >= cutoff)
        dropped = len(self._buffer) - len(kept)
        self._buffer = kept
        return dropped

    def current_window(self, now: float | None = None) -> list[ModalityOutput]:
        """Outputs whose observation time falls inside the window."""
        cutoff = self.window_start(now)
        return [o for o in self._buffer if o.timestamp >= cutoff]

    def modalities_present(self, now: float | None = None) -> set[str]:
        return {o.modality for o in self.current_window(now)}

    def __len__(self) -> int:
        return len(self._buffer)

    # -- fusion --------------------------------------------------------

    def fuse_now(self, now: float | None = None) -> FusedThreat | None:
        """Fuse everything in the current window without blocking.

        Returns None when the window is empty -- an empty window is *no
        evidence*, which is different from evidence of no drone, and must not
        be reported as a threat score of 0.0.
        """
        now = self.clock() if now is None else now
        self.evict_expired(now)
        window = self.current_window(now)
        if not window:
            return None
        return self.engine.fuse(window, timestamp=now)

    def fuse_when_ready(
        self,
        required: Iterable[str] = (),
        now: float | None = None,
    ) -> FusedThreat | None:
        """Fuse only once `required` modalities are all in the window.

        The deadline-free half of the async contract: a caller that genuinely
        needs the camera can wait for it, while `fuse_now` serves callers that
        would rather have an answer from whoever has reported. Returns None if
        the requirement is unmet -- the caller decides whether to wait again or
        fall back to `fuse_now`.
        """
        now = self.clock() if now is None else now
        required = set(required)
        if required - self.modalities_present(now):
            return None
        return self.fuse_now(now)
