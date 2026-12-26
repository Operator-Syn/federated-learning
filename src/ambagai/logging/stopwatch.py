"""Measure real time for the ``clock`` part of an event."""

from __future__ import annotations

import time


class Stopwatch:
    """Counts seconds from its creation. The results of a run never depend on it."""

    def __init__(self) -> None:
        """Start counting."""
        self._started = time.perf_counter()

    @property
    def seconds(self) -> float:
        """Seconds since the start, to the millisecond."""
        return round(time.perf_counter() - self._started, 3)
