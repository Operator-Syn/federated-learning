"""What a command used of the computer, for the ``clock`` part of its last event."""

from __future__ import annotations

import psutil

from ambagai.logging.stopwatch import Stopwatch

_BYTES_PER_MB = 1024 * 1024


def used_so_far(watch: Stopwatch) -> dict[str, object]:
    """Measure time and memory.

    Args:
        watch: started with the command.

    Returns:
        ``seconds`` since the start, ``cpu_seconds`` of this process, which is less when it waited,
        and ``memory_mb`` in use right now.
    """
    process = psutil.Process()
    times = process.cpu_times()
    return {
        "seconds": watch.seconds,
        "cpu_seconds": round(times.user + times.system, 3),
        "memory_mb": round(process.memory_info().rss / _BYTES_PER_MB),
    }
