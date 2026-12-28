"""Keep signals that are meant for the run away from Ray's processes.

Ctrl+C in a terminal, ``timeout`` and some job schedulers send their signal to a whole group of
processes: the run and everything it started. Ray leaves Ctrl+C aside, but the stop signal ends its
processes at the same moment as it reaches the run. Flower can then wait forever for a station's
answer that nobody is left to pass on. After a minute Ray ends the program from inside, before the
log says why the run stopped and before its temporary folders are deleted.

So Ray's processes get a group of their own here. The signal reaches only the run, which ends them
in its usual order (:mod:`ambagai.engine.flower.ending`). That goes for a closed terminal too: its
signal no longer ends Ray's processes, so the run has to live long enough to do it.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial


@contextmanager
def ray_in_its_own_group() -> Iterator[None]:
    """Have Ray start its processes in groups of their own inside the block.

    Ray does this by itself on Windows, and only where the system ends its processes when the run
    dies. That holds for Linux too. On macOS a helper of Ray does it, which finds the processes by
    their group, so nothing is changed there.
    """
    if sys.platform != "linux":
        yield
        return
    from ray._private import services

    # Ray has no setting for this. Its version is locked, and a test sees when this stops working.
    before = services.ConsolePopen
    services.ConsolePopen = partial(before, process_group=0)  # type: ignore[assignment]
    try:
        yield
    finally:
        services.ConsolePopen = before
