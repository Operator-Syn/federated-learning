"""Decide how many runs go side by side on this computer.

One run cannot use many cores well: its rounds come one after another, and in most rounds ten
stations train for a few milliseconds each. So an experiment gets faster by doing several runs at
once. Measured on Dec 27, 2026 on four cores, runs of 150 rounds on Flower:

====================================  ==================
four runs one after another, 4 workers  about 160 seconds
two at once, 2 workers each             87 seconds
four at once, 1 worker each             62 seconds
====================================  ==================

The results are the same in every case. What limits the number is the memory: a Flower run is a
dozen processes. A computer that runs out of it kills a run, so the free memory counts too.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import psutil

from ambagai.logging.events import log_event

_LOG = logging.getLogger(__name__)

_GB = 1024**3
# ASSUMPTION: the most that one run takes, a little above what was measured with one worker (0.9 GB
# on native and 2.0 GB on Flower, all processes together).
_GB_PER_RUN = {"native": 1.0, "flower": 2.2}
_GB_OF_ANOTHER_ENGINE = 2.2
# Left alone for the other programs of a person who goes on working.
_GB_TO_SPARE = 1.5
# With a single run the other cores are free. A third worker no longer made it faster.
_WORKERS_OF_A_SINGLE_RUN = 2


@dataclass(frozen=True)
class Computer:
    """What counts for the number of runs.

    Attributes:
        cores: real cores; two threads of one core share what the training needs.
        free_gb: memory that programs can still get.
    """

    cores: int
    free_gb: float


def this_computer() -> Computer:
    """Look at the computer.

    Returns:
        Its cores and the memory that is free right now.
    """
    cores = psutil.cpu_count(logical=False) or psutil.cpu_count() or 1
    return Computer(cores, psutil.virtual_memory().available / _GB)


def runs_at_once(asked: int | None, engine: str, computer: Computer | None = None) -> int:
    """Decide how many runs go side by side.

    With 8 cores and 11 GB free, Flower gets the smaller of 8 - 1 = 7 and (11 - 1.5) / 2.2 = 4.3,
    so 4 runs at once.

    Args:
        asked: the number the user gave, or None.
        engine: ``engine.name``.
        computer: the computer; this one by default.

    Returns:
        The user's number, or as many as the cores less one and the free memory allow, at least 1.
    """
    found = computer or this_computer()
    need = _GB_PER_RUN.get(engine, _GB_OF_ANOTHER_ENGINE)
    fit = int((found.free_gb - _GB_TO_SPARE) / need)
    chosen = asked or max(1, min(found.cores - 1, fit))
    log_event(
        _LOG,
        "runs_at_once",
        f"up to {chosen} runs at once",
        chosen=chosen,
        asked=asked,
        engine=engine,
        gb_per_run=need,
        clock={"cores": found.cores, "free_gb": round(found.free_gb, 1), "fit_in_memory": fit},
    )
    return chosen


def workers_per_run(runs: int, computer: Computer | None = None) -> int:
    """Decide how many processes train stations inside one run (``engine.workers``).

    Args:
        runs: how many runs go side by side.
        computer: the computer; this one by default.

    Returns:
        One when runs go side by side, and up to two when there is a single one.
    """
    if runs > 1:
        return 1
    return min(_WORKERS_OF_A_SINGLE_RUN, max(1, (computer or this_computer()).cores - 1))
