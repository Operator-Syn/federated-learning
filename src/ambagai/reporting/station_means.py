"""Average the values of single stations over the seeds of a scenario, for the station figures."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from ambagai.logging.finished_run import FinishedRun
from ambagai.reporting.run_groups import GroupError


def common_tiers(runs: Sequence[FinishedRun]) -> list[str]:
    """Return the tier of every station, which must be the same in every run.

    Args:
        runs: the runs of a scenario.

    Returns:
        The tiers by position.

    Raises:
        GroupError: when the tiers were drawn anew for each seed (``tiers.assignment: random``).
            A station then has no tier of its own that a mean over seeds could be coloured with.
    """
    first = runs[0].tiers
    if any(run.tiers != first for run in runs):
        raise GroupError("the stations change their tier from seed to seed in these runs")
    return first


def station_means(runs: Sequence[FinishedRun], field: str) -> NDArray[np.float64]:
    """Average a field with one value per station over the seeds.

    Args:
        runs: the runs of a scenario.
        field: a field of ``summary.json`` with 47 values, for example ``u``.

    Returns:
        One mean per station; NaN for a station without a value, such as one without test months.
    """
    values = np.array([run.summary[field] for run in runs], dtype=float)
    return values.mean(axis=0)
