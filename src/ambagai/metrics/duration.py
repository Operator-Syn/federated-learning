"""Round durations of a run (Ch3 3.5.4, Eq 3.20).

RD(t) itself is worked out while a round is played
(:func:`ambagai.timing.round_time.round_duration`) and stored in the ``duration`` column of
``rounds.parquet``, where figure F-6 finds the value of every round. This module sums up a run's
column.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate

import numpy as np


@dataclass(frozen=True)
class RunDuration:
    """How long the rounds of a run took, in simulated time.

    Attributes:
        mean: the run's round duration, [RD(1) + ... + RD(T)] / T.
        total: the sum, equal to the last ``cum_time`` of ``rounds.parquet``.
        quartiles: the shortest round, the quarter points and the longest round, five numbers.
        share_at_deadline: share of the rounds that lasted until D, because a selected station was
            offline, failed, or needed as long as D.
    """

    mean: float
    total: float
    quartiles: list[float]
    share_at_deadline: float


def summarize_durations(durations: Sequence[float], deadline: float) -> RunDuration:
    """Sum up the durations of a run's rounds.

    With durations 9, 12 and 12 and D = 12, the total is 33, the mean 33 / 3 = 11, and 2 of 3 rounds
    lasted until the deadline.

    Args:
        durations: RD(t) of every round, at least one.
        deadline: D.

    Returns:
        The summary.

    Raises:
        ValueError: when there is no round.
    """
    if not len(durations):
        raise ValueError("a run without rounds has no round duration")
    # Added up in the order of the rounds, as the run log does, so the two totals are the same.
    *_, total = accumulate(durations)
    values = np.asarray(durations, dtype=float)
    return RunDuration(
        mean=float(total) / len(durations),
        total=float(total),
        quartiles=np.quantile(values, [0, 0.25, 0.5, 0.75, 1]).tolist(),
        share_at_deadline=float(np.mean(values >= deadline)),
    )
