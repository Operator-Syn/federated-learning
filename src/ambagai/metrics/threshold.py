"""Time to the accuracy threshold tau (Ch3 3.5.3, Eq 3.19).

tau comes from the baseline's S0 runs, so it exists only after those runs are finished
(:mod:`ambagai.metrics.tau_file` stores it). The time a run needs to reach it is therefore worked
out from the run's rounds afterwards, never during the run.

Runs that never reach tau have no time. They are reported apart, with the share of runs that did
reach it, and a pair with such a run is left out of the paired test (``ASSUMPTION``, plan chapter
10). This module needs no other package.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate


class ThresholdError(ValueError):
    """A threshold or a time to it cannot be worked out from these numbers."""


@dataclass(frozen=True)
class ThresholdTime:
    """When a run first reached tau.

    Attributes:
        round: the first round whose validation balanced accuracy is at or above tau, or None when
            there is none.
        time: simulated time from the start of the run to the end of that round, or None.
    """

    round: int | None
    time: float | None

    @property
    def reached(self) -> bool:
        """Whether the run reached tau."""
        return self.round is not None


@dataclass(frozen=True)
class PairedTimes:
    """The times of two approaches on the same seeds, ready for a paired test.

    Attributes:
        first: times of the first approach, only for the pairs that were kept.
        second: times of the second approach, in the same order.
        dropped: how many pairs were left out because at least one run never reached tau.
    """

    first: list[float]
    second: list[float]
    dropped: int


NEVER = ThresholdTime(round=None, time=None)


def _check_scores(scores: Sequence[float]) -> None:
    """Check that there is at least one score and that each is a balanced accuracy.

    Raises:
        ThresholdError: when there is none, or one is not from 0 to 1.
    """
    if not scores:
        raise ThresholdError("tau needs the final validation score of at least one run")
    if not all(0 <= score <= 1 for score in scores):
        raise ThresholdError(f"a balanced accuracy is from 0 to 1, got {list(scores)}")


def reference_threshold(final_val_ba: Sequence[float], fraction: float) -> float:
    """Return tau (Eq 3.19).

        tau = 0.9 * BA_base

    BA_base is the mean of the baseline's final validation balanced accuracy under S0 over the
    seeds. With two seeds that end at 0.68 and 0.72, BA_base = (0.68 + 0.72) / 2 = 0.70 and
    tau = 0.9 x 0.70 = 0.63.

    Args:
        final_val_ba: one final validation balanced accuracy per seed.
        fraction: ``metrics.threshold_fraction``, 0.9 in Ch3.

    Returns:
        tau.

    Raises:
        ThresholdError: when there is no score, or one is not from 0 to 1.
    """
    _check_scores(final_val_ba)
    return fraction * math.fsum(final_val_ba) / len(final_val_ba)


def _reaches(score: float | None, tau: float) -> bool:
    """Whether a round reached tau. A round that was not scored did not, None and NaN alike."""
    return score is not None and score >= tau


def time_to_threshold(
    val_ba: Sequence[float | None], durations: Sequence[float], tau: float
) -> ThresholdTime:
    """Find the first round at or above tau and the simulated time until its end.

        time = RD(1) + RD(2) + ... + RD(first round with BA(t) >= tau)

    With scores 0.40, 0.65 and 0.60, durations 9, 12 and 8 and tau = 0.63, round 2 is the first to
    reach tau and the time is 9 + 12 = 21. That round 3 falls below tau again changes nothing.

    Args:
        val_ba: validation balanced accuracy after every round; None or NaN where a round was not
            scored (``metrics.eval_every`` above 1).
        durations: RD(t) of every round, in the same order.
        tau: the threshold.

    Returns:
        The round and the time, or :data:`NEVER`.

    Raises:
        ThresholdError: when the two lists differ in length.
    """
    if len(val_ba) != len(durations):
        raise ThresholdError(f"got {len(val_ba)} scores for {len(durations)} round durations")
    # Added up in the order of the rounds, as the run log does, so both show the same time.
    elapsed = accumulate(durations)
    for number, (score, time) in enumerate(zip(val_ba, elapsed, strict=True), start=1):
        if _reaches(score, tau):
            return ThresholdTime(round=number, time=float(time))
    return NEVER


def share_reached(times: Sequence[ThresholdTime]) -> float:
    """Return the share of runs that reached tau: 8 of 10 runs give 8 / 10 = 0.80.

    Args:
        times: one entry per run.

    Returns:
        The share, from 0 to 1.

    Raises:
        ThresholdError: when there is no run.
    """
    if not times:
        raise ThresholdError("the share of runs that reached tau needs at least one run")
    return sum(time.reached for time in times) / len(times)


def pair_times(first: Sequence[ThresholdTime], second: Sequence[ThresholdTime]) -> PairedTimes:
    """Keep the pairs in which both runs reached tau, and count the others.

    Args:
        first: one entry per seed for one approach.
        second: the same seeds, in the same order, for the other approach.

    Returns:
        The times of the kept pairs and how many pairs were dropped.

    Raises:
        ThresholdError: when the two lists differ in length, because they are then not pairs.
    """
    if len(first) != len(second):
        raise ThresholdError(f"cannot pair {len(first)} runs with {len(second)}")
    kept = [
        (one.time, other.time)
        for one, other in zip(first, second, strict=True)
        if one.time is not None and other.time is not None
    ]
    return PairedTimes(
        first=[one for one, _ in kept],
        second=[other for _, other in kept],
        dropped=len(first) - len(kept),
    )
