"""The mean over seeds and how far it can be trusted: a 95% interval (Ch3 3.5.5).

::

    mean +- t(0.975, n - 1) * sd / sqrt(n)

Take the mean of the n values. The spread sd of the values, divided by the square root of n, says
how much the mean itself would move with other seeds; t (2.262 for 10 seeds) makes it wide enough to
hold the true mean in 95 of 100 repetitions. The t interval is an ``ASSUMPTION``: Ch3 asks for a 95%
interval without naming the method.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class MeanInterval:
    """The mean of some seeds and its 95% interval.

    Attributes:
        mean: the mean.
        low: lower end of the interval; None for a single seed, which shows no spread.
        high: its upper end.
        n: how many seeds.
    """

    mean: float
    low: float | None
    high: float | None
    n: int


def t_interval(values: Sequence[float]) -> MeanInterval:
    """Work out the mean and the 95% interval of Student's t.

    Args:
        values: one value per seed.

    Returns:
        The mean and its interval.
    """
    mean, n = float(np.mean(values)), len(values)
    if n == 1:
        return MeanInterval(mean, None, None, n)
    half = float(stats.t.ppf(0.975, n - 1) * np.std(values, ddof=1) / np.sqrt(n))
    return MeanInterval(mean, mean - half, mean + half, n)


def _not_built(_: Sequence[float]) -> MeanInterval:
    """Stand in for the bootstrap interval, the option of ``stats.ci`` that comes at M6."""
    raise NotImplementedError("stats.ci: bootstrap_95 is planned for M6; use t_interval_95")


# One line per value of ``stats.ci``.
METHODS: dict[str, Callable[[Sequence[float]], MeanInterval]] = {
    "t_interval_95": t_interval,
    "bootstrap_95": _not_built,
}


def mean_interval(values: Sequence[float], method: str = "t_interval_95") -> MeanInterval:
    """Work out the mean over seeds and its interval with the configured method.

    Args:
        values: one value per seed.
        method: ``stats.ci``.

    Returns:
        The mean and its interval.

    Raises:
        ValueError: when there is no value, or one of them is missing. A mean over the seeds that
            happen to have a value would look like any other mean.
        NotImplementedError: for a method that is not built yet.
    """
    if not len(values) or not np.isfinite(np.asarray(values, dtype=float)).all():
        raise ValueError(f"a mean over seeds needs a number from every seed, got {list(values)}")
    return METHODS[method](values)
