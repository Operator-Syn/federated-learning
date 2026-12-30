"""The mean over seeds and how far it can be trusted: a 95% interval (Ch3 3.5.5).

::

    mean +- t(0.975, n - 1) * sd / sqrt(n)

Take the mean of the n values. The spread sd of the values, divided by the square root of n, says
how much the mean itself would move with other seeds; t (2.262 for 10 seeds) makes it wide enough to
hold the true mean in 95 of 100 repetitions. The t interval is an ``ASSUMPTION``: Ch3 asks for a 95%
interval without naming the method.

The other option, ``stats.ci: bootstrap_95``, assumes no shape of the values. It draws n of the n
seeds with replacement, 10,000 times, and takes the range that holds the middle 95% of the means.
With only 10 seeds it tends to be too narrow, which is why it is not the default.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

# ASSUMPTION: how often the bootstrap draws, and the seed of its draws. No run uses this seed.
_RESAMPLES = 10_000
_BOOTSTRAP_SEED = 0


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


def bootstrap_interval(values: Sequence[float]) -> MeanInterval:
    """Work out the mean and the 95% interval of the percentile bootstrap.

    Args:
        values: one value per seed.

    Returns:
        The mean and its interval, the same on every call: the draws have a fixed seed.
    """
    mean, n = float(np.mean(values)), len(values)
    if n == 1:
        return MeanInterval(mean, None, None, n)
    draws = np.random.default_rng(_BOOTSTRAP_SEED).integers(n, size=(_RESAMPLES, n))
    means = np.asarray(values, dtype=float)[draws].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return MeanInterval(mean, float(low), float(high), n)


# One line per value of ``stats.ci``.
METHODS: dict[str, Callable[[Sequence[float]], MeanInterval]] = {
    "t_interval_95": t_interval,
    "bootstrap_95": bootstrap_interval,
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
    """
    if not len(values) or not np.isfinite(np.asarray(values, dtype=float)).all():
        raise ValueError(f"a mean over seeds needs a number from every seed, got {list(values)}")
    return METHODS[method](values)
