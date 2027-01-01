"""Pair the numbers of two approaches by seed (Ch3 3.5.5).

Under one seed both approaches start from the same model and meet the same stations, speeds and
outages. The difference between them is then due to the approach, and that difference is what the
paired test looks at. A pair of two different seeds would mix it with luck, so the seeds of both
sides have to be exactly the planned ones.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ambagai.stats.measures import MEASURES

# Differences are compared to 12 digits. 0.12 - 0.04 and 0.10 - 0.02 are both 0.08, but a computer
# gets two numbers that differ in the 17th digit, and the test would rank one above the other.
_DIGITS = 12


class PairError(ValueError):
    """Two sets of runs cannot be paired. The message says which comparison and which seeds."""


@dataclass(frozen=True)
class Comparison:
    """Two approaches on one measure under one scenario.

    Attributes:
        scenario: the scenario's label, for example ``S4@0.3``.
        metric: a name of :data:`ambagai.stats.measures.MEASURES`.
        first: seed to value: the adapted mechanism, or in Experiment 1 the scenario.
        second: seed to value: the baseline, or in Experiment 1 the scenario S0.
    """

    scenario: str
    metric: str
    first: Mapping[int, float | None]
    second: Mapping[int, float | None]

    @property
    def name(self) -> str:
        """Say what is compared, for messages: ``S2, min_u``."""
        return f"{self.scenario}, {self.metric}"


@dataclass(frozen=True)
class Pairs:
    """The pairs of one comparison.

    Attributes:
        seeds: the seeds that have a value on both sides.
        differences: first minus second, in the same order.
        dropped: the seeds that were left out because a side has no value.
    """

    seeds: list[int]
    differences: list[float]
    dropped: list[int]


def _check_metric(comparison: Comparison) -> None:
    """Stop at a measure that nobody defined.

    Raises:
        PairError: naming the measure and the ones there are.
    """
    if comparison.metric not in MEASURES:
        raise PairError(f"{comparison.name}: unknown measure; there are {', '.join(MEASURES)}")


def _check_seeds(comparison: Comparison, planned: Sequence[int]) -> None:
    """Stop when a side has other seeds than planned.

    Raises:
        PairError: naming the side, and the seeds it lacks or has too many.
    """
    for side, values in (("first", comparison.first), ("second", comparison.second)):
        missing = sorted(set(planned) - set(values))
        extra = sorted(set(values) - set(planned))
        if missing or extra:
            raise PairError(
                f"{comparison.name}: the runs cannot be paired by seed. The {side} side "
                + " and ".join(
                    text
                    for text in (
                        f"lacks seeds {missing}" if missing else "",
                        f"has seeds {extra} that are not planned" if extra else "",
                    )
                    if text
                )
            )


def _is_missing(value: float | None) -> bool:
    """Whether a run has no usable number."""
    return value is None or not math.isfinite(value)


def _check_values(comparison: Comparison, dropped: Sequence[int]) -> None:
    """Stop at a missing value, unless the measure is one that a run can lack.

    Raises:
        PairError: naming the seeds.
    """
    if dropped and not MEASURES[comparison.metric].may_be_missing:
        raise PairError(f"{comparison.name}: seeds {list(dropped)} have no number on both sides")


def _numbers(values: Mapping[int, float | None], seeds: Sequence[int]) -> list[float]:
    """Take the numbers of some seeds, in their order."""
    return [value for seed in seeds if (value := values[seed]) is not None]


def _subtract(first: Sequence[float], second: Sequence[float]) -> list[float]:
    """Subtract pair by pair and drop the noise behind the 12th digit of the largest value."""
    one, other = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    # The noise grows with the size of the numbers, and a time can be over 100,000.
    size = float(np.max(np.abs([one, other]), initial=0.0)) or 1.0
    return (np.round((one - other) / size, _DIGITS) * size).tolist()


def pair_by_seed(comparison: Comparison, planned: Sequence[int]) -> Pairs:
    """Pair the two sides and subtract the second from the first.

    With 0.12 and 0.10 on the first side and 0.04 and 0.05 on the second, the differences are
    0.12 - 0.04 = 0.08 and 0.10 - 0.05 = 0.05.

    Args:
        comparison: the two sides.
        planned: the seeds that both sides must have.

    Returns:
        The differences in the order of the planned seeds.

    Raises:
        PairError: when the measure is unknown, a side has other seeds, or a value is missing that
            every run must have.
    """
    _check_metric(comparison)
    _check_seeds(comparison, planned)
    first, second = comparison.first, comparison.second
    dropped = [seed for seed in planned if _is_missing(first[seed]) or _is_missing(second[seed])]
    _check_values(comparison, dropped)
    kept = [seed for seed in planned if seed not in dropped]
    return Pairs(kept, _subtract(_numbers(first, kept), _numbers(second, kept)), dropped)
