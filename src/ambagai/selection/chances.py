"""Chances that follow from weights: E3CS's allocation, its draw and its weight update.

Source: T. Huang et al. (2022), Eq 15 to 23, p. 8 and 9, and Algorithm 2, p. 10. The specification
with every value and page is in ``docs/mechanism_review.md``.

Weights are kept as logarithms, because a station with a tiny chance that answers can get a weight
too large for a computer number. Only the ratios between weights matter.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

# e^-600 is far below any chance that matters and far above the smallest number a computer holds.
_SMALLEST_LOG_RATIO = -600.0


# ----------------------------------------------------------------------------------- the chances
@dataclass(frozen=True)
class Chances:
    """The outcome of the probability allocation.

    Attributes:
        values: p, one per station; they add up to the number of places.
        overflowed: the stations whose chance was cut to 1 (the paper's set S_t).
    """

    values: NDArray[np.float64]
    overflowed: NDArray[np.bool_]


def _find_cap(weights: NDArray[np.float64], shared: float, room: float) -> float:
    """Find the highest weight a station may count with, so that no chance passes 1 (Eq 21 to 23).

    A station with the capped weight gets a chance of exactly 1. If the v largest weights are
    capped, the cap is::

        cap = room * (sum of the other weights) / (shared - v * room)

    The right v is the first one whose cap leaves every other weight below it.

    Args:
        weights: the weights, all above 0.
        shared: how many places are shared out by weight, k - K * sigma.
        room: how far a chance can rise above the minimum, 1 - sigma.

    Returns:
        The cap. Infinite when no weight has to be capped.
    """
    ordered = np.sort(weights)
    # Added up from the smallest, because taking large weights off a total loses the small ones.
    sums = np.cumsum(ordered)
    for n_capped in range(weights.size):
        places_left = shared - n_capped * room
        if places_left <= 0:
            break
        last = weights.size - 1 - n_capped
        cap = room * sums[last] / places_left
        if ordered[last] <= cap:
            return float(cap) if n_capped else np.inf
    # Nothing is shared by weight: the minimum chance is already k / K.
    return np.inf


def allocate_chances(log_weights: NDArray[np.float64], k: int, minimum: float) -> Chances:
    """Turn weights into chances (ProbAlloc, Algorithm 2, p. 10).

        p(s) = minimum + (k - K * minimum) * w(s) / (sum of w)

    A weight so large that its chance would pass 1 is first cut down to the cap.

    Args:
        log_weights: ln w(s) per station.
        k: how many places there are.
        minimum: sigma, the least chance of every station, from 0 to k / K.

    Returns:
        The chances.
    """
    # Dividing every weight by the largest changes no ratio and keeps the numbers small.
    ratios = np.maximum(log_weights - log_weights.max(), _SMALLEST_LOG_RATIO)
    weights = np.exp(ratios)
    shared = k - weights.size * minimum
    cap = _find_cap(weights, shared, 1.0 - minimum)
    overflowed = weights > cap
    capped = np.minimum(weights, cap)
    values = minimum + shared * capped / capped.sum()
    return Chances(np.minimum(values, 1.0), overflowed)


def draw_stations(
    stations: Sequence[int], chances: NDArray[np.float64], k: int, rng: np.random.Generator
) -> list[int]:
    """Draw k different stations, one after another, in proportion to their chances (p. 6 and 9).

    This is what the paper calls a multinomial distribution without replacement. After each draw the
    chances of the stations that are left are scaled up again, so how often a station is drawn is
    close to its chance but not exactly it.

    Args:
        stations: the stations to draw from.
        chances: their chances, in the same order.
        k: how many to draw.
        rng: the random stream.

    Returns:
        The drawn stations in ascending order.
    """
    drawn = rng.choice(np.asarray(stations), size=k, replace=False, p=chances / chances.sum())
    return sorted(int(station) for station in drawn)


# ----------------------------------------------------------------------------------- the weights
def raise_weights(
    log_weights: NDArray[np.float64],
    chances: Chances,
    succeeded: Sequence[int],
    step: float,
) -> NDArray[np.float64]:
    """Return the weights after a round (Eq 15 and 16, p. 8).

        x-hat(s) = 1 / p(s) when s was selected and sent a usable update, otherwise 0
        ln w(s) grows by step * x-hat(s), but not for a station whose chance was cut to 1

    With a step of 0.053, a station selected with chance 0.2 grows by 0.053 / 0.2 = 0.27, so its
    weight is multiplied by e^0.27 = 1.3.

    Args:
        log_weights: ln w(s, t); not changed.
        chances: the chances the round was drawn with.
        succeeded: the selected stations with a usable update.
        step: (k - K * sigma) * eta / K.

    Returns:
        ln w(s, t + 1).
    """
    raised = log_weights.copy()
    for station in succeeded:
        if not chances.overflowed[station]:
            raised[station] += step / chances.values[station]
    return raised
