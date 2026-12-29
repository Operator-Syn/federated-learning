"""Queues of waiting stations: how they grow, and the choice that weighs them against slow rounds.

Source: T. Huang et al. (2021), Eq 6, p. 4, and Eq 21 with Algorithm 1, p. 7. The specification with
every value and page is in ``docs/mechanism_review.md``.

RBCS-F takes the k stations that make this the smallest::

    V * (longest estimated time among the selected) - (sum of their queues)

With V = 5, two places and the stations A (queue 3, 1 second), B (queue 2, 1 second) and C (queue 9,
4 seconds), A and B give 5 x 1 - (3 + 2) = 0 and A and C give 5 x 4 - (3 + 9) = 8, so A and B are
selected. Once C's queue has passed 17, C goes first although it is slow.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


def grow_queues(
    queues: NDArray[np.float64], selected: Sequence[int], target_rate: float
) -> NDArray[np.float64]:
    """Return the queues after a round (Eq 6, p. 4).

        Z(s, t + 1) = max( Z(s, t) + target_rate - 1[s in S(t)], 0 )

    With a target rate of 0.16, a station that is not selected goes from 0.80 to 0.96, and one that
    is selected goes from 0.80 to max(0.80 + 0.16 - 1, 0) = 0. Every station's queue moves, also
    when it was offline.

    Args:
        queues: Z(s, t) per station; not changed.
        selected: S(t).
        target_rate: the share of rounds each station should be selected in.

    Returns:
        Z(s, t + 1).
    """
    served = np.zeros(queues.size)
    served[list(selected)] = 1.0
    return np.maximum(queues + target_rate - served, 0.0)


def _longest_queues(
    order: NDArray[np.intp], times: NDArray[np.float64], limit: float, k: int
) -> NDArray[np.intp]:
    """Take the first k stations of the order that are not slower than a limit."""
    return order[times[order] <= limit][:k]


def choose_stations(
    order: Sequence[int],
    times: NDArray[np.float64],
    queues: NDArray[np.float64],
    tradeoff: float,
    k: int,
) -> list[int]:
    """Find the k stations with the smallest V * longest time - sum of queues (Algorithm 1, p. 7).

    The longest time among the selected can only be the time of one of the stations. So for each of
    those times the best choice is the k longest queues among the stations that are not slower, and
    the smallest value over all times is the answer.

    Args:
        order: the stations to choose from. Of two equal queues, the station that comes first here
            is taken first.
        times: estimated time per station, in seconds.
        queues: Z(s, t) per station.
        tradeoff: V, how many units of queue one second is worth.
        k: how many to choose, at most the number of stations in ``order``.

    Returns:
        The stations in ascending order.
    """
    if k == 0:
        return []
    stations = np.array(order, dtype=np.intp)
    # A stable sort keeps the given order among equal queues.
    by_queue = stations[np.argsort(-queues[stations], kind="stable")]
    best, best_value = by_queue[:0], np.inf
    for limit in np.unique(times[stations]):
        chosen = _longest_queues(by_queue, times, limit, k)
        if chosen.size < k:
            continue
        value = tradeoff * times[chosen].max() - queues[chosen].sum()
        # Of two equal values the shorter round wins, because the limits go up.
        if value < best_value:
            best, best_value = chosen, value
    return sorted(int(station) for station in best)
