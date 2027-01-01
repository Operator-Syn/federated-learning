"""The equations of the three papers, written out a second time.

Validation check 4 compares the simulator's mechanisms with these. They are taken from the papers
and not from ``ambagai.selection``, so a mistake made there is not repeated here. Page numbers are
those printed in the PDFs under ``docs/federated-learning/selection-and-inclusion/pdf/``.

Each function works out one equation for one round, for all stations at once.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Numbers = NDArray[np.float64]
Marks = NDArray[np.bool_]


# --------------------------------------------------------------- F3AST (Ribero et al., 2023)
def f3ast_score(shares: Numbers, rate: Numbers) -> Numbers:
    """Return how much selecting a station lowers the variance bound (Eq 3 and 4, p. 4 to 5).

    The bound is the sum of share x share / rate, so its slope is share x share / (rate x rate).
    """
    return (shares / rate) ** 2


def f3ast_next_rate(rate: Numbers, selected: Marks, step: float) -> Numbers:
    """Return the smoothed rate after a round (Eq 5, p. 5): keep 1 - step, add step if selected."""
    return (1 - step) * rate + step * selected


# ------------------------------------------------------------- RBCS-F (T. Huang et al., 2021)
def rbcs_f_next_queue(queue: Numbers, selected: Marks, target_rate: float) -> Numbers:
    """Return the queues after a round (Eq 6, p. 4).

    A queue grows by the target rate, drops by 1 when its client is selected, and stops at 0.
    """
    return np.maximum(queue + target_rate - selected, 0.0)


def rbcs_f_cost(selected: Marks, queue: Numbers, times: Numbers, penalty: float) -> float:
    """Return what a choice costs (P4, Eq 21, p. 7).

    The time of the slowest selected client times the penalty V, less the queues of the selected.
    """
    if not selected.any():
        return 0.0
    return float(penalty * times[selected].max() - queue[selected].sum())


def rbcs_f_lowest_cost(online: Marks, queue: Numbers, times: Numbers, k: int, v: float) -> float:
    """Return the lowest cost that any choice of min(k, clients online) clients has.

    The slowest selected client is one of those online. For each of them in turn, the best partners
    are the clients that are not slower and have the longest queues (P4-SUB, Eq 22, p. 7).
    """
    clients = np.flatnonzero(online)
    size = min(k, clients.size)
    if size == 0:
        return 0.0
    costs = []
    for slowest in times[clients]:
        fast_enough = clients[times[clients] <= slowest]
        if fast_enough.size >= size:
            longest = np.sort(queue[fast_enough])[::-1][:size]
            costs.append(v * slowest - longest.sum())
    return float(min(costs))


def rbcs_f_lowest_time(answers: Numbers, seconds: Numbers, ridge: float, explore: float) -> Numbers:
    """Return the lowest likely time of every station (Eq 14 and 17 to 19, p. 6 and 7).

    In this study a station's context is always (1, 0, 1). The ridge regression of the paper then
    comes down to two divisions, because 1 x 1 + 0 x 0 + 1 x 1 = 2:

        expected = 2 x (sum of its times) / (ridge + 2 x answers)
        width    = root of 2 / (ridge + 2 x answers)

    After one answer of 6 seconds and with ridge 1, the expected time is 12 / 3 = 4 seconds.

    Args:
        answers: how often each station has answered so far.
        seconds: the sum of its times so far.
        ridge: lambda.
        explore: alpha, how many widths the lowest time lies below the expected one.
    """
    seen = ridge + 2 * answers
    return np.maximum(2 * seconds / seen - explore * np.sqrt(2 / seen), 0.0)


# --------------------------------------------------------------- E3CS (T. Huang et al., 2022)
def _capped_weights(weights: Numbers, k: int, minimum: float) -> Numbers:
    """Lower the largest weights until no chance is above 1 (Eq 18 to 23, p. 8 to 9).

    With a cap a, the largest chance is minimum + (k - K x minimum) x (1 - minimum) x a / sum. It
    has to be 1, so a / sum = 1 / (k - K x minimum). The number of capped clients is tried from 1
    upwards, until the cap lies between the largest free weight and the smallest capped one.
    """
    spare = k - weights.size * minimum
    ascending = np.sort(weights)
    for capped in range(1, weights.size + 1):
        free = ascending[: weights.size - capped]
        room = spare - capped * (1 - minimum)
        if room <= 0:
            break
        level = (1 - minimum) * free.sum() / room
        if free.size and free[-1] <= level < ascending[weights.size - capped]:
            return np.minimum(weights, level)
    # Every place goes to a client with a chance of 1, or all weights are equal.
    return np.minimum(weights, ascending[0])


def e3cs_chances(weights: Numbers, k: int, minimum: float) -> tuple[Numbers, Marks]:
    """Return the chance of every client and which weights were capped (Algorithm 2, p. 10).

    Everyone gets the minimum. What is left of the k places is shared out by weight.
    """
    spare = k - weights.size * minimum
    chances = minimum + spare * weights / weights.sum()
    if chances.max() <= 1:
        return chances, np.zeros(weights.size, dtype=bool)
    lowered = _capped_weights(weights, k, minimum)
    return minimum + spare * lowered / lowered.sum(), lowered < weights


def e3cs_next_weights(
    weights: Numbers, returned: Marks, k: int, minimum: float, step: float
) -> Numbers:
    """Return the weights after a round (Eq 15 and 16, p. 8).

    A client that returned gains more, the smaller its chance was. Capped clients stay as they are.
    """
    chances, capped = e3cs_chances(weights, k, minimum)
    gain = np.where(returned, 1 / chances, 0.0)
    spare = k - weights.size * minimum
    grown = np.where(capped, weights, weights * np.exp(spare * step * gain / weights.size))
    # Only ratios count, so the largest weight is set back to 1 before it grows too large.
    return grown / grown.max()
