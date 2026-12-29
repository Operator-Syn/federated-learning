"""The rules for RBCS-F (T. Huang et al., 2021): its queues, its choice and its guarantee."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ambagai.config.schema import ValidationConfig
from ambagai.experiments.check4.outcomes import (
    ROUNDING,
    Outcome,
    Outcomes,
    every_round_rule,
    places_filled,
    same_numbers_rule,
)
from ambagai.experiments.check4.paper import (
    rbcs_f_cost,
    rbcs_f_lowest_cost,
    rbcs_f_lowest_time,
    rbcs_f_next_queue,
)
from ambagai.experiments.check4.stages import PAPER_SECONDS
from ambagai.experiments.check4.subjects import EXPLORE, RIDGE
from ambagai.experiments.validation import Rule

# The promise is for endless training. With a large V a station whose first answer was slow waits
# very long before it is tried again; the paper warns of this too (section 5.2.2, p. 8). So the
# promise is judged with the small V that the study uses.
_PROMISED = ("fair", "study")


def queues_by_equation(outcome: Outcome) -> NDArray[np.float64]:
    """Work out the queues of every round again, from the stations selected (Eq 6, p. 4).

    Args:
        outcome: the played case.

    Returns:
        Rounds x stations, the queue a round was decided with.
    """
    queues = np.empty(outcome.played.selected.shape)
    queue = np.zeros(outcome.stage.stations)
    for index, marks in enumerate(outcome.played.selected):
        queues[index] = queue
        queue = rbcs_f_next_queue(queue, marks, outcome.case.expected["target"])
    return queues


def lowest_times_by_equation(outcome: Outcome) -> NDArray[np.float64]:
    """Work out the lowest likely times of every round again, from the answers before it.

    Args:
        outcome: the played case.

    Returns:
        Rounds x stations, in the paper's seconds: the usual station time counts as 4.6.
    """
    stage, returned = outcome.stage, outcome.played.returned
    seconds = np.where(returned, stage.times * PAPER_SECONDS / stage.median_time, 0.0)
    # A round is decided with what was learned before it, so its own answers do not count yet.
    answers_before = (np.cumsum(returned, axis=0) - returned).astype(np.float64)
    seconds_before = np.cumsum(seconds, axis=0) - seconds
    return rbcs_f_lowest_time(answers_before, seconds_before, RIDGE, EXPLORE)


def takes_the_cheapest_group(outcome: Outcome, queues: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Mark the rounds in which no other group of stations had a lower cost (P4, Eq 21, p. 7).

    Args:
        outcome: the played case.
        queues: the queues by the equation.

    Returns:
        One mark per round.
    """
    stage, tradeoff = outcome.stage, outcome.case.expected["tradeoff"]
    times = lowest_times_by_equation(outcome)
    marks = places_filled(outcome.played)
    for index in np.flatnonzero(marks):
        here = (queues[index], times[index])
        cost = rbcs_f_cost(outcome.played.selected[index], *here, tradeoff)
        lowest = rbcs_f_lowest_cost(stage.online[index], *here, stage.k, tradeoff)
        marks[index] = cost <= lowest + ROUNDING
    return marks


def fedavg_gaps(outcome: Outcome) -> NDArray[np.float64]:
    """Compare every weight with the station's share of the returned rows (Ch3 Eq 3.6).

    Args:
        outcome: the played case.

    Returns:
        Found less expected, per round and station.
    """
    rows = np.where(outcome.played.returned, outcome.stage.rows, 0)
    total = np.maximum(rows.sum(axis=1, keepdims=True), 1)
    return outcome.played.weights - rows / total


def guarantee_rule(outcomes: Outcomes, limit: float) -> Rule:
    """Judge whether every station reaches the promised share of rounds (Theorem 4, p. 8).

    Args:
        outcomes: the played cases with a small V and a target that can be reached.
        limit: ``validation.check4_share_tolerance``.

    Returns:
        The rule.
    """
    slack = {
        key: float(one.played.frequency.min() - one.case.expected["target"])
        for key, one in outcomes.items()
    }
    worst = min(slack, key=lambda key: slack[key])
    lowest = outcomes[worst].played.frequency.min()
    return Rule(
        name="Every station is selected in at least the promised share of rounds",
        limit=f"at most {limit:g} below the target",
        found=f"lowest share {lowest:.4f}, target {outcomes[worst].case.expected['target']:.4f} "
        f"({worst})",
        passed=slack[worst] >= -limit,
    )


def total_queues(outcome: Outcome) -> NDArray[np.float64]:
    """Return the sum of all queues per round, as the mechanism reported them."""
    return outcome.state("queue").sum(axis=1)


def level_rule(outcomes: Outcomes, limit: float) -> Rule:
    """Judge whether the queues stop growing, which is what keeps the promise.

    Args:
        outcomes: the played cases.
        limit: ``validation.check4_queue_growth``, as a part of the earlier height.

    Returns:
        The rule. It compares the last quarter of the rounds with the quarter before.
    """
    growth = {}
    for key, outcome in outcomes.items():
        quarter = outcome.stage.rounds // 4
        totals = total_queues(outcome)
        before, now = totals[-2 * quarter : -quarter].mean(), totals[-quarter:].mean()
        # Queues that are always empty do not grow.
        growth[key] = float(now / before - 1) if before else 0.0
    worst = max(growth, key=lambda key: growth[key])
    return Rule(
        name="The queues level off",
        limit=f"{100 * limit:g}% growth in the last quarter",
        found=f"{100 * growth[worst]:+.1f}% ({worst})",
        # Written so that a missing number fails.
        passed=all(value <= limit for value in growth.values()),
    )


def round_seconds(outcome: Outcome) -> float:
    """Return how long a round takes on average: the time of its slowest selected station."""
    return float(np.where(outcome.played.selected, outcome.stage.times, 0.0).max(axis=1).mean())


def tradeoff_rule(outcomes: Outcomes) -> Rule:
    """Judge whether a larger V gives shorter rounds and longer queues (Fig 2 and 3, p. 10).

    Args:
        outcomes: the played cases ``fair`` (small V) and ``fast`` (large V).

    Returns:
        The rule.
    """
    fair, fast = outcomes["fair"], outcomes["fast"]
    seconds = (round_seconds(fair), round_seconds(fast))
    half = fair.stage.rounds // 2
    queues = [float(total_queues(one)[half:].mean()) for one in (fair, fast)]
    return Rule(
        name="A larger V gives shorter rounds and longer queues",
        limit="both",
        found=f"rounds of {seconds[0]:.1f} and {seconds[1]:.1f} s, queues of {queues[0]:.0f} and "
        f"{queues[1]:.0f}",
        passed=seconds[1] < seconds[0] and queues[1] > queues[0],
    )


def judge_rbcs_f(outcomes: Outcomes, limits: ValidationConfig) -> tuple[Rule, ...]:
    """Judge RBCS-F.

    Args:
        outcomes: the played cases ``fair``, ``fast`` and ``study``.
        limits: the limits.

    Returns:
        One rule per behaviour.
    """
    queues = {key: queues_by_equation(outcome) for key, outcome in outcomes.items()}
    return (
        same_numbers_rule(
            "The queues follow Eq 6 of the paper",
            {key: one.state("queue") - queues[key] for key, one in outcomes.items()},
        ),
        every_round_rule(
            "The group with the lowest cost is selected (Eq 21 of the paper)",
            {key: takes_the_cheapest_group(one, queues[key]) for key, one in outcomes.items()},
        ),
        same_numbers_rule(
            "A model counts by its share of the returned rows (Eq 3.6)",
            {key: fedavg_gaps(one) for key, one in outcomes.items()},
        ),
        guarantee_rule({key: outcomes[key] for key in _PROMISED}, limits.check4_share_tolerance),
        level_rule(outcomes, limits.check4_queue_growth),
        tradeoff_rule(outcomes),
    )
