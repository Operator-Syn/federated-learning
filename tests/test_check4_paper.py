"""The equations that validation check 4 judges by, on numbers small enough to check by hand."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest

from ambagai.experiments.check4 import paper
from ambagai.selection.chances import allocate_chances, raise_weights
from ambagai.selection.exchange_time import ExchangeTimes


# ----------------------------------------------------------------------------------------- F3AST
def test_a_lower_rate_scores_higher() -> None:
    """Shares of 0.5 with rates 0.5 and 0.25 give 1 x 1 = 1 and 2 x 2 = 4."""
    assert paper.f3ast_score(np.array([0.5, 0.5]), np.array([0.5, 0.25])).tolist() == [1, 4]


def test_the_rate_moves_towards_what_happened() -> None:
    """With a step of 0.1: 0.9 x 0.5 + 0.1 = 0.55 for the selected one, 0.9 x 0.5 = 0.45 else."""
    rate = paper.f3ast_next_rate(np.array([0.5, 0.5]), np.array([True, False]), 0.1)
    assert rate == pytest.approx([0.55, 0.45])


# ---------------------------------------------------------------------------------------- RBCS-F
def test_a_queue_grows_and_empties() -> None:
    """0.80 + 0.15 = 0.95 when passed over; 0.80 + 0.15 - 1 is below 0, so 0, when selected."""
    queue = paper.rbcs_f_next_queue(np.array([0.8, 0.8]), np.array([False, True]), 0.15)
    assert queue == pytest.approx([0.95, 0.0])


def test_the_cost_weighs_the_slowest_against_the_queues() -> None:
    """V = 5 with 1 second and queues 3 and 2: 5 - 5 = 0. With 4 seconds, 3 and 9: 20 - 12 = 8."""
    queue, times = np.array([3.0, 2.0, 9.0]), np.array([1.0, 1.0, 4.0])
    fast, slow = np.array([True, True, False]), np.array([True, False, True])
    assert paper.rbcs_f_cost(fast, queue, times, 5) == 0
    assert paper.rbcs_f_cost(slow, queue, times, 5) == 8
    assert paper.rbcs_f_cost(np.zeros(3, dtype=bool), queue, times, 5) == 0


def test_the_lowest_cost_is_that_of_the_best_of_all_groups() -> None:
    """Every group of 3 out of 8 stations is tried, 50 times with other numbers."""
    rng = np.random.default_rng(0)
    for _ in range(50):
        queue, times = rng.uniform(0, 9, 8), rng.uniform(1, 5, 8)
        online = rng.random(8) < 0.7
        size = min(3, int(online.sum()))
        costs = []
        for group in combinations(np.flatnonzero(online), size):
            chosen = np.zeros(8, dtype=bool)
            chosen[list(group)] = True
            costs.append(paper.rbcs_f_cost(chosen, queue, times, 2.0))
        assert paper.rbcs_f_lowest_cost(online, queue, times, 3, 2.0) == pytest.approx(min(costs))


def test_the_lowest_time_is_the_ridge_regression_s() -> None:
    """After 6 seconds once: 12 / 3 = 4, less 0.1 x root of 2 / 3 = 0.08. Both ways agree."""
    context = np.array([1.0, 0.0, 1.0])
    learned = ExchangeTimes(2, ridge=1.0, exploration=0.1)
    learned.learn(0, context, 6.0)
    lowest = paper.rbcs_f_lowest_time(np.array([1.0, 0.0]), np.array([6.0, 0.0]), 1.0, 0.1)
    assert lowest == pytest.approx([4 - 0.1 * (2 / 3) ** 0.5, 0])
    assert lowest == pytest.approx(learned.estimate(np.tile(context, (2, 1))).lowest)


# ------------------------------------------------------------------------------------------ E3CS
@pytest.mark.parametrize(
    ("weights", "minimum", "chances", "capped"),
    [
        ([1, 1, 1, 2], 0.25, [0.45, 0.45, 0.45, 0.65], [False] * 4),
        ([1, 1, 8], 0.0, [0.5, 0.5, 1.0], [False, False, True]),
        ([1, 1, 1, 1], 0.5, [0.5] * 4, [False] * 4),  # the minimum fills every place
    ],
)
def test_the_chances_of_the_hand_examples(
    weights: list[float], minimum: float, chances: list[float], capped: list[bool]
) -> None:
    """The examples of docs/mechanism_review.md, with two places."""
    found, cut = paper.e3cs_chances(np.array(weights, dtype=float), 2, minimum)
    assert found == pytest.approx(chances)
    assert cut.tolist() == capped


def test_both_ways_to_work_out_the_chances_agree() -> None:
    """The simulator's functions and the ones here, on 200 random sets of weights."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        log_weights, minimum = rng.normal(0, 4, 12), rng.uniform(0, 5 / 12)
        ours = allocate_chances(log_weights, 5, minimum)
        chances, capped = paper.e3cs_chances(np.exp(log_weights), 5, minimum)
        assert chances == pytest.approx(ours.values)
        assert capped.tolist() == ours.overflowed.tolist()
        returned = rng.random(12) < 0.4
        step = (5 - 12 * minimum) * 0.5 / 12
        raised = raise_weights(log_weights, ours, np.flatnonzero(returned).tolist(), step)
        found = paper.e3cs_next_weights(np.exp(log_weights), returned, 5, minimum, 0.5)
        assert np.log(found) == pytest.approx(raised - raised.max())
