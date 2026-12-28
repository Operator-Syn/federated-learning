"""RBCS-F's queues and its choice, Huang et al. (2021), Eq 6 and Algorithm 1 (T-SEL-07)."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest

from ambagai.selection.queues import choose_stations, grow_queues


# ------------------------------------------------------------------------------------- the queues
def test_a_queue_grows_while_waiting_and_shrinks_when_selected() -> None:
    """0.80 + 0.16 = 0.96 when passed over; 0.80 + 0.16 - 1 stops at 0; 2 + 0.16 - 1 = 1.16."""
    before = np.array([0.8, 0.8, 2.0])
    assert grow_queues(before, [1, 2], 0.16) == pytest.approx([0.96, 0.0, 1.16])
    assert before.tolist() == [0.8, 0.8, 2.0]


def test_a_station_selected_at_its_target_rate_keeps_a_short_queue() -> None:
    """Selected once in 5 rounds with a target of 0.2, the queue ends every fifth round at 0."""
    queues = np.zeros(1)
    for t in range(1, 501):
        queues = grow_queues(queues, [0] if t % 5 == 0 else [], 0.2)
        assert queues[0] <= 0.8 + 1e-9
    assert queues[0] == pytest.approx(0, abs=1e-9)


# ------------------------------------------------------------------------------------- the choice
def value_of(chosen: tuple[int, ...], times: np.ndarray, queues: np.ndarray, v: float) -> float:
    """The objective of P4 (Eq 21) for one set of stations."""
    members = list(chosen)
    return v * times[members].max() - queues[members].sum()


@pytest.mark.parametrize("tradeoff", [0.0, 0.5, 5.0, 50.0])
def test_no_other_set_is_better(tradeoff: float) -> None:
    """Every set of k stations out of 9 is tried, on 60 random rounds."""
    rng = np.random.default_rng(0)
    for _ in range(60):
        times, queues = rng.uniform(0, 12, size=9), rng.exponential(3, size=9)
        online = rng.permutation(9)[: rng.integers(3, 10)].tolist()
        k = int(rng.integers(1, len(online) + 1))
        chosen = choose_stations(online, times, queues, tradeoff, k)
        best = min(value_of(other, times, queues, tradeoff) for other in combinations(online, k))
        assert len(set(chosen)) == k
        assert set(chosen) <= set(online)
        assert value_of(tuple(chosen), times, queues, tradeoff) == pytest.approx(best)


def test_the_hand_example() -> None:
    """V = 5, two places: A and B give 5 - 5 = 0, A and C 20 - 12 = 8. Past a queue of 17 C goes."""
    times = np.array([1.0, 1.0, 4.0])
    assert choose_stations([0, 1, 2], times, np.array([3.0, 2.0, 9.0]), 5.0, 2) == [0, 1]
    assert choose_stations([0, 1, 2], times, np.array([3.0, 2.0, 17.5]), 5.0, 2) == [0, 2]


def test_without_a_trade_off_the_longest_queues_go_first() -> None:
    """V = 0 leaves only the queues, whatever the times are."""
    queues, times = np.array([1.0, 5.0, 3.0, 4.0]), np.array([1.0, 99.0, 1.0, 50.0])
    assert choose_stations([0, 1, 2, 3], times, queues, 0.0, 2) == [1, 3]


def test_equal_queues_follow_the_given_order() -> None:
    """In round 1 nothing is known, so the (random) order decides alone."""
    nothing = np.zeros(6)
    assert choose_stations([4, 2, 5, 0], nothing, nothing, 5.0, 2) == [2, 4]


def test_few_or_no_stations_online() -> None:
    """Everyone online is taken when there are only k of them; no place gives an empty choice."""
    nothing = np.zeros(4)
    assert choose_stations([3, 1], nothing, nothing, 5.0, 2) == [1, 3]
    assert choose_stations([3, 1], nothing, nothing, 5.0, 0) == []
    assert choose_stations([], nothing, nothing, 5.0, 0) == []
