"""Participation rates and their evenness (Eq 3.17), on rounds worked out by hand."""

from __future__ import annotations

import numpy as np
import pytest

from ambagai.metrics.participation import (
    ParticipationError,
    count_rounds,
    jain_index,
    rate_spread,
    round_rates,
    slot_share,
    stations_below,
)

# Five rounds of a run with four stations; nobody's update was averaged in round 3.
AVERAGED = [[0, 1], [0], [], [0, 2], [1, 2]]


def test_rates_of_a_hand_made_run() -> None:
    """Station 0 took part in 3 of 5 rounds, 1 and 2 in 2 of 5, and 3 in none."""
    assert count_rounds(AVERAGED, 4).tolist() == [3, 2, 2, 0]
    rates = round_rates(AVERAGED, 4)
    assert rates.tolist() == [0.6, 0.4, 0.4, 0.0]
    assert stations_below(rates, 0.10) == [3]
    # Sum 1.4, squares 0.68: 1.96 / (4 x 0.68) = 0.7206.
    assert jain_index(rates) == pytest.approx(1.96 / 2.72)
    # Mean 0.35, squared distances 0.0625, 0.0025, 0.0025 and 0.1225 average 0.0475.
    assert rate_spread(rates) == pytest.approx(0.0475**0.5)


@pytest.mark.parametrize("n_rounds", [150, 200, 300, 130, 70, 10])
@pytest.mark.parametrize("percent", [5, 10, 15, 20])
def test_a_station_exactly_at_the_limit_is_not_below_it(n_rounds: int, percent: int) -> None:
    """15 of 150 rounds meets a target of 0.10, and 14 of 150 does not."""
    needed = n_rounds * percent // 100
    exact = needed * 100 == n_rounds * percent
    rates = np.array([needed, needed - 1]) / n_rounds
    assert stations_below(rates, percent / 100) == ([1] if exact else [0, 1])


def test_evenness_at_its_ends() -> None:
    """1 when all are equal, 1/47 with a single station, and no value when nobody took part."""
    assert jain_index(np.full(47, 0.2)) == pytest.approx(1)
    assert jain_index(np.eye(47)[5]) == pytest.approx(1 / 47)
    assert jain_index(np.zeros(47)) is None
    assert rate_spread(np.full(47, 0.25)) == 0


def test_share_of_the_slots() -> None:
    """2 of 5 slots; without any slot there is no share."""
    assert slot_share([[1], [], [4]], [[1, 2], [3], [4, 5]]) == 0.4
    assert slot_share([[], []], [[], []]) is None


@pytest.mark.parametrize("rounds", [[[0, 0]], [[4]], [[-1]]])
def test_a_list_that_cannot_be_is_refused(rounds: list[list[int]]) -> None:
    """A station twice, one past the end, and -1, which would silently mean the last station."""
    with pytest.raises(ParticipationError, match="round 1"):
        round_rates(rounds, 4)


def test_a_rate_needs_a_round() -> None:
    """0 of 0 rounds is no rate."""
    with pytest.raises(ParticipationError, match="at least one round"):
        round_rates([], 4)
