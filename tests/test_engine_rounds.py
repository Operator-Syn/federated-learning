"""One round's rules on hand-made cases (T-ENG-02, CP3 point 4)."""

from __future__ import annotations

import numpy as np
import pytest

from ambagai.config.schema import TimingConfig
from ambagai.engine.rounds import (
    candidate_stations,
    check_selection,
    online_stations,
    settle_round,
)
from ambagai.selection.base import SelectionError

# Five stations and a deadline of 12. Station 3 is offline and station 4 is slower than D.
ONLINE = np.array([True, True, True, False, True])
TIMES = np.array([4.0, 7.0, 9.0, 5.0, 20.0])
DEADLINE = 12.0


def test_checked_in_stations_are_the_online_ones() -> None:
    """V(t) lists the online positions in ascending order."""
    assert online_stations(ONLINE) == [0, 1, 2, 4]
    assert online_stations(np.zeros(5, dtype=bool)) == []


@pytest.mark.parametrize(("sees", "expected"), [(True, [0, 1, 2, 4]), (False, [0, 1, 2, 3, 4])])
def test_only_a_mechanism_that_sees_availability_is_limited_to_it(
    sees: bool, expected: list[int]
) -> None:
    """The baseline and E3CS choose from every station; F3AST and RBCS-F from V(t)."""
    assert candidate_stations(sees, online_stations(ONLINE), 5) == expected


def test_a_round_lasts_as_long_as_its_slowest_station() -> None:
    """Stations taking 4, 7 and 9 give min(12, 9) = 9, and all three return."""
    outcome = settle_round([1, 0, 2], ONLINE, TIMES, DEADLINE, TimingConfig())
    assert outcome.duration == 9.0
    assert outcome.returned == [1, 0, 2]


def test_an_unreachable_station_makes_the_round_last_the_deadline() -> None:
    """With station 3 offline the round lasts 12, although station 3 alone would take 5."""
    outcome = settle_round([0, 3], ONLINE, TIMES, DEADLINE, TimingConfig())
    assert outcome.duration == 12.0
    assert outcome.returned == [0]


@pytest.mark.parametrize(("drop_late", "returned"), [(False, [4, 0]), (True, [0])])
def test_a_slow_online_station_returns_unless_late_updates_are_dropped(
    drop_late: bool, returned: list[int]
) -> None:
    """Station 4 takes 20: capped at 12, and dropped only with the switch on."""
    config = TimingConfig(timeout_reachable=drop_late)
    outcome = settle_round([4, 0], ONLINE, TIMES, DEADLINE, config)
    assert outcome.duration == 12.0
    assert outcome.returned == returned


@pytest.mark.parametrize(("rule", "duration"), [("deadline", 12.0), ("zero", 0.0)])
def test_a_round_without_a_selection_follows_the_config(rule: str, duration: float) -> None:
    """Nobody selected: the server waits until D, or not at all."""
    config = TimingConfig.model_validate({"empty_round_duration": rule})
    outcome = settle_round([], ONLINE, TIMES, DEADLINE, config)
    assert outcome.duration == duration and outcome.returned == []


def test_a_full_selection_and_a_short_candidate_list_are_accepted() -> None:
    """K stations, or every candidate when there are fewer than K, or none at all."""
    check_selection([2, 0], [0, 1, 2], 2, 1)
    check_selection([1, 0], [0, 1], 10, 1)
    check_selection([], [], 10, 1)


@pytest.mark.parametrize(
    ("selected", "needle"),
    [
        ([0, 9], "not among the candidates"),
        ([0, 0], "selected twice"),
        ([0], "1 stations selected instead of 2"),
        ([0, 1, 2], "3 stations selected instead of 2"),
    ],
)
def test_a_wrong_selection_stops_with_the_round(selected: list[int], needle: str) -> None:
    """Each broken rule is named together with the round it happened in."""
    with pytest.raises(SelectionError, match="round 7") as info:
        check_selection(selected, [0, 1, 2], 2, 7)
    assert needle in str(info.value)
