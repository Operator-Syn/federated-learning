"""Round time, deadline and round duration by hand (T-TIME-02 to T-TIME-05, T-TIME-07, T-TIME-08).

The rules under test:

    d(s)  = n(s) * E * u(s) + B / b(s)                       (Eq 3.15)
    D     = deadline_scale * 1.5 * P90[d(1), ..., d(47)]     (Eq 3.16)
    RD(t) = min{ D, max over s in S(t) of d(s, t) }          (Eq 3.20)

where d(s, t) is d(s) for a selected station that can be reached and D for one that cannot.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest

from ambagai.config.loader import load_config
from ambagai.config.schema import TimingConfig
from ambagai.timing.draws import StationSpeeds, TimingError
from ambagai.timing.round_time import (
    compute_deadline,
    returning_stations,
    round_duration,
    slower_than_deadline,
    station_round_times,
)

# The hand-made round: five stations, the last slower than the deadline of 12.
ROUND_TIMES = np.array([4.0, 7.0, 9.0, 12.0, 20.0])
DEADLINE = 12.0


def speeds(time_per_sample: list[float], bandwidth: list[float]) -> StationSpeeds:
    """Hand-set speeds instead of drawn ones."""
    return StationSpeeds(np.array(time_per_sample), np.array(bandwidth))


def reachable_except(*offline: int) -> np.ndarray:
    """One round of availability in which only the given stations are offline."""
    online = np.ones(ROUND_TIMES.size, dtype=bool)
    online[list(offline)] = False
    return online


# -- Eq 3.15 ----------------------------------------------------------------------------------
def test_round_time_hand_example() -> None:
    """Plan 06: 200 x 2 x 0.01 + 50 / 10 = 4 + 5 = 9."""
    times = station_round_times(np.array([200]), 2, speeds([0.01], [10.0]), 50)
    assert times.tolist() == pytest.approx([9.0])


def test_round_time_uses_each_stations_own_values() -> None:
    """Second station: 100 x 2 x 0.03 + 50 / 25 = 6 + 2 = 8. No rows leaves the upload: 50 / 5."""
    times = station_round_times(
        np.array([200, 100, 0]), 2, speeds([0.01, 0.03, 1.0], [10.0, 25.0, 5.0]), 50
    )
    assert times.tolist() == pytest.approx([9.0, 8.0, 10.0])


@pytest.mark.parametrize(
    ("rows", "message"),
    [([200], "one count per station"), ([200, -1], "0 or more"), ([200, np.nan], "0 or more")],
)
def test_unusable_training_rows_are_rejected(rows: list[float], message: str) -> None:
    """A missing, negative or blank count stops the run."""
    with pytest.raises(TimingError, match=message):
        station_round_times(np.array(rows), 2, speeds([0.01, 0.01], [10.0, 10.0]), 50)


# -- Eq 3.16 ----------------------------------------------------------------------------------
@pytest.mark.parametrize(("scale", "expected"), [(1.0, 15.0), (0.5, 7.5), (1.5, 22.5)])
def test_deadline_hand_example(scale: float, expected: float) -> None:
    """Of 1 to 11 the 90th percentile is 10, so D = scale x 1.5 x 10. Order does not matter."""
    times = np.arange(11, 0, -1, dtype=float)
    assert compute_deadline(times, TimingConfig(deadline_scale=scale)) == pytest.approx(expected)


def test_deadline_between_two_of_47_stations() -> None:
    """Of 1 to 47 the 90th percentile is 42 + 0.4 x (43 - 42) = 42.4, so D = 1.5 x 42.4 = 63.6."""
    assert compute_deadline(np.arange(1.0, 48.0), TimingConfig()) == pytest.approx(63.6)


def test_multiplier_and_percentile_come_from_the_config() -> None:
    """The median of 1 to 11 is 6, and 2 x 6 = 12."""
    config = TimingConfig(deadline_multiplier=2.0, deadline_percentile=50)
    assert compute_deadline(np.arange(1.0, 12.0), config) == pytest.approx(12.0)


@pytest.mark.parametrize(
    ("experiment", "scale"),
    [("exp3", 1.0), ("sensitivity_deadline_short", 0.5), ("sensitivity_deadline_long", 1.5)],
)
def test_sensitivity_experiments_scale_the_deadline(experiment: str, scale: float) -> None:
    """The two deadline variants of Ch3 3.5.5 change D by half through their YAML files."""
    config = load_config(experiment=experiment)
    assert compute_deadline(np.arange(1.0, 12.0), config.timing) == pytest.approx(scale * 15.0)


def test_predicted_deadline_is_a_stub() -> None:
    """The option can be named, but using it says why it is not there; the default still works."""
    assert TimingConfig().deadline_rule == "fixed_p90"
    with pytest.raises(NotImplementedError, match=r"06-availability-and-timing\.md"):
        compute_deadline(ROUND_TIMES, TimingConfig(deadline_rule="predicted"))


def test_deadline_needs_a_station() -> None:
    """No stations is an error with a message, not a NaN deadline."""
    with pytest.raises(TimingError, match="at least one"):
        compute_deadline(np.array([]), TimingConfig())


# -- Eq 3.20 ----------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("selected", "offline", "expected"),
    [
        ([0, 1, 2], (), 9.0),  # all return: min(12, 9)
        ([0, 1, 2], (0,), 12.0),  # one cannot be reached and counts as D: min(12, 12)
        ([0, 1, 2], (0, 1, 2), 12.0),  # none can be reached
        ([0, 4], (), 12.0),  # a reachable station takes 20: min(12, 20)
        ([0, 1], (2, 3), 7.0),  # an offline station that was not selected does not count
        ([1], (), 7.0),
    ],
)
def test_round_duration_by_hand(
    selected: list[int], offline: tuple[int, ...], expected: float
) -> None:
    """Each case of Eq 3.20 on the hand-made round with D = 12."""
    duration = round_duration(
        selected, reachable_except(*offline), ROUND_TIMES, DEADLINE, "deadline"
    )
    assert duration == expected


@pytest.mark.parametrize(("setting", "expected"), [("deadline", 12.0), ("zero", 0.0)])
def test_empty_round_duration_comes_from_the_config(
    setting: Literal["deadline", "zero"], expected: float
) -> None:
    """Nobody selected: the server waits until D, or the round takes no time."""
    config = TimingConfig(empty_round_duration=setting)
    duration = round_duration(
        [], reachable_except(), ROUND_TIMES, DEADLINE, config.empty_round_duration
    )
    assert duration == expected


def test_bad_round_inputs_are_rejected() -> None:
    """A station that does not exist, or availability of another size, is an error."""
    with pytest.raises(TimingError, match=r"\[-1, 5\] are not in 0 to 4"):
        round_duration([-1, 0, 5], reachable_except(), ROUND_TIMES, DEADLINE, "deadline")
    with pytest.raises(TimingError, match="one round"):
        round_duration([0], np.ones(3, dtype=bool), ROUND_TIMES, DEADLINE, "deadline")


# -- d(s) > D ---------------------------------------------------------------------------------
def test_only_stations_past_the_deadline_count_as_slower() -> None:
    """20 is past 12; exactly 12 is on time."""
    assert slower_than_deadline(ROUND_TIMES, DEADLINE).tolist() == [False] * 4 + [True]


def test_slow_reachable_stations_return_unless_the_switch_is_on() -> None:
    """Default (Ch3 3.4.1): the slow station returns. Q18 switch on: it does not."""
    online = reachable_except(1)
    default = TimingConfig().timeout_reachable
    assert default is False
    assert returning_stations([4, 1, 0], online, ROUND_TIMES, DEADLINE, default) == [4, 0]
    assert returning_stations([4, 1, 0], online, ROUND_TIMES, DEADLINE, True) == [0]
    assert returning_stations([], online, ROUND_TIMES, DEADLINE, default) == []
