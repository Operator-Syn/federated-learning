"""Station round time d(s), the round deadline D and the duration of a round.

Source: Ch3 3.4.9 (Eq 3.15 and 3.16) and 3.5.4 (Eq 3.20); plan chapter 06, "Timing model".

The deadline is an option (``timing.deadline_rule``): ``fixed_p90`` is the Ch3 rule and
``predicted`` is a placeholder that says it is not implemented.

Stations are positions 0 to 46 in every array here, in the order of the client datasets, the same
order as the columns of the availability matrix.

The functions for one round take that round's times d(s, t). In the main runs these are the same
d(s) in every round. In the noise sensitivity run they change (:mod:`ambagai.timing.round_noise`),
while D always comes from the usual times d(s).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

from ambagai.config import registry as reg
from ambagai.config.schema import TimingConfig
from ambagai.timing.draws import StationSpeeds, TimingError, check_positive


# ------------------------------------------------------------------------ station round time
def _check_training_rows(n_train: np.ndarray, n_speeds: int) -> None:
    """Check that there is one training-row count per station and that none is negative.

    A count of 0 is allowed: a station without training rows still uploads, so only its training
    time is 0.

    Args:
        n_train: training rows per station.
        n_speeds: how many stations have a drawn speed.

    Raises:
        TimingError: when the lengths differ or a count is negative or not a number.
    """
    if n_train.shape != (n_speeds,):
        raise TimingError(
            f"got training-row counts with shape {n_train.shape} for {n_speeds} stations; "
            "pass one count per station, in client order"
        )
    if not np.all(np.isfinite(n_train) & (n_train >= 0)):
        raise TimingError("training-row counts must be 0 or more for every station")


def station_round_times(
    n_train: np.ndarray, local_epochs: int, speeds: StationSpeeds, model_size: float
) -> np.ndarray:
    """Return the round time of every station (Eq 3.15).

        d(s) = n(s) * E * u(s) + B / b(s)

    Training time is the station's training rows times the local epochs times its time per row, and
    upload time is the model size divided by its bandwidth. With n = 200 rows, E = 2, u = 0.01,
    B = 50 and b = 10, d = 200 x 2 x 0.01 + 50 / 10 = 4 + 5 = 9.

    Args:
        n_train: n(s), training rows per station, in client order.
        local_epochs: E (``train.local_epochs``).
        speeds: u(s) and b(s) from :mod:`ambagai.timing.draws`, or one row of them per round.
        model_size: B, in the bandwidth's unit (bytes by default).

    Returns:
        d(s) per station, or d(s, t) with one row per round.

    Raises:
        TimingError: when a count is unusable or a round time is not a positive finite number.
    """
    rows = np.asarray(n_train, dtype=float)
    _check_training_rows(rows, speeds.time_per_sample.shape[-1])
    training = rows * local_epochs * speeds.time_per_sample
    upload = model_size / speeds.bandwidth
    round_times = training + upload
    check_positive("round time", round_times, "the timing medians and the model size")
    return round_times


# ---------------------------------------------------------------------------------- deadline
class DeadlineRule(Protocol):
    """What every ``timing.deadline_rule`` provides."""

    def deadline(self, round_times: np.ndarray) -> float:
        """Return D for the given station round times."""
        ...


@dataclass(frozen=True)
class FixedP90Rule:
    """The deadline fixed before training (registry ``fixed_p90``, Eq 3.16).

    Attributes:
        config: the ``timing`` section.
    """

    config: TimingConfig

    def deadline(self, round_times: np.ndarray) -> float:
        """Return the deadline.

            D = deadline_scale * 1.5 * P90[d(1), ..., d(47)]

        Sort the 47 round times, find the value within which 90 percent of the stations finish, and
        multiply it by 1.5 and by the sensitivity scale (1, or 0.5 and 1.5 in the sensitivity runs).
        With round times 1, 2, ..., 11 the 90th percentile is 10, so D = 1 x 1.5 x 10 = 15, and the
        scale 0.5 gives 7.5.

        When the percentile falls between two stations it is read off the straight line between
        them. For 47 stations that is 0.4 of the way from the 42nd to the 43rd fastest.

        Args:
            round_times: d(s) of every station.

        Returns:
            D, the same for every round of the run.
        """
        config = self.config
        percentile = np.percentile(round_times, config.deadline_percentile)
        return float(config.deadline_scale * config.deadline_multiplier * percentile)


@dataclass(frozen=True)
class PredictedDeadlineRule:
    """A deadline predicted each round, as in FedBalancer (registry ``predicted``): a stub.

    Ch3 3.4.9 names it as an option but warns that the two approaches would then face different
    deadlines, so the timing model would act as a second mechanism in the comparison.

    Attributes:
        config: the ``timing`` section.
    """

    config: TimingConfig

    def deadline(self, round_times: np.ndarray) -> float:
        """Refuse, because the rule is not implemented.

        Args:
            round_times: d(s) of every station; not used.

        Raises:
            NotImplementedError: always, pointing at the plan page that explains why.
        """
        raise NotImplementedError(
            "timing.deadline_rule 'predicted' is not implemented: it would give the two approaches "
            "different deadlines (see docs/plan/06-availability-and-timing.md); "
            "use timing.deadline_rule: fixed_p90"
        )


def compute_deadline(round_times: np.ndarray, config: TimingConfig) -> float:
    """Return D with the rule named in ``timing.deadline_rule``.

    Args:
        round_times: d(s) of every station.
        config: the ``timing`` section.

    Returns:
        D.

    Raises:
        TimingError: when there is no station to take the percentile of.
        NotImplementedError: under ``predicted``.
    """
    if round_times.size == 0:
        raise TimingError("the deadline needs at least one station round time")
    rule: DeadlineRule = reg.DEADLINE_RULES.get_entry(config.deadline_rule).resolve()(config)
    return rule.deadline(round_times)


def slower_than_deadline(round_times: np.ndarray, deadline: float) -> np.ndarray:
    """Mark the times past the deadline; a station that finishes exactly at D is on time.

    Args:
        round_times: d(s) of every station, or d(s, t) in any shape.
        deadline: D.

    Returns:
        True or False per time, in the same shape. For d(s) the sum is ``n_stations_d_gt_D``.
    """
    return round_times > deadline


# -------------------------------------------------------------------------------- one round
def _check_selected(selected: Sequence[int], reachable: np.ndarray, n_stations: int) -> np.ndarray:
    """Return the selected stations as an index array after checking them.

    Without the range check a position of -1 would silently mean the last station.

    Args:
        selected: positions of the selected stations.
        reachable: one True or False per station.
        n_stations: how many stations have a round time.

    Returns:
        The positions as integers (empty when nobody is selected).

    Raises:
        TimingError: when ``reachable`` has another length, or a position is not a station.
    """
    if reachable.shape != (n_stations,):
        raise TimingError(
            f"reachable has shape {reachable.shape} but there are {n_stations} stations; "
            "pass one round (one row) of the availability matrix"
        )
    positions = [int(station) for station in selected]
    outside = [station for station in positions if not 0 <= station < n_stations]
    if outside:
        raise TimingError(f"selected stations {outside} are not in 0 to {n_stations - 1}")
    return np.array(positions, dtype=np.intp)


def round_duration(
    selected: Sequence[int],
    reachable: np.ndarray,
    round_times: np.ndarray,
    deadline: float,
    empty_round_duration: Literal["deadline", "zero"],
) -> float:
    """Return how long one round lasts (Eq 3.20).

        RD(t) = min{ D, max over s in S(t) of d(s, t) }
        d(s, t) = the station's time in round t if it can be reached, otherwise D

    Take the largest round time among the selected stations, counting D for one that cannot be
    reached, and keep it only if it is smaller than D. With D = 12 and selected stations taking 4, 7
    and 9, RD = min(12, 9) = 9. If one of them cannot be reached, RD = min(12, 12) = 12. If one
    takes 20, RD = min(12, 20) = 12.

    Eq 3.20 says nothing about a round in which nobody is selected, so that case comes from
    ``timing.empty_round_duration``. The result is the same under both ``timing.timeout_reachable``
    settings, because a station slower than D makes the round last D either way.

    Args:
        selected: positions of S(t).
        reachable: the round's row of the availability matrix, one True or False per station.
        round_times: d(s, t), every station's time in this round.
        deadline: D.
        empty_round_duration: ``deadline`` (the server waits until D) or ``zero``.

    Returns:
        RD(t).
    """
    stations = _check_selected(selected, reachable, round_times.size)
    if stations.size == 0:
        return deadline if empty_round_duration == "deadline" else 0.0
    times = np.where(reachable[stations], round_times[stations], deadline)
    return float(min(deadline, times.max()))


def returning_stations(
    selected: Sequence[int],
    reachable: np.ndarray,
    round_times: np.ndarray,
    deadline: float,
    timeout_reachable: bool,
) -> list[int]:
    """Return which selected stations send a model update back.

    By default every selected station that can be reached returns, however slow it is (Ch3 3.4.1).
    With ``timing.timeout_reachable`` on, as in the noise sensitivity run, one with d(s, t) > D is
    late and its update is dropped. With D = 12 and reachable stations taking 9 and 20, both return
    by default and only the first returns with the switch on. Each round is judged on its own times,
    so a station that is late in one round can return in the next.

    Args:
        selected: positions of S(t).
        reachable: the round's row of the availability matrix, one True or False per station.
        round_times: d(s, t), every station's time in this round.
        deadline: D.
        timeout_reachable: the config switch.

    Returns:
        Positions of the returning stations, in the order they were selected.
    """
    stations = _check_selected(selected, reachable, round_times.size)
    returns = reachable.astype(bool)
    if timeout_reachable:
        returns = returns & ~slower_than_deadline(round_times, deadline)
    return [int(station) for station in stations if returns[station]]
