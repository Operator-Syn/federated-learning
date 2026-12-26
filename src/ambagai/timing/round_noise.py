"""Station speeds that change from round to round (sensitivity run, plan chapter 06).

In the main runs a station keeps one time per sample u(s) and one bandwidth b(s) for the whole run
(Ch3 3.4.9). In real use the same computer and connection are faster on some days than on others.
This module gives each station its own pair in every round:

    u(s, t) = u(s) * exp(level * Z_u(s, t)),   Z_u(s, t) ~ Normal(0, 1)
    b(s, t) = b(s) * exp(level * Z_b(s, t)),   Z_b(s, t) ~ Normal(0, 1)

Each value is the station's usual one times a random factor whose middle value is e^0 = 1. With
level 0.2 and a usual bandwidth of 100, a draw of Z = 1 gives 100 x e^0.2 = 122 and a draw of Z = -1
gives 100 x e^-0.2 = 82. The round time d(s, t) then follows from Eq 3.15 with that round's pair.

``timing.per_round_jitter`` is the level. At 0, the default, nothing is drawn and every round has
the usual times exactly. The form of the noise and its levels are an ``ASSUMPTION``: the stations
keep no records of their connections.

Everything is drawn for all stations and all rounds before training starts, from a stream that
nothing else uses. It therefore never depends on who is selected, and both approaches meet the same
slow rounds under one seed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ambagai.config.schema import ResolvedConfig
from ambagai.timing.draws import StationSpeeds, TimingError
from ambagai.timing.events import log_round_times
from ambagai.timing.round_time import slower_than_deadline, station_round_times
from ambagai.timing.run_timing import RunTiming


@dataclass(frozen=True)
class RoundTimes:
    """Every station's round time in every round of a run. Built by :func:`draw_round_times`.

    Attributes:
        level: ``timing.per_round_jitter``; 0 means that every row is the same.
        times: d(s, t) with shape ``[T, stations]``, read-only; row t - 1 is round t and the
            columns are in client order.
        deadline: D from the usual times (Eq 3.16), the same in every round.
    """

    level: float
    times: NDArray[np.float64]
    deadline: float

    def in_round(self, round_number: int) -> NDArray[np.float64]:
        """Return the station times of one round, counted from 1 as in Ch3.

        Pass the result to :func:`ambagai.timing.round_time.round_duration` and
        :func:`ambagai.timing.round_time.returning_stations`.

        Args:
            round_number: t, from 1 to T.

        Returns:
            d(s, t) per station.

        Raises:
            TimingError: when the run has no such round. Without the check round 0 would silently
                mean the last one.
        """
        if not 1 <= round_number <= len(self.times):
            raise TimingError(f"round {round_number} is not in 1 to {len(self.times)}")
        return self.times[round_number - 1]

    def late(self) -> NDArray[np.bool_]:
        """Mark the station rounds with d(s, t) > D, whether or not the station is selected.

        Returns:
            Booleans of shape ``[T, stations]``.
        """
        return slower_than_deadline(self.times, self.deadline)


def noisy_speeds(
    speeds: StationSpeeds, level: float, n_rounds: int, rng: np.random.Generator
) -> StationSpeeds:
    """Give every station its own time per sample and bandwidth in every round.

        value(s, t) = usual value(s) * exp(level * Z(s, t))

    With level 0.2, 9 in 10 factors lie between e^(-0.2 x 1.645) = 0.72 and e^(0.2 x 1.645) = 1.39.
    The two values get separate draws, because a bad signal does not slow the computer. The factors
    are not clipped: a rare very slow round is what the sensitivity run is about, and the deadline
    already limits how long a round can last.

    Args:
        speeds: the usual pair of every station.
        level: the spread on the log scale (``timing.per_round_jitter``).
        n_rounds: T.
        rng: the seed's ``round_noise`` stream.

    Returns:
        The pairs, each array with shape ``[n_rounds, stations]``.
    """
    # One block per round, holding the draws for u and then those for b. A longer run therefore
    # starts with exactly the rounds of a shorter one.
    draws = rng.standard_normal((n_rounds, 2, speeds.bandwidth.size))
    factors = np.exp(level * draws)
    return StationSpeeds(
        time_per_sample=speeds.time_per_sample * factors[:, 0],
        bandwidth=speeds.bandwidth * factors[:, 1],
    )


def fixed_times(round_times: NDArray[np.float64], n_rounds: int) -> NDArray[np.float64]:
    """Repeat the usual times for every round without copying them.

    Args:
        round_times: d(s) per station.
        n_rounds: T.

    Returns:
        A read-only view of shape ``[n_rounds, stations]`` whose rows are all ``round_times``.
    """
    return np.broadcast_to(round_times, (n_rounds, round_times.size))


def draw_round_times(
    config: ResolvedConfig, n_train: np.ndarray, timing: RunTiming, rng: np.random.Generator
) -> RoundTimes:
    """Give every station a time for every round, before round 1.

    An engine calls this in every run. With the noise off it returns the usual times and leaves
    ``rng`` untouched, so the engine needs no special case.

    Args:
        config: the resolved run config; ``timing.per_round_jitter``, ``fl.T`` and
            ``train.local_epochs`` are read.
        n_train: n(s), the same counts that ``timing`` was built from.
        timing: the run's usual speeds, times and deadline.
        rng: the seed's noise stream at its start, ``derive_streams(seed).round_noise``.

    Returns:
        The times of all rounds, with the deadline of ``timing``.
    """
    level, n_rounds = config.timing.per_round_jitter, config.fl.T
    if level == 0:
        times = fixed_times(timing.round_times, n_rounds)
    else:
        speeds = noisy_speeds(timing.speeds, level, n_rounds, rng)
        times = station_round_times(n_train, config.train.local_epochs, speeds, timing.model_size)
        # One table serves the whole run, so a change made in one round must not reach the next.
        times.setflags(write=False)
    round_times = RoundTimes(level=level, times=times, deadline=timing.deadline)
    log_round_times(round_times)
    return round_times
