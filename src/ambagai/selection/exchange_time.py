"""Learn how long each station takes from the rounds it answered in (RBCS-F's bandit).

Source: T. Huang et al. (2021), section 4.4, Eq 14 and 16 to 19, p. 6 and 7; Algorithm 2, p. 8. The
specification with every value and page is in ``docs/mechanism_review.md``.

The server does not know a station's time before the station has answered. It starts by expecting 0
and learns from every answer. For each station it keeps a small table H and a list b, and a ridge
regression turns them into the expected time::

    H = ridge * I + sum of c c'          theta = H^-1 b
    b = sum of time * c                  expected = c' theta

c is the station's context: three numbers known before the round. With ridge = 1, the context
(1, 0, 1) and one answer after 6 seconds, the expected time is 6 x 2 / (1 + 2) = 4 seconds, and
after three such answers 6 x 6 / (1 + 6) = 5.1. The estimate starts low and closes in on 6.

The mechanism uses the lower end of what is still likely::

    lowest = max(expected - exploration * sqrt(c' H^-1 c), 0)

A station that never answered has a lowest time of 0, so it looks fast and gets tried.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

# 1 / computing share, cold start, model size / bandwidth (p. 6).
CONTEXT_SIZE = 3


@dataclass(frozen=True)
class TimeEstimate:
    """What the server expects of every station before a round.

    Attributes:
        expected: the expected time, one per station (tau-hat).
        lowest: the lower confidence bound, never below 0 (tau-bar, Eq 19).
    """

    expected: NDArray[np.float64]
    lowest: NDArray[np.float64]


class ExchangeTimes:
    """One ridge regression per station.

    Attributes:
        ridge: lambda, how strongly an estimate from few answers is pulled towards 0.
        exploration: alpha, how far the lowest time lies below the expected one.
        tables: H of every station, shape (stations, 3, 3).
        sums: b of every station, shape (stations, 3).
    """

    def __init__(self, n_stations: int, ridge: float, exploration: float) -> None:
        """Start without any answer: H = ridge * I and b = 0 (Algorithm 2, line 2).

        Args:
            n_stations: how many stations the run has.
            ridge: lambda, above 0.
            exploration: alpha, 0 or more.
        """
        self.ridge = ridge
        self.exploration = exploration
        self.tables: NDArray[np.float64] = np.tile(ridge * np.eye(CONTEXT_SIZE), (n_stations, 1, 1))
        self.sums: NDArray[np.float64] = np.zeros((n_stations, CONTEXT_SIZE))

    def estimate(self, contexts: NDArray[np.float64]) -> TimeEstimate:
        """Work out every station's expected and lowest time (Algorithm 2, lines 7 to 9).

        Args:
            contexts: c of every station for this round, shape (stations, 3).

        Returns:
            The estimates, one of each per station.
        """
        # H^-1 c for every station at once. H is symmetric, so c' H^-1 b = (H^-1 c)' b.
        solved = np.linalg.solve(self.tables, contexts[:, :, np.newaxis])[:, :, 0]
        expected = np.einsum("sc,sc->s", solved, self.sums)
        width = np.sqrt(np.einsum("sc,sc->s", solved, contexts))
        # Eq 19 stops at 0. Line 9 of Algorithm 2 leaves that out, but a time is never negative.
        lowest = np.maximum(expected - self.exploration * width, 0.0)
        return TimeEstimate(expected, lowest)

    def learn(self, station: int, context: NDArray[np.float64], time: float) -> None:
        """Add one answer (Algorithm 2, lines 15 and 16).

        Args:
            station: the station that answered.
            context: its c in that round.
            time: how long it took.
        """
        self.tables[station] += np.outer(context, context)
        self.sums[station] += time * context
