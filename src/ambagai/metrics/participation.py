"""How often each station took part, and how evenly (Ch3 3.5.1, Eq 3.17).

Everything here starts from lists of stations, one list per round, which are columns of
``rounds.parquet``: ``aggregated`` for the participation rate and ``selected`` for the selection
rate.
A station that was selected but offline, late, failed or rejected is not in ``aggregated``, so it
did not take part. Stations are positions 0 to 46.

How evenly the rates are spread has no measure in Ch3. Two are given, the standard deviation and
Jain's index (``ASSUMPTION``, plan chapter 10). This module needs NumPy only.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


class ParticipationError(ValueError):
    """The rounds cannot give a participation rate."""


def count_rounds(stations_by_round: Sequence[Sequence[int]], n_stations: int) -> NDArray[np.int64]:
    """Count in how many rounds each station is listed.

    Args:
        stations_by_round: one list of stations per round, possibly empty.
        n_stations: how many stations the run has.

    Returns:
        One count per station.

    Raises:
        ParticipationError: when a round lists a station twice or one the run does not have.
    """
    counts = np.zeros(n_stations, dtype=np.int64)
    for number, stations in enumerate(stations_by_round, start=1):
        listed = [int(station) for station in stations]
        if len(set(listed)) != len(listed) or not set(listed) <= set(range(n_stations)):
            raise ParticipationError(f"round {number} lists {listed} for {n_stations} stations")
        counts[listed] += 1
    return counts


def round_rates(stations_by_round: Sequence[Sequence[int]], n_stations: int) -> NDArray[np.float64]:
    """Return the share of rounds in which each station is listed.

        u(s) = rounds in which s is listed / T

    With the lists of averaged stations this is the participation rate (Eq 3.17): a station averaged
    in 18 of 150 rounds has 18 / 150 = 0.12. With the lists of selected stations it is the
    selection rate.

    Args:
        stations_by_round: one list of stations for each of the T rounds.
        n_stations: how many stations the run has.

    Returns:
        One rate per station, from 0 to 1.

    Raises:
        ParticipationError: when there is no round, or a list is not possible.
    """
    if not len(stations_by_round):
        raise ParticipationError("a rate over the rounds needs at least one round")
    return count_rounds(stations_by_round, n_stations) / len(stations_by_round)


def stations_below(rates: NDArray[np.float64], limit: float) -> list[int]:
    """List the stations with a rate under a limit.

    A station exactly at the limit is not below it: with a target of 0.10, 15 of 150 rounds is
    enough and 14 of 150 is not. Both sides are the nearest number the computer has to the same
    fraction, so the comparison is exact.

    Args:
        rates: one rate per station.
        limit: the participation target (0.10) or the floor rho.

    Returns:
        Their positions.
    """
    return [int(station) for station in np.flatnonzero(rates < limit)]


def rate_spread(rates: NDArray[np.float64]) -> float:
    """Return the standard deviation of the rates.

        sd = root of the mean of (u(s) - mean)^2

    It divides by the number of stations, because these are all stations and not a sample. Rates of
    0.1 and 0.3 have the mean 0.2, both are 0.1 away from it, and the result is 0.1.

    Args:
        rates: one rate per station.

    Returns:
        The spread, 0 when every station has the same rate.
    """
    return float(np.std(rates))


def jain_index(rates: NDArray[np.float64]) -> float | None:
    """Return Jain's index of evenness.

        J = (sum of u(s))^2 / (number of stations * sum of u(s)^2)

    With rates 0.6, 0.4, 0.4 and 0 the sum is 1.4 and the squares add up to
    0.36 + 0.16 + 0.16 + 0 = 0.68, so J = 1.4 x 1.4 / (4 x 0.68) = 1.96 / 2.72 = 0.72. It is 1 when
    all rates are equal and 1 / 47 when a single one of 47 stations ever took part.

    Args:
        rates: one rate per station.

    Returns:
        J, or None when no station ever took part: that would be 0 divided by 0.
    """
    squares = float(np.sum(rates**2))
    if squares == 0:
        return None
    return float(np.sum(rates)) ** 2 / (len(rates) * squares)


def slot_share(
    picked_by_round: Sequence[Sequence[int]], selected_by_round: Sequence[Sequence[int]]
) -> float | None:
    """Return the share of all selection slots that went to certain picks, such as the floor's.

    With 300 floor picks among 1,500 selected stations it is 300 / 1,500 = 0.20.

    Args:
        picked_by_round: the picks in question, one list per round.
        selected_by_round: every selected station, one list per round.

    Returns:
        The share, or None when nobody was selected in any round.
    """
    slots = sum(len(selected) for selected in selected_by_round)
    return sum(len(picked) for picked in picked_by_round) / slots if slots else None
