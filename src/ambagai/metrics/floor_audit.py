"""Work out again, from what a run wrote down, whether the participation floor did its job.

Chapter 3 (3.4.5, Eq 3.12) promises for round t, with c(s, t) the rounds station s was selected in
before::

    F(t) = online stations with c(s, t) < rho * t
    at most K stations in F(t): all of them are selected
    more than K:                the K with the smallest c(s, t) are selected

This module needs only who was online and who was selected in every round. It counts c(s, t) itself
and never looks at what the floor says it did, so a mistake in :mod:`ambagai.selection.floor` cannot
hide here. It shares no code with it for the same reason. Validation check 3 judges by it, and every
run with a floor reports ``floor_violations`` from it. It needs NumPy only.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class FloorRound:
    """What the floor should have done in one round, beside what was done.

    Attributes:
        number: t, from 1.
        behind: F(t), the online stations that are behind the floor.
        taken: the stations of F(t) that were selected.
        waiting: the stations of F(t) that were not.
        overtaken: the stations in ``waiting`` that had fewer selections than a station the round
            did select from F(t), or all of ``waiting`` when a place went to a station that is not
            behind.
        uneven: whether the stations of F(t) differ in how far they are behind.
        places: K.
        deficit: how many selections the station furthest behind is short of rho * t, online or
            not; 0 when none is behind.
    """

    number: int
    behind: tuple[int, ...]
    taken: tuple[int, ...]
    waiting: tuple[int, ...]
    overtaken: tuple[int, ...]
    uneven: bool
    places: int
    deficit: float

    @property
    def over_full(self) -> bool:
        """Whether more stations were behind than there are places, so some have to wait."""
        return len(self.behind) > self.places

    @property
    def order_matters(self) -> bool:
        """Whether a wrong choice was possible among the stations of a round that is over-full.

        When all of them are equally far behind, any K of them are a right choice.
        """
        return self.over_full and self.uneven

    @property
    def left_out(self) -> tuple[int, ...]:
        """The stations that had to be selected and were not: none may wait when there is room."""
        return () if self.over_full else self.waiting

    @property
    def passed_over(self) -> tuple[int, ...]:
        """The stations that waited although others were less far behind, with too few places."""
        return self.overtaken if self.over_full else ()


def _behind(counts: NDArray[np.int64], t: int, rho: Fraction) -> NDArray[np.bool_]:
    """Mark the stations with c(s, t) < rho * t.

    With rho = 0.10 = 1/10 both sides are multiplied by 10, so only whole numbers are compared: 3
    selections before round 31 give 3 * 10 = 30 < 1 * 31, which is behind; before round 30 they give
    30 < 30, which is not.

    Args:
        counts: c(s, t) per station.
        t: the round.
        rho: the floor.

    Returns:
        True or False per station.
    """
    return counts * rho.denominator < rho.numerator * t


def _overtaken(
    counts: NDArray[np.int64], taken: Sequence[int], waiting: Sequence[int], places: int
) -> list[int]:
    """List the waiting stations whose place went to a station that needed it less.

    Args:
        counts: c(s, t) per station.
        taken: the stations of F(t) that were selected.
        waiting: the ones that were not.
        places: K.

    Returns:
        Their positions.
    """
    if len(taken) < places:
        return list(waiting)
    most = max(int(counts[station]) for station in taken)
    return [station for station in waiting if counts[station] < most]


def _audit_round(
    t: int,
    online: Sequence[int],
    selected: Sequence[int],
    counts: NDArray[np.int64],
    rho: Fraction,
    places: int,
) -> FloorRound:
    """Hold one round against the rule.

    Args:
        t: the round.
        online: V(t).
        selected: S(t).
        counts: c(s, t) per station, before this round.
        rho: the floor.
        places: K.

    Returns:
        The round.
    """
    is_behind = _behind(counts, t, rho)
    chosen = {int(station) for station in selected}
    behind = sorted(int(station) for station in online if is_behind[station])
    taken = [station for station in behind if station in chosen]
    waiting = [station for station in behind if station not in chosen]
    return FloorRound(
        number=t,
        behind=tuple(behind),
        taken=tuple(taken),
        waiting=tuple(waiting),
        overtaken=tuple(_overtaken(counts, taken, waiting, places)),
        uneven=len({int(counts[station]) for station in behind}) > 1,
        places=places,
        deficit=max(0.0, float(rho * t - int(counts.min()))),
    )


def audit_floor(
    online_by_round: Sequence[Sequence[int]],
    selected_by_round: Sequence[Sequence[int]],
    rho: float,
    places: int,
    n_stations: int,
) -> list[FloorRound]:
    """Hold every round of a run against the rule of the floor.

    Args:
        online_by_round: V(t), one list per round.
        selected_by_round: S(t), one list per round.
        rho: the floor, taken as the decimal number it is written as.
        places: K.
        n_stations: how many stations the run has.

    Returns:
        One entry per round.
    """
    exact = Fraction(str(rho))
    counts = np.zeros(n_stations, dtype=np.int64)
    rounds = []
    for t, (online, selected) in enumerate(
        zip(online_by_round, selected_by_round, strict=True), start=1
    ):
        rounds.append(_audit_round(t, online, selected, counts, exact, places))
        counts[list(selected)] += 1
    return rounds


def count_waits(rounds: Sequence[FloorRound]) -> int:
    """Count the rounds in which an online station behind the floor was not selected.

    With a floor that works, this happens only when more than K stations are behind, and it is no
    mistake then (Ch3 3.5 asks for the number in Experiment 2).

    Args:
        rounds: the audited rounds.

    Returns:
        The number of rounds.
    """
    return sum(bool(one.waiting) for one in rounds)


def count_violations(rounds: Sequence[FloorRound]) -> int:
    """Count the rounds in which the floor broke its rule, in either way.

    Args:
        rounds: the audited rounds.

    Returns:
        Rounds in which a station was left out although there was room, or was passed over although
        it was further behind. A floor that works gives 0.
    """
    return sum(bool(one.left_out or one.passed_over) for one in rounds)
