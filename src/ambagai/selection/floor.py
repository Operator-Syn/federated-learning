"""The participation floor, a wrapper around any mechanism (Ch3 3.4.5, Eq 3.12).

In round t a checked-in station is a floor station when it was selected fewer than rho x t times so
far::

    F(t) = { s in V(t) : c(s, t) < rho * t }

Floor stations are selected first, the one furthest behind before the others, up to K. The mechanism
inside fills the places that are left by its own rule and averages with its own weights, so the
wrapper knows nothing about it. With rho = 0 nobody is ever behind, and the mechanism works as
published (Ch3 3.4.2).

The comparison is made with whole fractions and not with rounded decimals. The floors of Experiment
2 (0.05 to 0.20) give the same answer either way. Another one might not: on a computer 0.07 x 100 is
7.000000000000001, so a station with exactly 7 selections in round 100 would wrongly be behind.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ambagai.config.schema import FloorConfig
from ambagai.logging.events import log_event
from ambagai.selection.base import Params, RunContext, SelectionError, Selector, SelectorState

_LOG = logging.getLogger(__name__)


# ------------------------------------------------------------------------------------- the rule
def selections_due(rho: float, t: int) -> Fraction:
    """Return rho x t, how often a station should have been selected by round t.

    With rho = 0.10 it is 4 in round 40.

    Args:
        rho: the floor, taken as the decimal number it is written as.
        t: the round, from 1.

    Returns:
        The exact fraction.
    """
    return Fraction(str(rho)) * t


def stations_behind(stations: Sequence[int], counts: np.ndarray, due: Fraction) -> list[int]:
    """Return the stations with fewer selections than are due, F(t) of Eq 3.12.

    With 4 due, a station with 3 selections is behind and one with 4 is not.

    Args:
        stations: the stations the floor may take.
        counts: c(s, t), rounds each station was selected in before this one.
        due: rho x t.

    Returns:
        The stations behind, in the order they were given.
    """
    return [station for station in stations if int(counts[station]) < due]


def largest_deficit(counts: np.ndarray, due: Fraction) -> float:
    """Return how many selections the station furthest behind is short, over all stations.

    With 4 due and the counts 5, 3 and 1 it is 4 - 1 = 3. It is 0 when no station is behind.

    Args:
        counts: c(s, t).
        due: rho x t.

    Returns:
        The largest shortfall.
    """
    return float(max(due - int(counts.min()), Fraction(0)))


# ---------------------------------------------------------------------------------- the settings
def _shuffled(stations: list[int], rng: np.random.Generator) -> list[int]:
    """Return the stations in a random order. Nothing is drawn when there is none."""
    return [stations[i] for i in rng.permutation(len(stations))] if stations else []


def _in_station_order(stations: list[int], rng: np.random.Generator) -> list[int]:
    """Return the stations by position, without drawing anything."""
    return sorted(stations)


def _only_checked_in(candidates: Sequence[int], checked_in: Sequence[int]) -> Sequence[int]:
    """Take floor stations from V(t), as Eq 3.12 says, also when the mechanism cannot see it."""
    return checked_in


def _every_candidate(candidates: Sequence[int], checked_in: Sequence[int]) -> Sequence[int]:
    """Take floor stations from whatever the mechanism may choose from."""
    return candidates


# selection.floor.tie_break: the order of stations that are equally far behind.
_TIE_BREAKS: dict[str, Callable[[list[int], np.random.Generator], list[int]]] = {
    "random": _shuffled,
    "station_index": _in_station_order,
}
# selection.floor.candidates: which stations the floor may take.
_POOLS: dict[str, Callable[[Sequence[int], Sequence[int]], Sequence[int]]] = {
    "checked_in": _only_checked_in,
    "all": _every_candidate,
}


# ----------------------------------------------------------------------------------- the wrapper
@dataclass(frozen=True)
class _FloorRound:
    """What the floor did in one round, for its record.

    Attributes:
        set_size: how many stations were behind and could be taken, the size of F(t).
        picks: the ones that were taken.
        deficit: the largest shortfall among all stations.
    """

    set_size: int = 0
    picks: tuple[int, ...] = ()
    deficit: float = 0.0


def _log_too_many_behind(t: int, n_behind: int, k: int) -> None:
    """Log a round in which more stations are behind than there are places, |F(t)| > K.

    Only then may the floor leave a checked-in station waiting (Ch3 3.4.5).

    Args:
        t: the round.
        n_behind: the size of F(t).
        k: places in the round.
    """
    if n_behind <= k:
        return
    log_event(
        _LOG,
        "floor_over_full",
        f"round {t}: {n_behind} checked-in stations are behind the floor and only {k} can be "
        f"selected, so {n_behind - k} wait",
        round=t,
        behind=n_behind,
        places=k,
    )


class ParticipationFloor:
    """Any mechanism, with the stations furthest behind selected first.

    Attributes:
        name: the name of the mechanism inside.
        sees_availability: the same as for the mechanism inside. The floor itself always knows who
            checked in.
    """

    def __init__(self, inner: Selector, config: FloorConfig) -> None:
        """Put the floor around a mechanism.

        Args:
            inner: the mechanism.
            config: the ``selection.floor`` section.
        """
        self.name = inner.name
        self.sees_availability = inner.sees_availability
        self._inner = inner
        self._rho = config.rho
        self._break_ties = _TIE_BREAKS[config.tie_break]
        self._pool = _POOLS[config.candidates]
        self._ties: np.random.Generator | None = None
        self._round = _FloorRound()

    def reset(self, ctx: RunContext) -> None:
        """Start a new run, for the floor and for the mechanism inside.

        Args:
            ctx: the run's context; the floor takes the stream ``floor_ties`` from it.
        """
        self._ties = ctx.streams.floor_ties
        self._round = _FloorRound()
        self._inner.reset(ctx)

    def _furthest_behind(self, stations: list[int], counts: np.ndarray, k: int) -> list[int]:
        """Return up to k stations, the fewest selections first.

        Args:
            stations: the stations behind the floor.
            counts: c(s, t).
            k: how many to take.

        Returns:
            The floor picks.

        Raises:
            SelectionError: when no run was started.
        """
        if self._ties is None:
            raise SelectionError("call reset(ctx) before the first round")
        # Sorting keeps the order of stations with equal counts, which the tie break has just set.
        in_tie_order = self._break_ties(stations, self._ties)
        return sorted(in_tie_order, key=lambda station: int(counts[station]))[:k]

    def select(
        self,
        t: int,
        candidates: list[int],
        checked_in: list[int],
        k: int,
        counts: np.ndarray,
        rng: np.random.Generator,
    ) -> list[int]:
        """Take the floor stations, then let the mechanism fill the places that are left.

        Args:
            t: the round, from 1.
            candidates: the stations the mechanism's own rule may choose from.
            checked_in: V(t).
            k: how many stations to select.
            counts: c(s, t), rounds each station was selected in before round t.
            rng: the mechanism's stream. The floor passes it on untouched.

        Returns:
            S(t): the floor picks, then the mechanism's choice.

        Raises:
            SelectionError: when no run was started, or the mechanism refuses its input.
        """
        due = selections_due(self._rho, t)
        behind = stations_behind(self._pool(candidates, checked_in), counts, due)
        picks = self._furthest_behind(behind, counts, k)
        self._round = _FloorRound(len(behind), tuple(picks), largest_deficit(counts, due))
        _log_too_many_behind(t, len(behind), k)
        others = [station for station in candidates if station not in picks]
        return picks + self._inner.select(t, others, checked_in, k - len(picks), counts, rng)

    def aggregate(
        self,
        w_global: Params,
        updates: dict[int, Params],
        selected: Sequence[int],
        returned: Sequence[int],
    ) -> Params:
        """Average as the mechanism does. A floor pick gets no other weight than any station."""
        return self._inner.aggregate(w_global, updates, selected, returned)

    def observe(
        self,
        t: int,
        selected: Sequence[int],
        returned: Sequence[int],
        times: Mapping[int, float],
    ) -> None:
        """Pass the finished round on. The floor itself goes by the counts it is given."""
        self._inner.observe(t, selected, returned, times)

    def state_for_log(self) -> SelectorState:
        """Return the mechanism's report with what the floor did in this round."""
        state = self._inner.state_for_log()
        state["floor_set_size"] = self._round.set_size
        state["floor_picks"] = list(self._round.picks)
        state["floor_deficit"] = self._round.deficit
        return state

    def state_to_save(self) -> dict[str, np.ndarray]:
        """Return the mechanism's state. The round loop saves the counts and the streams."""
        return self._inner.state_to_save()

    def restore(self, state: Mapping[str, np.ndarray]) -> None:
        """Hand the saved state back to the mechanism.

        Args:
            state: what :meth:`state_to_save` returned.
        """
        self._inner.restore(state)
