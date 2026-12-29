"""Floors with a planted mistake, to show that validation check 3 can fail.

A check that accepts everything also accepts a correct floor, and its report looks the same. So
every report also judges these. Each selects again in the rounds of a real run, with K = 10 and
rho = 0.10. Nothing is trained, because only who is selected matters. Two things are changed so that
every mistake can show:

* A stand-in mechanism fills the places that the floor leaves. It always wants the stations with the
  lowest positions, so without a floor the others would never be selected.
* A third of the stations is offline from round 1 to round 40, as in a long power cut. Half of them
  come back for round 20 alone, and in round 41 every station is online. In a run without such a cut
  the stations that have to wait are usually all equally far behind. Then every order is right, and
  a floor with a wrong order looks like a good one.

The same replay with the right floor has to be accepted. Then a rejection is about the mistake and
not about the replay. The right floor here is written a second time, on purpose, and does not use
:mod:`ambagai.selection.floor`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction

import numpy as np
from numpy.typing import NDArray

from ambagai.experiments.check3.audit import Audit, FloorReport, Record, audit, online_lists

# A replay has at least so many rounds, because some mistakes need time to show. A shorter run's
# rounds are repeated.
MIN_ROUNDS = 150
PLACES, RHO = 10, 0.10
# The power cut: the last so many stations are offline until this round. The first few of them are
# back for one round in between.
CUT_STATIONS, CUT_TO = 15, 40
BACK_STATIONS, BACK_ROUND = 8, 20


@dataclass(frozen=True)
class Situation:
    """What a floor sees in one round.

    Attributes:
        t: the round.
        online: V(t).
        counts: c(s, t) per station.
        rho: the floor.
        places: K.
    """

    t: int
    online: Sequence[int]
    counts: NDArray[np.int64]
    rho: Fraction
    places: int


@dataclass(frozen=True)
class Choice:
    """What a floor did in one round.

    Attributes:
        behind: the stations it takes for F(t).
        picks: the ones it selected.
        selected: S(t).
    """

    behind: list[int]
    picks: list[int]
    selected: list[int]


Floor = Callable[[Situation], Choice]


# ------------------------------------------------------------------------------- parts of a floor
def _fewer_than(stations: Sequence[int], now: Situation, due: Fraction) -> list[int]:
    """List the stations with fewer selections than are due."""
    return [station for station in stations if int(now.counts[station]) < due]


def _furthest_first(behind: Sequence[int], now: Situation) -> list[int]:
    """Order stations from the fewest selections to the most."""
    return sorted(behind, key=lambda station: (int(now.counts[station]), station))


def _fill(behind: list[int], picks: list[int], now: Situation, places: int) -> Choice:
    """Let the stand-in mechanism fill the places that are left."""
    others = [station for station in now.online if station not in picks]
    return Choice(behind, picks, picks + others[: max(0, places - len(picks))])


# -------------------------------------------------------------------------------------- the floors
def right_floor(now: Situation) -> Choice:
    """Do what Eq 3.12 says."""
    behind = _fewer_than(now.online, now, now.rho * now.t)
    return _fill(behind, _furthest_first(behind, now)[: now.places], now, now.places)


def no_floor(now: Situation) -> Choice:
    """Leave everything to the mechanism."""
    return _fill([], [], now, now.places)


def one_round_late(now: Situation) -> Choice:
    """Use rho * (t - 1), the selections that were due a round ago."""
    behind = _fewer_than(now.online, now, now.rho * (now.t - 1))
    return _fill(behind, _furthest_first(behind, now)[: now.places], now, now.places)


def rounded_down(now: Situation) -> Choice:
    """Round rho * t down to a whole number: 3.1 selections due become 3."""
    behind = _fewer_than(now.online, now, Fraction(int(now.rho * now.t)))
    return _fill(behind, _furthest_first(behind, now)[: now.places], now, now.places)


def also_when_on_the_floor(now: Situation) -> Choice:
    """Take c <= rho * t for c < rho * t, so a station that has enough counts as behind."""
    due = now.rho * now.t
    behind = [station for station in now.online if int(now.counts[station]) <= due]
    return _fill(behind, _furthest_first(behind, now)[: now.places], now, now.places)


def least_behind_first(now: Situation) -> Choice:
    """Start with the stations that need it least."""
    behind = _fewer_than(now.online, now, now.rho * now.t)
    return _fill(behind, _furthest_first(behind, now)[::-1][: now.places], now, now.places)


def in_station_order(now: Situation) -> Choice:
    """Go by the position of a station and not by how far it is behind."""
    behind = _fewer_than(now.online, now, now.rho * now.t)
    return _fill(behind, behind[: now.places], now, now.places)


def half_the_places(now: Situation) -> Choice:
    """Give the floor no more than half of the places."""
    behind = _fewer_than(now.online, now, now.rho * now.t)
    return _fill(behind, _furthest_first(behind, now)[: now.places // 2], now, now.places)


def on_top_of_k(now: Situation) -> Choice:
    """Let the mechanism select K stations beside the picks of the floor."""
    behind = _fewer_than(now.online, now, now.rho * now.t)
    picks = _furthest_first(behind, now)[: now.places]
    return _fill(behind, picks, now, now.places + len(picks))


def also_offline(now: Situation) -> Choice:
    """Spend places on stations that are behind and offline."""
    behind = _fewer_than(range(len(now.counts)), now, now.rho * now.t)
    return _fill(behind, _furthest_first(behind, now)[: now.places], now, now.places)


def one_forgotten() -> Floor:
    """Leave one station out in one round, and make no other mistake in the whole run."""
    rounds_with_mistake: list[int] = []

    def floor(now: Situation) -> Choice:
        """Be right, except in the first round in which the mistake is possible."""
        right = right_floor(now)
        # With more behind than places somebody has to wait anyway.
        possible = 1 <= len(right.behind) <= now.places
        if rounds_with_mistake or not possible:
            return right
        rounds_with_mistake.append(now.t)
        kept = [station for station in right.selected if station != right.picks[-1]]
        # Another station gets the place. It stays empty when nobody else is online.
        others = [station for station in now.online if station not in right.selected]
        return replace(right, picks=right.picks[:-1], selected=kept + others[:1])

    return floor


# --------------------------------------------------------------------------------- the replay
def _with_power_cut(drawn: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Repeat the rounds of a run until there are enough, and take a third of the stations offline.

    The order of the floor can only be wrong when more stations are behind than there are places and
    some are further behind than others. So 8 of the 15 stations are back for one round, in which
    the floor selects them once. When the power is back, all stations are online: the 8 have one
    selection, the other 7 have none, all 15 are behind, and there are 10 places. This holds in
    every scenario, also where few stations are online.

    Args:
        drawn: who was online in the run.

    Returns:
        Who is online in the replay.
    """
    rounds = max(MIN_ROUNDS, len(drawn))
    online = np.resize(drawn, (rounds, drawn.shape[1]))
    online[:CUT_TO, -CUT_STATIONS:] = False
    online[BACK_ROUND - 1, -CUT_STATIONS : BACK_STATIONS - CUT_STATIONS] = True
    online[CUT_TO] = True
    return online


def _play(drawn: NDArray[np.bool_], floor: Floor) -> Iterator[Choice]:
    """Select in every round with some floor.

    Args:
        drawn: who is online.
        floor: the floor.

    Yields:
        What it did, round by round.
    """
    counts = np.zeros(drawn.shape[1], dtype=np.int64)
    for t, online in enumerate(online_lists(drawn), start=1):
        choice = floor(Situation(t, online, counts, Fraction(str(RHO)), PLACES))
        yield choice
        counts[choice.selected] += 1


def replay(record: Record, floor: Floor) -> Record:
    """Play the rounds of a run again with another floor.

    Args:
        record: the record of the run; only who was online is used.
        floor: the floor.

    Returns:
        The record of the replay. It says of itself what the floor believes, wrong or not, and its
        deficit is the right one.
    """
    drawn = _with_power_cut(record.drawn)
    choices = list(_play(drawn, floor))
    played = Record(
        seed=record.seed,
        places=PLACES,
        rho=RHO,
        drawn=drawn,
        online=online_lists(drawn),
        selected=[sorted(choice.selected) for choice in choices],
        reports=[FloorReport(0, (), 0.0)] * len(drawn),
    )
    return replace(
        played,
        reports=[
            FloorReport(len(choice.behind), tuple(sorted(choice.picks)), found.deficit)
            for choice, found in zip(choices, audit(played).rounds, strict=True)
        ],
    )


# ------------------------------------------------------------------------------ records that lie
def hidden_station(record: Record) -> Record:
    """Forget a station once, and write in the round table that it was offline."""
    wrong = replay(record, one_forgotten())
    [round_number] = audit(wrong).left_out
    [forgotten] = audit(wrong).rounds[round_number - 1].left_out
    online = [list(stations) for stations in wrong.online]
    online[round_number - 1].remove(forgotten)
    return replace(wrong, online=online)


def silent_pick(record: Record) -> Record:
    """Select everybody rightly, and leave one pick out of the floor's own report."""
    right = replay(record, right_floor)
    reports = list(right.reports)
    at = next(index for index, report in enumerate(reports) if report.picks)
    reports[at] = replace(reports[at], picks=reports[at].picks[1:])
    return replace(right, reports=reports)


# ------------------------------------------------------------------------------------ all of them
_FLOORS: dict[str, Callable[[], Floor]] = {
    "no floor at all": lambda: no_floor,
    "one station forgotten in one round": one_forgotten,
    "one round late: rho x (t - 1)": lambda: one_round_late,
    "rho x t rounded down to a whole number": lambda: rounded_down,
    "a station with exactly rho x t selections counts as behind": lambda: also_when_on_the_floor,
    "the least behind go first": lambda: least_behind_first,
    "station order and not how far behind": lambda: in_station_order,
    "only half of the places for the floor": lambda: half_the_places,
    "the floor's picks come on top of K": lambda: on_top_of_k,
    "offline stations take places": lambda: also_offline,
}
_RECORDS: dict[str, Callable[[Record], Record]] = {
    "a forgotten station is written down as offline": hidden_station,
    "the floor's own report misses a pick": silent_pick,
}


def judge_right_floor(record: Record) -> Audit:
    """Judge the replay with the right floor, which has to be accepted.

    Args:
        record: the record of a run.

    Returns:
        The verdict.
    """
    return audit(replay(record, right_floor))


def judge_wrong_floors(record: Record) -> dict[str, Audit]:
    """Judge every floor and every record with a mistake in it.

    Args:
        record: the record of a run.

    Returns:
        The verdict per mistake. All have to be rejected.
    """
    judged = {mistake: audit(replay(record, make())) for mistake, make in _FLOORS.items()}
    return judged | {mistake: audit(spoil(record)) for mistake, spoil in _RECORDS.items()}
