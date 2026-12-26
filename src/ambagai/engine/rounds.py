"""One synchronous round, without the training itself (plan chapter 02, Ch3 3.4.1 and 3.4.4).

These functions answer three questions the loop asks every round: which stations may be selected,
whether a selection is usable, and what became of the selected stations. They use positions only (0
to 46, in sorted station-id order) and need neither torch nor a real mechanism, so every rule can be
tested on a hand-made round.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ambagai.config.schema import TimingConfig
from ambagai.selection.base import SelectionError
from ambagai.timing.round_time import returning_stations, round_duration


@dataclass(frozen=True)
class RoundOutcome:
    """What the selection of one round led to.

    Attributes:
        returned: the stations that answered, in the order they were selected. A(t), whose updates
            are averaged, is this list without the updates the server rejects
            (:mod:`ambagai.engine.updates`).
        duration: RD(t), Eq 3.20.
    """

    returned: list[int]
    duration: float


def online_stations(online: NDArray[np.bool_]) -> list[int]:
    """List the stations that checked in, V(t).

    Args:
        online: one True or False per station for this round.

    Returns:
        Their positions, ascending.
    """
    return [int(station) for station in np.flatnonzero(online)]


def candidate_stations(
    sees_availability: bool, checked_in: Sequence[int], n_stations: int
) -> list[int]:
    """List the stations a mechanism may select from.

    Args:
        sees_availability: the mechanism's own property. F3AST and RBCS-F choose among the stations
            that checked in; the baseline and E3CS choose among all of them.
        checked_in: V(t).
        n_stations: how many stations the study has.

    Returns:
        Positions, ascending.
    """
    return list(checked_in) if sees_availability else list(range(n_stations))


def check_selection(
    selected: Sequence[int], candidates: Sequence[int], k: int, round_number: int
) -> None:
    """Stop when a selection would make the comparison unfair or meaningless.

    Every approach selects exactly K stations, or all candidates when there are fewer than K (Ch3
    3.4.2). A mechanism with a mistake would otherwise run to the end and give plausible numbers.

    Args:
        selected: S(t).
        candidates: the stations the mechanism could choose from.
        k: K.
        round_number: t, for the message.

    Raises:
        SelectionError: when a station is selected twice, is not a candidate, or the count is wrong.
    """
    outside = sorted(set(selected) - set(candidates))
    if outside:
        raise SelectionError(f"round {round_number}: selected {outside}, not among the candidates")
    if len(set(selected)) != len(selected):
        raise SelectionError(f"round {round_number}: a station is selected twice: {list(selected)}")
    wanted = min(k, len(candidates))
    if len(selected) != wanted:
        raise SelectionError(
            f"round {round_number}: {len(selected)} stations selected instead of {wanted} "
            f"(K = {k}, {len(candidates)} candidates)"
        )


def check_weights(weights: Mapping[int, float], left_out: Sequence[int], round_number: int) -> None:
    """Stop when a mechanism gave a station without a usable update a share of the average.

    The mechanism is never handed a model from such a station, so a weight for one is a mistake in
    the mechanism. The run records would accept it and show an average that never happened.

    Args:
        weights: the aggregation weight per station that the mechanism reports.
        left_out: stations whose update was rejected and stations that failed.
        round_number: t, for the message.

    Raises:
        SelectionError: naming the stations.
    """
    wrong = sorted(set(weights) & set(left_out))
    if wrong:
        raise SelectionError(
            f"round {round_number}: stations {wrong} have an averaging weight, but they failed or "
            "their updates were rejected"
        )


def settle_round(
    selected: Sequence[int],
    online: NDArray[np.bool_],
    round_times: NDArray[np.float64],
    deadline: float,
    config: TimingConfig,
) -> RoundOutcome:
    """Work out who answered and how long the round lasted.

    Take D = 12 and three selected stations: one online taking 4, one online taking 20 and one
    offline. The round lasts min(12, 20 or 12) = 12. The first two return by default. With
    ``timing.timeout_reachable`` on, the second one is late and only the first returns.

    Args:
        selected: S(t).
        online: one True or False per station for this round.
        round_times: d(s, t) per station.
        deadline: D.
        config: the ``timing`` section.

    Returns:
        The outcome of the round.
    """
    return RoundOutcome(
        returned=returning_stations(
            selected, online, round_times, deadline, config.timeout_reachable
        ),
        duration=round_duration(
            selected, online, round_times, deadline, config.empty_round_duration
        ),
    )
