"""Play the selections of a run without training anything, for tests of a mechanism or a floor.

The model is one number and every update is the station's position, so 150 rounds take milliseconds.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ambagai.engine.rounds import candidate_stations, check_selection
from ambagai.engine.seeds import SeedStreams, derive_streams
from ambagai.selection.base import RunContext, Selector, SelectorState


@dataclass
class Played:
    """What the rounds left behind.

    Attributes:
        selected: S(t) per round, in the order the mechanism gave it.
        states: what the mechanism reported per round.
        counts: selections per station after the last round.
        streams: the run's streams, where the last round left them.
    """

    selected: list[list[int]] = field(default_factory=list)
    states: list[SelectorState] = field(default_factory=list)
    counts: NDArray[np.int64] = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    streams: SeedStreams = field(default_factory=lambda: derive_streams(0))

    @property
    def picks(self) -> list[Sequence[int]]:
        """The floor picks per round; empty lists without a floor."""
        return [state.get("floor_picks", []) for state in self.states]


def play_selections(
    selector: Selector, online: NDArray[np.bool_], n_train: NDArray[np.int64], k: int, seed: int = 0
) -> Played:
    """Play every round of an availability matrix.

    Args:
        selector: the mechanism.
        online: one row per round and one column per station.
        n_train: training rows per station.
        k: K.
        seed: the seed of the streams.

    Returns:
        What happened. A selection that breaks a rule of the round loop raises as it does in a run.
    """
    rounds, stations = online.shape
    streams = derive_streams(seed)
    selector.reset(RunContext(n_train, k, rounds, streams, median_time=12.0))
    played = Played(counts=np.zeros(stations, dtype=np.int64), streams=streams)
    model = [np.zeros(1)]
    for t in range(1, rounds + 1):
        checked_in = np.flatnonzero(online[t - 1]).tolist()
        candidates = candidate_stations(selector.sees_availability, checked_in, stations)
        selected = selector.select(
            t, candidates, checked_in, k, played.counts.copy(), streams.mechanism_select
        )
        check_selection(selected, candidates, k, t)
        returned = [station for station in selected if station in checked_in]
        updates = {station: [np.full(1, float(station))] for station in returned}
        model = selector.aggregate(model, updates, selected, returned)
        selector.observe(t, selected, returned, dict.fromkeys(returned, 4.0))
        played.counts[selected] += 1
        played.selected.append(selected)
        played.states.append(selector.state_for_log())
    return played
