"""Play a mechanism on made-up stations and keep what it did in every round.

There is no training here. A mechanism only decides who takes part and how the models are weighed,
so made-up models are enough. The model has one number per station and one more at the end. The
global model is 0 for every station and 1 at the end, and station s returns 1 at its own place and 0
elsewhere. The averaged model then shows the weight of every station, and at the end the weight
that stayed on the global model::

    0.3 x [1, 0, 0 | 0] + 0.5 x [0, 0, 1 | 0] + 0.2 x [0, 0, 0 | 1] = [0.3, 0, 0.5 | 0.2]

So the weights come from the result itself and not from what the mechanism says about them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ambagai.engine.seeds import derive_streams
from ambagai.experiments.check4.stages import Stage
from ambagai.selection.base import RunContext, Selector

# What a mechanism may report per station and round (``SelectorState``).
STATES = ("rate", "queue", "probability")


@dataclass(frozen=True)
class Played:
    """What a mechanism did, one row per round and one column per station.

    Attributes:
        stage: what it was played on.
        selected: True where a station was selected.
        weights: how much of a station's model went into the next global model.
        kept: per round, how much of the old global model stayed in it.
        states: what the mechanism reported, by the names in ``STATES``, as used in that round.
    """

    stage: Stage
    selected: NDArray[np.bool_]
    weights: NDArray[np.float64]
    kept: NDArray[np.float64]
    states: dict[str, NDArray[np.float64]]

    @property
    def returned(self) -> NDArray[np.bool_]:
        """True where a selected station was online, so its model arrived."""
        return self.selected & self.stage.online

    @property
    def frequency(self) -> NDArray[np.float64]:
        """The share of all rounds in which each station was selected."""
        return self.selected.mean(axis=0)


def _average_made_up_models(
    selector: Selector, selected: Sequence[int], returned: Sequence[int], n_stations: int
) -> NDArray[np.float64]:
    """Let the mechanism average the made-up models of a round.

    Args:
        selector: the mechanism, after ``select``.
        selected: S(t).
        returned: the selected stations that are online.
        n_stations: how many stations there are.

    Returns:
        One weight per station, and the weight of the old global model at the end.
    """
    models = np.eye(n_stations + 1)
    updates = {station: [models[station]] for station in returned}
    (averaged,) = selector.aggregate([models[-1]], updates, selected, returned)
    return averaged


class _Notebook:
    """Collects the rounds of one play."""

    def __init__(self, stage: Stage) -> None:
        """Make empty tables for every round of the stage."""
        shape = (stage.rounds, stage.stations)
        self.stage = stage
        self.selected = np.zeros(shape, dtype=np.bool_)
        self.averaged = np.zeros((stage.rounds, stage.stations + 1))
        self.states: dict[str, NDArray[np.float64]] = {}

    def keep_states(self, index: int, selector: Selector) -> None:
        """Copy what the mechanism reports about a round, if it has it.

        Args:
            index: the round, from 0.
            selector: the mechanism, after ``observe``.
        """
        reported = selector.state_for_log()
        for name in STATES:
            values = reported.get(name)
            if values is None:
                continue
            if name not in self.states:
                self.states[name] = np.full(self.selected.shape, np.nan)
            self.states[name][index] = values

    def close(self) -> Played:
        """Return the finished tables."""
        stations, kept = self.averaged[:, :-1], self.averaged[:, -1]
        return Played(self.stage, self.selected, stations, kept, self.states)


def play(selector: Selector, stage: Stage) -> Played:
    """Play all rounds of a stage, with the calls in the order of the round loop.

    Args:
        selector: the mechanism, without a participation floor.
        stage: the stations and rounds.

    Returns:
        What happened.
    """
    streams = derive_streams(stage.seed)
    selector.reset(RunContext(stage.rows, stage.k, stage.rounds, streams, stage.median_time))
    notes = _Notebook(stage)
    counts = np.zeros(stage.stations, dtype=np.int64)
    everyone = list(range(stage.stations))
    for index, online in enumerate(stage.online):
        checked_in = np.flatnonzero(online).tolist()
        candidates = checked_in if selector.sees_availability else everyone
        picked = selector.select(
            index + 1, candidates, checked_in, stage.k, counts.copy(), streams.mechanism_select
        )
        notes.selected[index, picked] = True
        returned = [station for station in picked if online[station]]
        notes.averaged[index] = _average_made_up_models(selector, picked, returned, stage.stations)
        seconds = {station: float(stage.times[index, station]) for station in returned}
        selector.observe(index + 1, picked, returned, seconds)
        notes.keep_states(index, selector)
        counts += notes.selected[index]
    return notes.close()
