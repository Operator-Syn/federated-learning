"""The state of a run between two rounds, taken and put back.

It holds everything that rounds t + 1 to T depend on and that cannot be worked out again:

* the global model w(t + 1);
* where every running random stream is;
* what the mechanism learned (``Selector.state_to_save``);
* the rows of rounds 1 to t of all four tables. The selection counts follow from them.

Everything that is fixed before round 1 (data, availability, times, first model) is prepared again
from the same config and seed, exactly as in a new run.
"""

from __future__ import annotations

import json
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ambagai.checkpoints.point_file import PointContent
from ambagai.engine.round_steps import RoundBook
from ambagai.engine.simulation import Simulation
from ambagai.models.params import Params


@dataclass(frozen=True)
class RunState:
    """A run between two rounds. It is taken after every round and costs next to nothing.

    The rows of the rounds are not in it. The run log only ever adds rows, so those of the rounds up
    to this one can still be looked up when the state is written.

    Attributes:
        after_round: the last finished round.
        params: the global model after it.
        streams: where every running random stream is.
        mechanism: what the mechanism learned.
    """

    after_round: int
    params: Params
    streams: dict[str, Any]
    mechanism: dict[str, np.ndarray]


def capture_run(simulation: Simulation, book: RoundBook) -> RunState:
    """Take the state of a run between two rounds.

    Args:
        simulation: the run.
        book: its finished rounds.

    Returns:
        The state; the rounds that follow do not change it.
    """
    learned = simulation.selector.state_to_save()
    return RunState(
        after_round=book.rounds.n_rounds,
        params=book.params,
        streams=simulation.streams.states(),
        mechanism={name: np.array(values, copy=True) for name, values in learned.items()},
    )


def _pack_rows(book: RoundBook, state: RunState) -> np.ndarray:
    """Write the rows of the finished rounds as compressed JSON, which keeps every number exact."""
    text = json.dumps(book.rounds.rows_until(state.after_round))
    return np.frombuffer(zlib.compress(text.encode("utf-8"), level=1), dtype=np.uint8)


def to_point(
    state: RunState, book: RoundBook, identity: Mapping[str, Any], origin: Mapping[str, Any]
) -> PointContent:
    """Describe a run as the content of a file.

    Args:
        state: the run between two rounds.
        book: its rounds, at least up to that one.
        identity: what the point belongs to.
        origin: which try wrote it and when, and the times the run went on before.

    Returns:
        The content.
    """
    return PointContent(
        arrays={
            **{f"params_{number}": values for number, values in enumerate(state.params)},
            **{f"mechanism_{name}": values for name, values in state.mechanism.items()},
            "rows": _pack_rows(book, state),
        },
        facts={
            "after_round": state.after_round,
            "identity": identity,
            "streams": state.streams,
            **origin,
        },
    )


def go_to(content: PointContent, simulation: Simulation, book: RoundBook) -> None:
    """Put a prepared run into the state of a saved point.

    Args:
        content: the point.
        simulation: the run, before round 1; its streams and its mechanism move.
        book: an empty book of the run; it gets the finished rounds.
    """
    arrays = content.arrays
    learned = {
        name.removeprefix("mechanism_"): values
        for name, values in arrays.items()
        if name.startswith("mechanism_")
    }
    params = [arrays[f"params_{number}"] for number in range(len(simulation.first_params))]
    rows = json.loads(zlib.decompress(arrays["rows"].tobytes()))
    simulation.streams.go_to(content.facts["streams"])
    simulation.selector.restore(learned)
    book.restore(params, rows)
