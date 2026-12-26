"""The server's side of a Flower round: a Flower ``Strategy`` around the shared round steps.

Flower asks a strategy for two things per round, and each maps to one shared step:

* ``configure_train``: :func:`~ambagai.engine.round_steps.open_round` selects, and only the stations
  that will answer get a message. Offline and late stations are dropped here, before any training.
* ``aggregate_train``: :func:`~ambagai.engine.round_steps.close_round` averages, scores and logs.

Flower's ready-made strategies sample clients by themselves, wait for a minimum number of them and
score the first model as a round 0. None of that happens here, because this strategy decides every
message itself and asks for no evaluation at the stations.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Sequence

from flwr.app import ArrayRecord, ConfigRecord, Message, MessageType, MetricRecord, RecordDict
from flwr.serverapp import Grid
from flwr.serverapp.strategy import Strategy

from ambagai.engine.flower.messages import (
    StationFailedError,
    open_reply,
    pack_task,
    unpack_identity,
    unpack_update,
)
from ambagai.engine.round_steps import OpenRound, RoundBook, close_round, open_round
from ambagai.engine.simulation import Simulation
from ambagai.logging.runlog import RunLog
from ambagai.models.params import Params
from ambagai.training.local import LocalUpdate


def call_the_roll(grid: Grid, n_stations: int) -> list[int]:
    """Ask every client which station it is.

    Flower gives its clients random numbers and lists them in no fixed order. The simulation needs
    to know which number is which station, so it asks once, before round 1.

    Args:
        grid: Flower's link to the clients.
        n_stations: how many stations the run has.

    Returns:
        Flower's number of every station, in position order.

    Raises:
        StationFailedError: when the answers are not one per station.
    """
    questions = [
        Message(RecordDict(), dst_node_id=node, message_type=MessageType.QUERY)
        for node in grid.get_node_ids()
    ]
    replies = grid.send_and_receive(questions)
    node_of = {
        unpack_identity(open_reply(reply, "a station in the roll call")): reply.metadata.src_node_id
        for reply in replies
    }
    if sorted(node_of) != list(range(n_stations)):
        raise StationFailedError(
            f"the roll call needs stations 0 to {n_stations - 1}, but {sorted(node_of)} answered"
        )
    return [node_of[station] for station in range(n_stations)]


class SharedStepsStrategy(Strategy):
    """Plays the rounds of one simulation through Flower.

    Attributes:
        book: the records of the finished rounds.
    """

    def __init__(self, simulation: Simulation, nodes: Sequence[int], log: logging.Logger) -> None:
        """Get ready for round 1.

        Args:
            simulation: the prepared run, not used before.
            nodes: Flower's number of every station, in position order.
            log: the run's own log, for warnings.
        """
        self.book = RoundBook(simulation, log)
        self._simulation = simulation
        self._nodes = list(nodes)
        self._station_of = {node: station for station, node in enumerate(nodes)}
        # The round between configure_train and aggregate_train, with the model it started from.
        self._open: tuple[OpenRound, Params] | None = None

    def configure_train(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> Iterable[Message]:
        """Select the stations and write a message to each one that will answer.

        Args:
            server_round: t, from 1.
            arrays: w(t).
            config: Flower's own settings for the clients; not used.
            grid: Flower's link to the clients; not used, the messages go out after this returns.

        Returns:
            One message per returning station, none in a round without any.
        """
        params = arrays.to_numpy_ndarrays()
        opened = open_round(self._simulation, server_round, self.book.counts)
        self._open = opened, params
        task = pack_task(params, server_round)
        return [
            Message(
                task,
                dst_node_id=self._nodes[station],
                message_type=MessageType.TRAIN,
                group_id=str(server_round),
            )
            for station in opened.returned
        ]

    def _read_updates(
        self, server_round: int, replies: Iterable[Message]
    ) -> dict[int, LocalUpdate]:
        """Read the replies of a round.

        Args:
            server_round: t.
            replies: the replies, in the order they came in.

        Returns:
            Each station's update by position.

        Raises:
            StationFailedError: when a station failed or trained on another number of rows than the
                server counted, which means that the prepared data changed during the run.
        """
        updates: dict[int, LocalUpdate] = {}
        for reply in replies:
            station = self._station_of[reply.metadata.src_node_id]
            sender = f"round {server_round}: station {station}"
            updates[station] = unpack_update(open_reply(reply, sender))
            expected = self._simulation.data.train[station].n_rows
            if updates[station].n_rows != expected:
                raise StationFailedError(
                    f"{sender} trained on {updates[station].n_rows} rows instead of {expected}; "
                    "the prepared data changed during the run"
                )
        return updates

    def aggregate_train(
        self, server_round: int, replies: Iterable[Message]
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        """Average the updates, score the new model and keep the record of the round.

        Args:
            server_round: t.
            replies: the stations' replies, in any order.

        Returns:
            w(t + 1), and no metrics, because the run's own log has them.
        """
        assert self._open is not None, "Flower asks for the average only after the selection"
        opened, params = self._open
        updates = self._read_updates(server_round, replies)
        new_params, record = close_round(self._simulation, opened, params, updates)
        self.book.add(record)
        return ArrayRecord(new_params), None

    def configure_evaluate(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> Iterable[Message]:
        """Ask no station to score the model; the round itself does that (Ch3 3.5.2)."""
        return []

    def aggregate_evaluate(
        self, server_round: int, replies: Iterable[Message]
    ) -> MetricRecord | None:
        """Return nothing, because no station scored the model."""
        return None

    def summary(self) -> None:
        """Print nothing: the run folder holds the whole config."""


def play_rounds(grid: Grid, simulation: Simulation, log: logging.Logger) -> tuple[Params, RunLog]:
    """Play rounds 1 to T with the stations behind a grid.

    Args:
        grid: Flower's link to the clients, all of them connected.
        simulation: the prepared run, not used before.
        log: the run's own log, for warnings.

    Returns:
        The final global model w(T + 1) and the record of every round.

    Raises:
        StationFailedError: when a station that should answer does not.
    """
    strategy = SharedStepsStrategy(simulation, call_the_roll(grid, simulation.n_stations), log)
    result = strategy.start(
        grid,
        ArrayRecord(simulation.first_params),
        num_rounds=simulation.config.fl.T,
        # The grid itself stops waiting for a silent station (runtime.WaitingGrid).
        timeout=math.inf,
    )
    return result.arrays.to_numpy_ndarrays(), strategy.book.rounds
