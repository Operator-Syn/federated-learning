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

import math
from collections.abc import Iterable, Sequence

from flwr.app import ArrayRecord, ConfigRecord, Message, MessageType, MetricRecord, RecordDict
from flwr.serverapp import Grid
from flwr.serverapp.strategy import Strategy

from ambagai.engine.attempts import StationTraining
from ambagai.engine.flower.messages import (
    StationFailedError,
    open_reply,
    pack_task,
    unpack_identity,
    unpack_training,
)
from ambagai.engine.round_steps import OpenRound, RoundBook, close_round, open_round
from ambagai.engine.simulation import Simulation
from ambagai.logging.runlog import RunLog
from ambagai.models.params import Params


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

    def __init__(self, simulation: Simulation, nodes: Sequence[int], book: RoundBook) -> None:
        """Get ready for the first round to play.

        Flower always counts from 1. In a run that goes on after round 80, its round 1 is round 81
        here, so the rounds that are finished are added to every number it gives.

        Args:
            simulation: the prepared run.
            nodes: Flower's number of every station, in position order.
            book: the rounds that are finished.
        """
        self.book = book
        self._finished_before = book.rounds.n_rounds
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
            server_round: Flower's number of the round, from 1.
            arrays: w(t).
            config: Flower's own settings for the clients; not used.
            grid: Flower's link to the clients; not used, the messages go out after this returns.

        Returns:
            One message per returning station, none in a round without any.
        """
        params = arrays.to_numpy_ndarrays()
        round_number = self._finished_before + server_round
        opened = open_round(self._simulation, round_number, self.book.counts)
        self._open = opened, params
        stations = self._simulation.data.train
        return [
            Message(
                pack_task(params, round_number, stations[station].n_rows),
                dst_node_id=self._nodes[station],
                message_type=MessageType.TRAIN,
                group_id=str(round_number),
            )
            for station in opened.returned
        ]

    def _read_trainings(
        self, round_number: int, replies: Iterable[Message]
    ) -> dict[int, StationTraining]:
        """Read the replies of a round.

        Args:
            round_number: t.
            replies: the replies, in the order they came in.

        Returns:
            What became of each station's training, by position.

        Raises:
            StationFailedError: when the program around a station's training is broken.
        """
        trainings: dict[int, StationTraining] = {}
        for reply in replies:
            station = self._station_of[reply.metadata.src_node_id]
            sender = f"round {round_number}: station {station}"
            trainings[station] = unpack_training(open_reply(reply, sender))
        return trainings

    def aggregate_train(
        self, server_round: int, replies: Iterable[Message]
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        """Average the updates, score the new model and keep the record of the round.

        Args:
            server_round: Flower's number of the round; not used, the open round knows its own.
            replies: the stations' replies, in any order.

        Returns:
            w(t + 1), and no metrics, because the run's own log has them.
        """
        assert self._open is not None, "Flower asks for the average only after the selection"
        opened, params = self._open
        trainings = self._read_trainings(opened.number, replies)
        new_params, record = close_round(self._simulation, opened, params, trainings)
        self.book.add(record, new_params)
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


def play_rounds(
    grid: Grid, simulation: Simulation, book: RoundBook | None = None
) -> tuple[Params, RunLog]:
    """Play the rounds that are left with the stations behind a grid.

    Args:
        grid: Flower's link to the clients, all of them connected.
        simulation: the prepared run, at the start of the first round to play.
        book: the rounds that are finished; none by default.

    Returns:
        The final global model w(T + 1) and the record of every round.

    Raises:
        StationFailedError: when a station that should answer does not.
    """
    book = book or RoundBook(simulation)
    strategy = SharedStepsStrategy(simulation, call_the_roll(grid, simulation.n_stations), book)
    strategy.start(
        grid,
        ArrayRecord(book.params),
        num_rounds=len(book.rounds_left),
        # The grid itself stops waiting for a silent station (runtime.WaitingGrid).
        timeout=math.inf,
    )
    return book.params, book.rounds
