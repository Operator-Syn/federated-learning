"""A stand-in for Flower's simulation without worker processes, for fast tests of the Flower engine.

It runs the real client app in this process, one message after another, and gives the replies back
in a shuffled order, as worker processes would. An error in a client becomes a reply with a reason,
the same way Flower does it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from threading import Event
from uuid import uuid4

import numpy as np
from flwr.app import Context, Error, Message, RecordDict
from flwr.clientapp import ClientApp
from flwr.common.constant import ErrorCode
from flwr.serverapp import Grid
from flwr.supercore.run import Run
from flwr.supercore.task_identity import TaskIdentity

from ambagai.config.schema import ResolvedConfig
from ambagai.engine.flower.grid import WaitingGrid


class InProcessGrid(Grid):
    """Flower's link to the clients, answered on the spot."""

    def __init__(self, client_app: ClientApp, n_stations: int, order_seed: int = 0) -> None:
        """Connect the clients under made-up numbers that say nothing about their station.

        Args:
            client_app: the program of every client.
            n_stations: how many there are.
            order_seed: decides the clients' numbers and the order of the replies.
        """
        # Flower sets these at the start of a simulation; every message is stamped with them.
        TaskIdentity.task_id, TaskIdentity.run_id, TaskIdentity.node_id = 1, 1, 1
        self._app = client_app
        self._rng = np.random.default_rng(order_seed)
        nodes = 1000 + self._rng.permutation(n_stations)
        self._station_of = {int(node): station for station, node in enumerate(nodes)}
        self._replies: dict[str, Message] = {}
        # Every order to train that went out, as (round, station).
        self.trained: list[tuple[int, int]] = []

    def _answer(self, message: Message) -> Message:
        """Run the client app on one message, turning an error into a reply."""
        node = message.metadata.dst_node_id
        context = Context(1, node, {"partition-id": self._station_of[node]}, RecordDict(), {})
        try:
            return self._app(message, context)
        except Exception as error:  # noqa: BLE001
            code = ErrorCode.CLIENT_APP_RAISED_EXCEPTION
            return Message(Error(code=code, reason=repr(error)), reply_to=message)

    def push_messages(self, messages: Iterable[Message]) -> Iterable[str]:
        """Answer every message at once and keep the replies until they are asked for."""
        ids = []
        for message in messages:
            message.metadata.__dict__["_message_id"] = str(uuid4())
            ids.append(message.metadata.message_id)
            if message.metadata.group_id:
                station = self._station_of[message.metadata.dst_node_id]
                self.trained.append((int(message.metadata.group_id), station))
            self._replies[ids[-1]] = self._answer(message)
        return ids

    def pull_messages(
        self,
        reply_to_message_ids: Iterable[str] | None = None,
        *,
        message_ids: Iterable[str] | None = None,
    ) -> Iterable[Message]:
        """Give about half of the replies, in a random order, so that several looks are needed."""
        ids = [i for i in reply_to_message_ids or () if i in self._replies]
        shuffled = [ids[i] for i in self._rng.permutation(len(ids))]
        return [self._replies.pop(i) for i in shuffled[: (len(ids) + 1) // 2]]

    def get_node_ids(self) -> Iterable[int]:
        """List the clients' numbers."""
        return set(self._station_of)

    def set_run(self, run: Run) -> None:
        """Not needed here."""

    @property
    def run(self) -> Run:
        """Not needed here."""
        raise NotImplementedError

    def create_message(self, *args: object, **kwargs: object) -> Message:
        """Not needed here."""
        raise NotImplementedError

    def send_and_receive(
        self, messages: Iterable[Message], *, timeout: float | None = None
    ) -> Iterable[Message]:
        """Not needed here: the waiting grid does this itself."""
        raise NotImplementedError


class InProcessSimulation:
    """Takes the place of ``runtime.simulate`` and remembers the grid of the last run."""

    def __init__(self, order_seed: int = 0) -> None:
        """Choose the order of the replies."""
        self.order_seed = order_seed
        self.grid: InProcessGrid | None = None

    def __call__[Result](
        self,
        config: ResolvedConfig,
        client_app: ClientApp,
        n_stations: int,
        serve: Callable[[Grid], Result],
        attempts: Path,
    ) -> Result:
        """Run the server function against the clients in this process."""
        self.grid = InProcessGrid(client_app, n_stations, self.order_seed)
        result = serve(WaitingGrid(self.grid, Event(), 5, replace_workers=lambda: None))
        assert not list(attempts.iterdir()), "a station left notes behind"
        return result
