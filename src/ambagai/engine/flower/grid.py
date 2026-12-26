"""Flower's link between the server and its clients, with waiting that suits a simulation.

Flower's own round loop looks for replies once a second, which fits stations on a network. Here a
station answers within milliseconds and a run has 150 rounds, so :class:`WaitingGrid` looks every
hundredth of a second and hands the replies over all at once. When no reply comes for a long time it
has the busy workers replaced, which gives their stations another try, and it stops waiting when the
simulation has ended, so a run never hangs.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from threading import Event

from flwr.app import Message, RecordDict
from flwr.serverapp import Grid
from flwr.supercore.run import Run

from ambagai.engine.attempts import MAX_ATTEMPTS
from ambagai.engine.flower.messages import StationFailedError

_LOOK_EVERY_S = 0.01


class SimulationStoppedError(RuntimeError):
    """The simulation ended while the server was still waiting for a station."""


class WaitingGrid(Grid):
    """A grid that returns only when every expected reply is there."""

    def __init__(
        self,
        grid: Grid,
        stopped: Event,
        patience_s: float,
        replace_workers: Callable[[], None],
    ) -> None:
        """Wrap Flower's grid.

        Args:
            grid: the grid Flower made for this run.
            stopped: set when the simulation has ended for any reason.
            patience_s: seconds without any new reply after which a try to train counts as failed.
                It covers the start of the worker processes too.
            replace_workers: ends the tries that are going on, so that they start again or are
                reported as failed.
        """
        self._grid = grid
        self._stopped = stopped
        self._patience_s = patience_s
        self._replace_workers = replace_workers

    # ------------------------------------------------------------------------------- waiting
    def _keep_looking(
        self, look: Callable[[], bool], waiting_for: Callable[[], str], replacements: int
    ) -> None:
        """Call ``look`` until it finds nothing more to wait for.

        Args:
            look: looks once; returns True when something new was found.
            waiting_for: describes what is still missing, or returns an empty text when done.
            replacements: how often in a row the workers are replaced before giving up.

        Raises:
            SimulationStoppedError: when the simulation ended first.
            StationFailedError: when nothing new was found for ``patience_s`` seconds, also after
                the last replacement.
        """
        last_news, replaced = time.monotonic(), 0
        while missing := waiting_for():
            if look():
                last_news, replaced = time.monotonic(), 0
                continue
            if self._stopped.is_set():
                raise SimulationStoppedError(f"the simulation ended while waiting for {missing}")
            if time.monotonic() - last_news > self._patience_s:
                if replaced == replacements:
                    waited = self._patience_s * (1 + replacements)
                    raise StationFailedError(f"gave up after {waited:g} s without {missing}")
                self._replace_workers()
                last_news, replaced = time.monotonic(), replaced + 1
            self._stopped.wait(_LOOK_EVERY_S)

    def wait_until_connected(self, n_stations: int) -> None:
        """Wait until Flower has connected every client.

        Args:
            n_stations: how many there have to be.

        Raises:
            SimulationStoppedError: when the simulation ended first.
            StationFailedError: when they do not connect in time.
        """

        def missing() -> str:
            """Say how many clients are not connected yet."""
            count = n_stations - len(set(self._grid.get_node_ids()))
            return f"{count} stations to connect" if count > 0 else ""

        self._keep_looking(lambda: False, missing, replacements=0)

    def pull_messages(
        self,
        reply_to_message_ids: Iterable[str] | None = None,
        *,
        message_ids: Iterable[str] | None = None,
    ) -> Iterable[Message]:
        """Wait for the reply to every given message.

        Args:
            reply_to_message_ids: the messages that were sent.
            message_ids: Flower's old name for the same argument.

        Returns:
            One reply per message, in the order they came in.

        Raises:
            SimulationStoppedError: when the simulation ended first.
            StationFailedError: when no reply comes, however often the workers are replaced.
        """
        unanswered = set(reply_to_message_ids or message_ids or ())
        replies: list[Message] = []

        def look() -> bool:
            """Take the replies that are there."""
            new = list(self._grid.pull_messages(unanswered))
            replies.extend(new)
            unanswered.difference_update(reply.metadata.reply_to_message_id for reply in new)
            return bool(new)

        self._keep_looking(
            look,
            lambda: f"the replies of {len(unanswered)} stations" if unanswered else "",
            # After its last try a station answers that it failed. If even that does not come, the
            # worker processes do not work at all.
            replacements=MAX_ATTEMPTS,
        )
        return replies

    def send_and_receive(
        self, messages: Iterable[Message], *, timeout: float | None = None
    ) -> Iterable[Message]:
        """Send messages and wait for the reply to each.

        Args:
            messages: the messages.
            timeout: not used; ``patience_s`` decides.

        Returns:
            One reply per message, in the order they came in.

        Raises:
            SimulationStoppedError: when the simulation ended first.
            StationFailedError: when no reply comes, however often the workers are replaced.
        """
        return self.pull_messages(self.push_messages(messages))

    # -------------------------------------------------------------------- passed on unchanged
    def set_run(self, run: Run) -> None:
        """Set Flower's record of the run."""
        self._grid.set_run(run)

    @property
    def run(self) -> Run:
        """Flower's record of the run."""
        return self._grid.run

    def create_message(
        self,
        content: RecordDict,
        message_type: str,
        dst_node_id: int,
        group_id: str,
        ttl: float | None = None,
    ) -> Message:
        """Write a message the way older Flower code does."""
        return self._grid.create_message(content, message_type, dst_node_id, group_id, ttl)

    def get_node_ids(self) -> Iterable[int]:
        """List Flower's numbers of the connected clients."""
        return self._grid.get_node_ids()

    def push_messages(self, messages: Iterable[Message]) -> Iterable[str]:
        """Send messages without waiting; returns their ids."""
        return self._grid.push_messages(messages)
