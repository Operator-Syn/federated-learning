"""Saved points of a whole run: a run that was stopped goes on after its last saved round.

A point is written every ``log.save_every`` rounds, after the last round, and when the run is
stopped in good order (Ctrl+C, the system's stop signal, a closed terminal, an error). After a
power cut or a kill the run goes on from the last one that was written. The two newest files are
kept, so a damaged one costs no more than the rounds since the one before it.

What a point holds is in :mod:`ambagai.engine.saved_run`, and what it belongs to in
:mod:`ambagai.engine.run_identity`. Saved points only save time: a disk that takes none never stops
a run.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

from ambagai.checkpoints.point_file import PointContent, PointError, read_point, write_point
from ambagai.engine.point_events import (
    log_continued,
    log_saved,
    warn_not_saved,
    warn_refused,
)
from ambagai.engine.round_steps import RoundBook
from ambagai.engine.run_identity import check_identity
from ambagai.engine.saved_run import RunState, capture_run, go_to, to_point
from ambagai.engine.simulation import Simulation
from ambagai.logging.provenance import utc_now
from ambagai.logging.stopwatch import Stopwatch

_SUFFIX = ".point"
# How many files are kept: the newest, and the one before it in case the newest is damaged.
_KEPT = 2


def _point_files(folder: Path) -> list[Path]:
    """List the saved points of a run, the newest first."""
    # The round has leading zeros in the name, so the names sort like the rounds.
    return sorted(folder.glob(f"round_*{_SUFFIX}"), reverse=True)


def _delete(path: Path) -> None:
    """Delete a point that is no longer needed, when the system lets it go.

    Windows keeps a file that another program is reading, such as a virus scanner. It is then left
    there: it goes with the folder of the points when the run is finished.
    """
    with suppress(OSError):
        path.unlink()


class RunPoints:
    """Saves the points of one run and finds the one to go on from.

    Attributes:
        continued: every time the run went on from a point, the first one first.
    """

    def __init__(
        self,
        folder: Path,
        simulation: Simulation,
        identity: Mapping[str, Any],
        try_number: int,
    ) -> None:
        """Touch nothing yet.

        Args:
            folder: where the files are, inside the run's own working folder, which only one process
                can use at a time.
            simulation: the run, before round 1.
            identity: what a point has to belong to.
            try_number: which try of the run this is.
        """
        self.continued: list[dict[str, Any]] = []
        self._folder, self._simulation = folder, simulation
        self._identity, self._try = identity, try_number
        self._every = simulation.config.log.save_every
        self._last: RunState | None = None
        self._saved_round = 0

    # ----------------------------------------------------------------------------------- going on
    def _usable(self) -> PointContent | None:
        """Return the newest point that is whole and belongs to this run.

        Every other one that is met on the way is deleted, after the log has said why.
        """
        for path in _point_files(self._folder):
            try:
                content = read_point(path)
                if content is not None:
                    check_identity(content.facts.get("identity", {}), self._identity)
                    return content
            except PointError as error:
                warn_refused(path.name, str(error))
                _delete(path)
        return None

    def open_book(self) -> RoundBook:
        """Start the run's book, with the rounds of an earlier try when it left a usable point.

        With ``log.save_every`` at 0 nothing is looked for.

        Returns:
            The book. The simulation stands at the start of ``book.rounds_left``.
        """
        book = RoundBook(self._simulation, self._after_round)
        content = self._usable() if self._every else None
        if content is not None:
            go_to(content, self._simulation, book)
            facts = content.facts
            this_time = {key: facts[key] for key in ("after_round", "saved_by_try", "saved_at")}
            self.continued = [*facts["continued"], this_time]
            self._saved_round = facts["after_round"]
            log_continued(this_time, book.rounds.facts.n_rounds)
        return book

    # ------------------------------------------------------------------------------------- saving
    def _write(self, state: RunState, book: RoundBook) -> int:
        """Write one point and delete the ones that are no longer needed.

        Args:
            state: the run between two rounds.
            book: its rounds.

        Returns:
            The size of the file in bytes.

        Raises:
            OSError: when the disk refuses.
        """
        origin = {"saved_by_try": self._try, "saved_at": utc_now(), "continued": self.continued}
        self._folder.mkdir(exist_ok=True)
        path = self._folder / f"round_{state.after_round:05d}{_SUFFIX}"
        write_point(path, to_point(state, book, self._identity, origin), durable=True)
        for old in _point_files(self._folder)[_KEPT:]:
            _delete(old)
        return path.stat().st_size

    def _save(self, state: RunState, book: RoundBook, reason: str) -> None:
        """Write a point and log it. A disk that refuses is a warning and not an error.

        Args:
            state: the run between two rounds.
            book: its rounds.
            reason: why now.
        """
        watch = Stopwatch()
        try:
            size = self._write(state, book)
        except OSError as error:
            warn_not_saved(state.after_round, error)
            return
        self._saved_round = state.after_round
        log_saved(state.after_round, reason, size, watch.seconds)

    def _is_due(self, after_round: int) -> bool:
        """Say whether a point is written after this round.

        After the last round one always is, because Flower still has to end and the model to be
        scored.
        """
        return after_round % self._every == 0 or after_round == self._simulation.config.fl.T

    def _after_round(self, book: RoundBook) -> None:
        """Take the run's state after a round, and write it when it is due."""
        if not self._every:
            return
        self._last = capture_run(self._simulation, book)
        if self._is_due(self._last.after_round):
            self._save(self._last, book, "every few rounds")

    @contextmanager
    def saved_when_stopped(self, book: RoundBook) -> Iterator[None]:
        """Save the last finished round when the block is left by a stop or an error.

        A round that was going on has moved the random streams already. The state from the end of
        the round before it is written, so that round is played again from its start.

        Args:
            book: the run's rounds.

        Raises:
            BaseException: whatever ended the block.
        """
        try:
            yield
        except BaseException:
            if self._last is not None and self._last.after_round > self._saved_round:
                self._save(self._last, book, "the run is being stopped")
            raise
