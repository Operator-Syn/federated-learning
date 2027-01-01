"""Where the saved points of one station's training are kept between its two tries.

A training that raises an error leaves the process alive, so its point can stay in memory
(:class:`MemoryPoint`, the native engine). A worker process that dies takes its memory with it, so
the Flower engine keeps the point in a file (:class:`FilePoint`). A real station that loses power is
in the same position and can use the same file (M10, T-DEP-06).

Saved points only save time. A point that cannot be written or read is therefore never an error of
the station: the training goes on, a next try starts from the beginning, and the run's log says why.
"""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ambagai.checkpoints.point_file import PointError, read_point, write_point
from ambagai.training.saved_state import TrainingState, from_point, to_point


@dataclass(frozen=True)
class FoundPoint:
    """What was found where a point is kept.

    Attributes:
        state: the state to go on from, or None.
        problem: why there is none although there could be, in a few words; empty when nothing was
            saved yet or the state can be used.
    """

    state: TrainingState | None = None
    problem: str = ""


class PointStore(Protocol):
    """A place for the last point of one training."""

    def write(self, state: TrainingState) -> None:
        """Keep a state in place of the one before it. Never raises an error."""
        ...

    def read(self) -> FoundPoint:
        """Return what is there."""
        ...

    def clear(self) -> None:
        """Forget the point: no try follows."""
        ...


class MemoryPoint:
    """Keeps the point in this process."""

    def __init__(self) -> None:
        """Start without a point."""
        self._state: TrainingState | None = None

    def write(self, state: TrainingState) -> None:
        """Keep the state; it is a copy already."""
        self._state = state

    def read(self) -> FoundPoint:
        """Return the state, if there is one."""
        return FoundPoint(self._state)

    def clear(self) -> None:
        """Forget the state."""
        self._state = None


class FilePoint:
    """Keeps the point in a file, so that it outlives the process."""

    def __init__(self, path: Path) -> None:
        """Name the file without touching it.

        Args:
            path: the file; its folder must exist.
        """
        self._path = path
        self._write_problem = ""

    def write(self, state: TrainingState) -> None:
        """Write the state, and remember when the disk refuses.

        The point before it stays in that case. It is older but whole, so it can still be used.

        Args:
            state: the state.
        """
        try:
            write_point(self._path, to_point(state))
        except OSError as error:
            self._write_problem = f"it could not be written ({type(error).__name__})"

    def read(self) -> FoundPoint:
        """Read the state, and say why when it cannot be used."""
        try:
            content = read_point(self._path)
            if content is None:
                return FoundPoint(problem=self._write_problem)
            return FoundPoint(from_point(content))
        except PointError as error:
            return FoundPoint(problem=str(error))

    def clear(self) -> None:
        """Delete the file and what a write that was cut short left beside it.

        A file that the system does not let go stays. That is no error of the station: the key keeps
        it from being used again, and it goes with the folder when the run ends.
        """
        for path in self._path.parent.glob(self._path.name + "*"):
            with suppress(OSError):
                path.unlink()


def usable_point(store: PointStore, key: str) -> FoundPoint:
    """Return the saved point of a training, if it belongs to exactly this training.

    Args:
        store: where the point is.
        key: what the training starts with (:func:`ambagai.training.saved_state.training_key`).

    Returns:
        The point, or why it is not used.
    """
    found = store.read()
    if found.state is not None and found.state.key != key:
        return FoundPoint(problem="it belongs to another model, round, station, rows or settings")
    return found
