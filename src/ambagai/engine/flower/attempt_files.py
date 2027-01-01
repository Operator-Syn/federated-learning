"""Keep note of a station's tries in files, so that they survive the worker process.

A worker process can die in the middle of a training: the system runs out of memory, or the engine
kills it because it never finishes. Ray then starts the process again and repeats the order to
train, without telling anyone. A small file per try shows the new process what came before:

* an empty file is a try that began and never ended, so the process died during it;
* a file with content is a try that ended with the failure written in it.

The last saved point of the training is a file beside them, so the new process goes on after the
last epoch that the dead one finished. The files of a station are deleted before its answer goes
out.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from ambagai.engine.attempts import AttemptLog
from ambagai.engine.training_points import FilePoint
from ambagai.logging.training_failures import FailedAttempt
from ambagai.logging.whole_files import write_whole

# The same words every time, so that the records of two runs can be compared.
_WORKER_DIED = "the worker process ended during the training"
_NO_ANSWER = "the training did not finish within the time limit and was stopped"


def _write(path: Path, failure: FailedAttempt) -> None:
    """Write a failed try into its file."""
    write_whole(path, json.dumps(asdict(failure)).encode("utf-8"))


def _attempt_of(path: Path) -> int:
    """Return which try a file belongs to."""
    return int(path.stem.rpartition("-")[2])


def _read(path: Path) -> FailedAttempt:
    """Read a try that is over.

    Args:
        path: its file.

    Returns:
        The failure written in it, or the death of the process when nothing is.
    """
    text = path.read_text(encoding="utf-8")
    if text:
        return FailedAttempt(**json.loads(text))
    return FailedAttempt(_attempt_of(path), "worker_died", _WORKER_DIED)


class AttemptFiles(AttemptLog):
    """The tries of one station in one round, one file each, and a file for its saved point."""

    def __init__(self, folder: Path, round_number: int, station: int) -> None:
        """Find the tries of earlier worker processes.

        Args:
            folder: where the files of the run are.
            round_number: t.
            station: the station's position.
        """
        self._stem = f"{round_number}-{station}"
        self._folder = folder
        point = FilePoint(folder / f"{self._stem}.point")
        super().__init__((_read(path) for path in self._files()), point)

    def _files(self) -> list[Path]:
        """List the files of this station and round, first try first."""
        return sorted(self._folder.glob(f"{self._stem}-*.json"), key=_attempt_of)

    def _path(self, attempt: int) -> Path:
        """Name the file of a try."""
        return self._folder / f"{self._stem}-{attempt}.json"

    def begin(self) -> None:
        """Leave an empty file for as long as the try lasts."""
        self._path(len(self.failures) + 1).touch()

    def fail(self, failure: FailedAttempt) -> None:
        """Write the failure into the try's file."""
        _write(self._path(failure.attempt), failure)
        super().fail(failure)

    def correct_last(self, failure: FailedAttempt) -> None:
        """Write the try's file again, in case the next try kills the process."""
        _write(self._path(failure.attempt), failure)
        super().correct_last(failure)

    def close(self) -> None:
        """Delete the files: from here on the answer carries what is in them."""
        super().close()
        for path in self._files():
            path.unlink()


def give_up_on_open_attempts(folder: Path) -> None:
    """Note for the tries that are still going on that they took too long.

    Call it just before their worker processes are killed, which would look like a crash otherwise.

    Args:
        folder: where the files of the run are.
    """
    for path in folder.glob("*.json"):
        if path.stat().st_size == 0:
            _write(path, FailedAttempt(_attempt_of(path), "no_answer", _NO_ANSWER))
