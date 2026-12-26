"""The two log files a command leaves beside its output: ``log.txt`` and ``events.jsonl``.

Use it around everything the command does::

    with LogFiles(folder, "INFO"):
        ...

Each line goes to the file at once, so a command that is stopped or killed leaves every line up to
that point. A log whose last event is neither the command's own end nor ``stopped`` belongs to a
process that was killed or a computer that went off.

One process writes one command's log at a time. Runs side by side are separate processes (M6).
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import TracebackType

from ambagai.logging.events import log_stop
from ambagai.logging.formats import JsonLineFormat, TextFormat
from ambagai.logging.outputs import attach, detach, is_shown_somewhere, show_on_screen

LOG_FILE = "log.txt"
EVENTS_FILE = "events.jsonl"

_LOG = logging.getLogger(__name__)


def _file_output(path: Path, level: str, form: logging.Formatter) -> logging.FileHandler:
    """Open one log file, adding to it when it exists.

    Args:
        path: the file; its folder must exist.
        level: the lowest level it keeps.
        form: how a line looks.

    Returns:
        The open output, not connected yet.
    """
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setLevel(level)
    handler.setFormatter(form)
    return handler


class LogFiles:
    """The open log files of one command.

    Attributes:
        folder: where they are.
        level: the lowest level they keep.
    """

    def __init__(self, folder: Path, level: str = "INFO") -> None:
        """Name the files without opening them.

        Args:
            folder: an existing folder, normally the one with the command's output.
            level: ``DEBUG``, ``INFO`` or ``WARNING`` (``log.level``).
        """
        self.folder = folder
        self.level = level
        self._outputs: list[logging.Handler] = []

    def open(self) -> None:
        """Start writing. A file that is there already is continued.

        Warnings also stay visible on the screen, unless something shows them there already.

        Raises:
            OSError: when a file cannot be opened; a command without a log must not start.
        """
        text = _file_output(self.folder / LOG_FILE, self.level, TextFormat())
        try:
            events = _file_output(self.folder / EVENTS_FILE, self.level, JsonLineFormat())
        except OSError:
            text.close()
            raise
        self._outputs = [text, events]
        for output in self._outputs:
            attach(output)
        if not is_shown_somewhere():
            self._outputs.append(show_on_screen())

    def close(self) -> None:
        """Stop writing and close the files. Safe to call twice."""
        for output in self._outputs:
            detach(output)
        self._outputs = []

    def __enter__(self) -> LogFiles:
        """Open the files.

        Returns:
            This object.
        """
        self.open()
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """Log what stopped the command, if anything did, and close the files.

        Args:
            kind: not used.
            error: the error, raised again afterwards, or None.
            trace: not used; the error holds it.
        """
        try:
            if error is not None:
                log_stop(_LOG, error)
        finally:
            self.close()
