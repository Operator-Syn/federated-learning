"""The log of a command that is not a run: ``data build``, ``data report``, ``data correct``.

Such a command replaces its output when it is used again, and may keep parts of it. So each use gets
a log folder of its own, and none is ever overwritten::

    data/processed/logs/data-build_2026-12-26T093000Z/log.txt
                                                     /events.jsonl

A run has its log inside its own run folder instead (:mod:`ambagai.logging.run_folder`).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from itertools import count
from pathlib import Path

from ambagai.config.schema import ResolvedConfig
from ambagai.logging.command_events import log_command_end, log_command_start
from ambagai.logging.log_files import LogFiles
from ambagai.logging.stopwatch import Stopwatch

LOGS_FOLDER = "logs"


def new_log_folder(output: Path, command: str) -> Path:
    """Create an empty folder for one use of a command.

    Args:
        output: the folder with the command's output, created when needed.
        command: the command's name, for example ``data-build``.

    Returns:
        ``<output>/logs/<command>_<time in UTC>``, with ``_2``, ``_3`` and so on added when two uses
        start in the same second.
    """
    name = f"{command}_{datetime.now(UTC):%Y-%m-%dT%H%M%SZ}"
    for number in count(1):
        folder = output / LOGS_FOLDER / (name if number == 1 else f"{name}_{number}")
        try:
            folder.mkdir(parents=True)
        except FileExistsError:
            continue
        return folder
    raise AssertionError("count never ends")


@contextmanager
def command_log(
    output: Path, command: str, config: ResolvedConfig, options: Mapping[str, object]
) -> Iterator[Path]:
    """Log everything a command does, from its first step to its end or to what stopped it.

    Args:
        output: the folder with the command's output.
        command: the command's name.
        config: its resolved config; ``log.level`` is read.
        options: its other options, as they were given.

    Yields:
        The log folder.
    """
    folder, watch = new_log_folder(output, command), Stopwatch()
    with LogFiles(folder, config.log.level):
        log_command_start(command, config, options)
        yield folder
        log_command_end(command, watch)
