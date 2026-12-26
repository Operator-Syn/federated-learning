"""The log of a command that is not a run: ``data build``, ``data report``, ``data correct``.

Such a command replaces its output when it is used again, and may keep parts of it. So each use gets
a log folder of its own, and none is ever overwritten::

    data/processed/logs/data-build_2026-12-26T093000Z/log.txt
                                                     /events.jsonl

A run has its log inside its own run folder instead (:mod:`ambagai.logging.run_folder`).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from itertools import count
from pathlib import Path

from ambagai.config.changes import changed_settings
from ambagai.config.schema import ResolvedConfig
from ambagai.logging.events import log_event
from ambagai.logging.log_files import LogFiles
from ambagai.logging.machine import used_so_far
from ambagai.logging.provenance import code_version, host_record, library_versions
from ambagai.logging.stopwatch import Stopwatch

LOGS_FOLDER = "logs"

_LOG = logging.getLogger(__name__)


class LogFolderError(RuntimeError):
    """A command's log has no place to go. The message says where and why."""


def _make_logs_folder(output: Path) -> Path:
    """Create the folder that holds the logs of every use of a command.

    Args:
        output: the folder with the command's output.

    Returns:
        ``<output>/logs``.

    Raises:
        LogFolderError: when it cannot be made, for example because ``output`` is a link to a drive
            that is not connected.
    """
    logs = output / LOGS_FOLDER
    try:
        logs.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise LogFolderError(
            f"cannot make the folder for the log, {logs} ({error.strerror}); if a part of it is a "
            "link to another drive, connect that drive"
        ) from error
    return logs


def new_log_folder(output: Path, command: str) -> Path:
    """Create an empty folder for one use of a command.

    Args:
        output: the folder with the command's output, created when needed.
        command: the command's name, for example ``data-build``.

    Returns:
        ``<output>/logs/<command>_<time in UTC>``, with ``_2``, ``_3`` and so on added when two uses
        start in the same second.

    Raises:
        LogFolderError: when there is no place for the logs.
    """
    logs = _make_logs_folder(output)
    name = f"{command}_{datetime.now(UTC):%Y-%m-%dT%H%M%SZ}"
    for number in count(1):
        folder = logs / (name if number == 1 else f"{name}_{number}")
        try:
            folder.mkdir()
        except FileExistsError:
            continue
        return folder
    raise AssertionError("count never ends")


def _log_start(command: str, config: ResolvedConfig, options: Mapping[str, object]) -> None:
    """Log what was asked for, and with which code, packages and computer."""
    log_event(
        _LOG,
        "command_started",
        f"started {command}",
        command=command,
        options=dict(options),
        changed_settings=changed_settings(config),
        git=code_version(Path(__file__).resolve()),
        versions=library_versions(),
        clock={"host": host_record()},
    )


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

    Raises:
        LogFolderError: when there is no place for the log. The command has done nothing then.
    """
    folder, watch = new_log_folder(output, command), Stopwatch()
    with LogFiles(folder, config.log.level):
        _log_start(command, config, options)
        yield folder
        log_event(_LOG, "command_finished", f"finished {command}", clock=used_so_far(watch))
