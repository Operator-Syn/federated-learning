"""The first and the last event of every command's log: what was asked for, and that it ended well.

A log without the second one belongs to a command that was stopped (``stopped`` is then its last
event) or killed.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path

from ambagai.config.changes import changed_settings
from ambagai.config.schema import ResolvedConfig
from ambagai.logging.events import log_event
from ambagai.logging.machine import used_so_far
from ambagai.logging.provenance import code_version, host_record, library_versions
from ambagai.logging.stopwatch import Stopwatch

_LOG = logging.getLogger(__name__)


def log_command_start(
    command: str, config: ResolvedConfig, options: Mapping[str, object], subject: str = ""
) -> None:
    """Log what was asked for, and with which code, packages and computer.

    Args:
        command: the command's name.
        config: its resolved config; the settings that differ from ``configs/base.yaml`` are logged.
        options: its other options, as they were given.
        subject: what the command works on, for the reader, for example a run's condition and seed.
    """
    log_event(
        _LOG,
        "command_started",
        f"started {command} {subject}".rstrip(),
        command=command,
        options=dict(options),
        changed_settings=changed_settings(config),
        git=code_version(Path(__file__).resolve()),
        versions=library_versions(),
        clock={"host": host_record()},
    )


def log_command_end(command: str, watch: Stopwatch) -> None:
    """Log that a command did everything it had to do.

    Args:
        command: the command's name.
        watch: started with the command.
    """
    log_event(
        _LOG,
        "command_finished",
        f"finished {command}",
        command=command,
        clock=used_so_far(watch),
    )
