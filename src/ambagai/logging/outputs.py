"""Connect outputs (files, the screen) to everything the package logs, and take them off again.

This is the only module that touches the shared state of Python's logging.
"""

from __future__ import annotations

import logging
import sys
import warnings
from collections.abc import Iterator
from contextlib import contextmanager

from ambagai.logging.formats import WARNINGS_LOGGER, ScreenFormat, event_name

PACKAGE_LOGGER = "ambagai"
# What a log holds: the package's own events, and warnings of Python and its libraries.
_WATCHED = (PACKAGE_LOGGER, WARNINGS_LOGGER)


def _match_level(logger: logging.Logger) -> None:
    """Let a logger pass exactly what its most detailed output wants.

    Args:
        logger: a watched logger. Without any output it goes back to following the root logger.
    """
    levels = [handler.level for handler in logger.handlers]
    logger.setLevel(min(levels) if levels else logging.NOTSET)


def _capture_warnings() -> None:
    """Send Python's warnings to the log while there is an output, and to the screen otherwise."""
    capturing = warnings.showwarning.__module__ == "logging"
    wanted = bool(logging.getLogger(WARNINGS_LOGGER).handlers)
    if capturing != wanted:
        logging.captureWarnings(wanted)


def attach(handler: logging.Handler) -> None:
    """Send everything the package logs to an output as well.

    Args:
        handler: the output, with its level and format set.
    """
    for logger in map(logging.getLogger, _WATCHED):
        logger.addHandler(handler)
        _match_level(logger)
    _capture_warnings()


def _close(handler: logging.Handler) -> None:
    """Close an output, and only report it when its last lines cannot be written.

    Closing a file writes what is left, which fails on a full disk. The command has done its work by
    then, so that must not turn it into a failed one.
    """
    try:
        handler.close()
    except OSError as error:
        print(f"ambagai: warning: the log is not complete: {error}", file=sys.stderr, flush=True)


def detach(handler: logging.Handler) -> None:
    """Take an output off and close it. Safe to call twice.

    Args:
        handler: an output given to :func:`attach`.
    """
    for logger in map(logging.getLogger, _WATCHED):
        logger.removeHandler(handler)
        _match_level(logger)
    _capture_warnings()
    _close(handler)


# The command line's own last message says these, so the screen would show them twice.
_TOLD_BY_THE_COMMAND = {"stopped", "check_failed"}


class ScreenHandler(logging.Handler):
    """Prints to whatever standard error is at that moment, so the command's results stay apart."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Leave out what the command line says itself.

        Args:
            record: the record.

        Returns:
            Whether to print it.
        """
        return event_name(record) not in _TOLD_BY_THE_COMMAND

    def emit(self, record: logging.LogRecord) -> None:
        """Print one record.

        Args:
            record: the record.
        """
        try:
            print(self.format(record), file=sys.stderr, flush=True)
        except Exception:  # noqa: BLE001 - a closed screen must not stop a run
            self.handleError(record)


def _screens() -> list[logging.Handler]:
    """Return the screen output, in a list that is empty when nothing is shown."""
    return [h for h in logging.getLogger(PACKAGE_LOGGER).handlers if type(h) is ScreenHandler]


@contextmanager
def quiet_screen() -> Iterator[None]:
    """Show only warnings on the screen inside the block. The log files still get everything.

    For a short piece of work whose every round would push the progress of the long work away.

    Yields:
        Nothing.
    """
    before = [(screen, screen.level) for screen in _screens()]
    for screen, level in before:
        screen.setLevel(max(level, logging.WARNING))
    try:
        yield
    finally:
        for screen, level in before:
            screen.setLevel(level)


def show_on_screen(level: int = logging.WARNING) -> ScreenHandler:
    """Print the package's events from a level up, until the output is detached.

    A second call changes the level of the first. Without any call warnings would still be printed
    by Python itself, but only as long as no log file is open.

    Args:
        level: ``WARNING`` by default; ``INFO`` follows a command as it works.

    Returns:
        The output, for :func:`detach`.
    """
    for old in _screens():
        detach(old)
    screen = ScreenHandler(level)
    screen.setFormatter(ScreenFormat())
    attach(screen)
    return screen


def is_shown_somewhere() -> bool:
    """Say whether a warning would reach a person without the log files.

    Returns:
        True when the screen is connected, or when the program around this package (a notebook, a
        test) has set up logging of its own.
    """
    own = logging.getLogger(PACKAGE_LOGGER).handlers
    return bool(logging.getLogger().handlers) or any(type(h) is ScreenHandler for h in own)
