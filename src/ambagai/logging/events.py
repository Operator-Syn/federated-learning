"""Write one event to the log: a name to search for, a sentence to read and values to analyse.

Every module logs through its own standard logger and this one function::

    _LOG = logging.getLogger(__name__)

    log_event(_LOG, "deadline_set", f"deadline {deadline:.1f}", deadline=deadline, late=[3, 17])

Where the event ends up (``log.txt``, ``events.jsonl``, the screen, nowhere) is decided once per
command in :mod:`ambagai.logging.log_files`, never by the module that logs. Without a log open an
event costs next to nothing, so functions stay usable on their own.

The rules for names, levels and values are in ``docs/plan/12-logging-outputs-reporting.md``.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

# The attributes an event adds to a standard log record. The formats read them.
EVENT_NAME, EVENT_DATA, EVENT_CLOCK = "event_name", "event_data", "event_clock"


def log_event(
    logger: logging.Logger,
    name: str,
    message: str,
    *,
    level: int = logging.INFO,
    clock: Mapping[str, object] | None = None,
    error: BaseException | None = None,
    **data: object,
) -> None:
    """Log one event.

    It only reads its arguments. It never draws a random number and never changes a value, so a run
    gives the same result with and without a log.

    Args:
        logger: the calling module's own logger, ``logging.getLogger(__name__)``.
        name: what happened, in ``snake_case``, for example ``deadline_set``. It stays the same
            from run to run, because an analysis filters on it.
        message: the same fact as one line for a reader.
        level: ``DEBUG`` for detail, ``INFO`` for what happened, ``WARNING`` for something that can
            affect a result, ``ERROR`` for what stopped the command.
        clock: what belongs to this computer or this moment, such as seconds taken or memory used.
            It is kept apart from the rest because it differs between two equal runs.
        error: the error the event is about; its traceback is logged with it.
        **data: the values behind the message. Numbers, text, lists, dicts and NumPy arrays.
    """
    logger.log(
        level,
        "%s",
        message,
        exc_info=error,
        extra={EVENT_NAME: name, EVENT_DATA: data, EVENT_CLOCK: dict(clock or {})},
    )


def log_stop(logger: logging.Logger, error: BaseException) -> None:
    """Log why a command ends early, with the place in the code where it happened.

    Args:
        logger: the calling module's own logger.
        error: what stopped it: an error or Ctrl+C. The system's own stop signal ends a data command
            at once, so its log just breaks off.
    """
    message = f"stopped: {type(error).__name__}: {error}"
    log_event(logger, "stopped", message, level=logging.ERROR, error=error)
