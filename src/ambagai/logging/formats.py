"""The two forms of a log line: a sentence for a reader and a JSON object for an analysis.

Both are made from the same standard log record, so ``log.txt`` and ``events.jsonl`` always tell the
same story in the same order.
"""

from __future__ import annotations

import json
import logging
import traceback
from datetime import UTC, datetime

from ambagai.logging.events import EVENT_CLOCK, EVENT_DATA, EVENT_NAME
from ambagai.logging.plain_values import hide_home, plain

# The logger behind ``logging.captureWarnings``, for warnings of Python and its libraries.
WARNINGS_LOGGER = "py.warnings"
WARNING_EVENT = "python_warning"

_INDENT = "    "
# The value of an event that holds a traceback as text.
_DETAILS = "details"


def _moment(record: logging.LogRecord) -> datetime:
    """Return when a record was made, in UTC."""
    return datetime.fromtimestamp(record.created, UTC)


def event_name(record: logging.LogRecord) -> str:
    """Return a record's event name.

    Args:
        record: a log record, from :func:`~ambagai.logging.events.log_event` or not.

    Returns:
        Its own name, ``python_warning`` for a warning of Python or a library, or ``message`` for
        any other line.
    """
    fallback = WARNING_EVENT if record.name == WARNINGS_LOGGER else "message"
    return getattr(record, EVENT_NAME, fallback)


class TextFormat(logging.Formatter):
    """``2026-12-26T09:30:00Z INFO deadline 412.5``, with a traceback below it when there is one.

    An event about an error that happened elsewhere, such as in a worker process, has no error
    object. It gives the traceback as text in the value ``details``, which is written there too.

    Further lines of the same event are indented, so that only an event starts at the left edge.
    """

    def format(self, record: logging.LogRecord) -> str:
        """Write one record.

        Args:
            record: the record.

        Returns:
            Its line or lines, without the last line break.
        """
        line = f"{_moment(record):%Y-%m-%dT%H:%M:%SZ} {record.levelname} {record.getMessage()}"
        if record.exc_info and record.exc_info[1]:
            line += "\n" + "".join(traceback.format_exception(record.exc_info[1])).rstrip()
        if details := getattr(record, EVENT_DATA, {}).get(_DETAILS):
            line += f"\n{str(details).rstrip()}"
        return hide_home(line).replace("\n", f"\n{_INDENT}")


class ScreenFormat(logging.Formatter):
    """``ambagai: warning: ...``, in the style of the command line's own messages."""

    def format(self, record: logging.LogRecord) -> str:
        """Write one record without a time or a traceback; the log files have both.

        Args:
            record: the record.

        Returns:
            Its line.
        """
        label = "" if record.levelno == logging.INFO else f"{record.levelname.lower()}: "
        return f"ambagai: {label}{record.getMessage()}"


def _error_object(error: BaseException) -> dict[str, str]:
    """Describe an error: its type, its message and the traceback."""
    return {
        "type": type(error).__name__,
        "message": hide_home(str(error)),
        "traceback": hide_home("".join(traceback.format_exception(error))),
    }


class JsonLineFormat(logging.Formatter):
    """One JSON object per line, for ``pandas.read_json(path, lines=True)``."""

    def format(self, record: logging.LogRecord) -> str:
        """Write one record.

        Args:
            record: the record.

        Returns:
            An object with ``time``, ``level``, ``source`` (the module), ``event``, ``message`` and
            ``data``, then ``clock`` and ``error`` only where there is one.
        """
        line: dict[str, object] = {
            "time": f"{_moment(record).isoformat(timespec='milliseconds').removesuffix('+00:00')}Z",
            "level": record.levelname,
            "source": record.name,
            "event": event_name(record),
            "message": hide_home(record.getMessage()),
            "data": plain(getattr(record, EVENT_DATA, {})),
        }
        if clock := getattr(record, EVENT_CLOCK, None):
            line["clock"] = plain(clock)
        if record.exc_info and record.exc_info[1]:
            line["error"] = _error_object(record.exc_info[1])
        # Only plain letters, so that no character inside a text can be taken for the end of a line.
        return json.dumps(line, allow_nan=False, ensure_ascii=True)
