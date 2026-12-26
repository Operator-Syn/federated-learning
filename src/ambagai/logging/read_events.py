"""Read ``events.jsonl`` back, for an analysis or to compare two runs."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ambagai.logging.events import log_event
from ambagai.logging.formats import WARNING_EVENT

# What differs between two equal runs: the time of day and what was measured on the computer.
_CLOCK_FIELDS = ("time", "clock")

_LOG = logging.getLogger(__name__)

Event = dict[str, Any]


def _parse(line: bytes) -> Event | None:
    """Read one line.

    Args:
        line: the line without its line break.

    Returns:
        The event, or None when the line does not hold a whole one.
    """
    try:
        event = json.loads(line)
    except ValueError:  # covers text that is cut off inside a character too
        return None
    return event if isinstance(event, dict) else None


def read_events(path: Path) -> list[Event]:
    """Read every whole event of a log.

    A power cut can leave half a line. Such a line is passed over with a warning that names it, so
    one bad line never hides the others.

    Args:
        path: an ``events.jsonl``.

    Returns:
        One dict per event, in the order they happened.
    """
    # Split at line breaks alone: str.splitlines also splits at characters inside a text.
    lines = [line for line in path.read_bytes().split(b"\n") if line.strip()]
    events = [_parse(line) for line in lines]
    damaged = [number for number, event in enumerate(events, start=1) if event is None]
    if damaged:
        log_event(
            _LOG,
            "damaged_lines",
            f"{path.name}: passed over damaged lines {damaged}",
            level=logging.WARNING,
            lines=damaged,
        )
    return [event for event in events if event is not None]


def without_clock(events: Iterable[Event]) -> list[Event]:
    """Leave out what differs between two equal runs, so that their logs can be compared.

    Warnings of Python and its libraries are left out as a whole. Their text holds the place of a
    file on this computer, and Python shows most of them only once per process.

    Args:
        events: events from :func:`read_events`.

    Returns:
        The other events without ``time`` and ``clock``.
    """
    return [
        {key: value for key, value in event.items() if key not in _CLOCK_FIELDS}
        for event in events
        if event.get("event") != WARNING_EVENT
    ]
