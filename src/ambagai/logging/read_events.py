"""Read ``events.jsonl`` back, for an analysis or to compare two runs."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

# What differs between two equal runs: the time of day and what was measured on the computer.
_CLOCK_FIELDS = ("time", "clock")

Event = dict[str, Any]


def read_events(path: Path) -> list[Event]:
    """Read every event of a log.

    Args:
        path: an ``events.jsonl``.

    Returns:
        One dict per event, in the order they happened. A last line that was cut off, which a power
        cut can leave, is not returned.

    Raises:
        ValueError: when any other line is damaged; the message gives its number.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    events: list[Event] = []
    for number, line in enumerate(lines, start=1):
        try:
            events.append(json.loads(line))
        except ValueError as error:
            if number == len(lines):
                break
            raise ValueError(f"{path}, line {number} is not a complete event: {error}") from error
    return events


def without_clock(events: Iterable[Event]) -> list[Event]:
    """Leave out what differs between two equal runs, so that their logs can be compared.

    Args:
        events: events from :func:`read_events`.

    Returns:
        The events without ``time`` and ``clock``.
    """
    return [{k: v for k, v in event.items() if k not in _CLOCK_FIELDS} for event in events]
