"""Turn the values of an event into something JSON can hold, without a person's folder names."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Set
from functools import cache
from pathlib import Path, PurePath

import numpy as np

# Digits kept of a number that is not whole. The exact numbers are in the run's tables.
_DIGITS = 8


def _home() -> PurePath | None:
    """Return this user's home folder, or None when there is none to hide."""
    try:
        home = Path.home()
    except RuntimeError:
        return None
    # A home of "/" would match the start of every path.
    return None if home == Path(home.anchor) else home


@cache
def _pattern(home: PurePath) -> re.Pattern[str]:
    """Build the search for a home folder.

    Args:
        home: the folder.

    Returns:
        A pattern for each way a text can write it: as it is, with forward slashes, and with the
        doubled backslashes that Python puts into error texts on Windows. A longer name that only
        starts alike, such as ``/home/anna`` for ``/home/ann``, does not match.
    """
    plainly = str(home)
    forms = {plainly, home.as_posix(), plainly.replace("\\", "\\\\")}
    longest_first = sorted(forms, key=len, reverse=True)
    return re.compile(rf"(?:{'|'.join(map(re.escape, longest_first))})(?![\w-]|\.\w)")


def hide_home(text: str) -> str:
    """Write ``~`` for the home folder, whose name is often a person's name.

    Args:
        text: any text, for example a traceback.

    Returns:
        The text with every path under the home folder shortened: ``/home/someone/repo/a.py``
        becomes ``~/repo/a.py``.
    """
    home = _home()
    return text if home is None else _pattern(home).sub("~", text)


def _plain_number(value: float) -> float | str:
    """Round a number to eight digits, and spell out one that JSON cannot hold.

    Args:
        value: any number: 0.123456789123 gives 0.12345679.

    Returns:
        The rounded number, or ``"nan"``, ``"inf"`` or ``"-inf"``.
    """
    return float(f"{value:.{_DIGITS}g}") if math.isfinite(value) else str(value)


def plain(value: object) -> object:
    """Turn a value into plain lists, dicts, numbers and text.

    Args:
        value: the value of an event.

    Returns:
        The same content for JSON. A type that is not known here becomes its text, because a log
        line must never be the reason that a run fails.
    """
    if isinstance(value, np.generic | np.ndarray):
        return plain(value.tolist())
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        return _plain_number(value)
    if isinstance(value, Mapping):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, Set):
        # A set has no order of its own, so two equal runs could write it differently.
        return sorted((plain(item) for item in value), key=str)
    if isinstance(value, list | tuple):
        return [plain(item) for item in value]
    if isinstance(value, PurePath):
        # Written the same way on every system.
        return hide_home(value.as_posix())
    return hide_home(str(value))
