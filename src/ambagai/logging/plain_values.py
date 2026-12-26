"""Turn the values of an event into something JSON can hold, without a person's folder names."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Set
from functools import cache
from pathlib import Path, PurePath

import numpy as np

# Digits kept of a number that is not whole. The exact numbers are in the run's tables.
_DIGITS = 8


@cache
def _home() -> str | None:
    """Return this user's home folder, or None when there is none to hide."""
    try:
        home = Path.home()
    except RuntimeError:
        return None
    # A home of "/" would match the start of every path.
    return None if home == Path(home.anchor) else str(home)


def hide_home(text: str) -> str:
    """Write ``~`` for the home folder, whose name is often a person's name.

    Args:
        text: any text, for example a traceback.

    Returns:
        The text with every path under the home folder shortened: ``/home/someone/repo/a.py``
        becomes ``~/repo/a.py``.
    """
    home = _home()
    if home is None:
        return text
    # With the separator, so that /home/ann does not match inside /home/anna.
    return text.replace(home + os.sep, "~" + os.sep)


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
    if isinstance(value, str | PurePath):
        return hide_home(str(value))
    return hide_home(str(value))
