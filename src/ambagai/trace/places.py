"""Know every number that the results show, and where: the other half of tracing a text.

A number in a text is rounded, and a table has it in two forms: the CSV with every digit and the
Markdown table as a reader sees it. Both are looked at, because half the width of an interval is
only in the second one, and only the first can be rounded to two decimals. The settings of the
study are known too, because a results chapter repeats some of them.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ambagai.config.changes import flat_settings
from ambagai.study.file_values import read_values
from ambagai.trace.outputs import Output
from ambagai.trace.quoted import QuotedNumber, numbers_in_line

# The kinds of file of an output that hold numbers to read.
_EXACT = (".csv", ".json")
_SHOWN = ".md"
SETTINGS_FILE = "configs/base.yaml"
# The binary form of 0.0005 is not exactly that, and a number on the edge may be rounded either way.
_ON_THE_EDGE = 1e-9
_LINE = re.compile(r"^line \d+$")


@dataclass(frozen=True)
class Place:
    """One number in the results.

    Attributes:
        file: its file, from ``results/`` on, or the settings file.
        where: the row and column, the field or the line.
        value: the number without its sign; a percentage as its hundredth.
        is_shown: whether it was rounded already, as in a table for a reader.
        output: the output it belongs to; None for a setting.
    """

    file: str
    where: str
    value: float
    is_shown: bool = False
    output: Output | None = None

    @property
    def text(self) -> str:
        """The place in words."""
        return f"{self.file}: {self.where}"


def _as_number(value: Any) -> float | None:
    """Return a value as a number without its sign, when it is one that can be quoted."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = abs(float(value))
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _as_fraction(number: QuotedNumber) -> float:
    """Return a number with its percent mark worked in."""
    return float(number.value / 100 if number.is_percent else number.value)


def _places_in(path: Path, output: Output, file: str) -> Iterator[Place]:
    """Give every number of one file."""
    for where, value in read_values(path).items():
        if path.suffix in _EXACT:
            number = _as_number(value)
            if number is not None:
                yield Place(file, where, number, output=output)
        elif _LINE.match(where):
            for shown in numbers_in_line(str(value)):
                yield Place(file, f"{where} ({shown.around})", _as_fraction(shown), True, output)


def places_in_results(results: Path, outputs: Sequence[Output]) -> list[Place]:
    """Read every number of the results.

    Args:
        results: the folder ``results/``.
        outputs: the outputs to read.

    Returns:
        The numbers with their places, those with every digit first.

    Raises:
        UnreadableFileError: when a file is damaged.
    """
    files = [
        (results / one.folder / name, one)
        for one in outputs
        for name in one.files
        if Path(name).suffix in (*_EXACT, _SHOWN)
    ]
    exact_first = sorted(files, key=lambda pair: pair[0].suffix == _SHOWN)
    return [
        place
        for path, output in exact_first
        for place in _places_in(path, output, path.relative_to(results).as_posix())
    ]


def _leaves(value: Any) -> Iterator[Any]:
    """Give every single value of a setting, which can be a list."""
    if isinstance(value, Mapping):
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        for inner in value:
            yield from _leaves(inner)
    else:
        yield value


def places_in_settings(settings: Mapping[str, Any]) -> list[Place]:
    """Read every number of the study's settings.

    Args:
        settings: the config as nested dicts.

    Returns:
        The numbers with their keys.
    """
    return [
        Place(SETTINGS_FILE, key, number, is_shown=True)
        for key, value in flat_settings(settings).items()
        for leaf in _leaves(value)
        if (number := _as_number(leaf)) is not None
    ]


class PlaceIndex:
    """Every known number, ready to be asked for."""

    def __init__(self, places: Sequence[Place]) -> None:
        """Keep the places.

        Args:
            places: the places; the first ones are named first.
        """
        self._places = list(places)
        self._values = np.array([one.value for one in self._places], dtype=float)
        self._shown = np.array([one.is_shown for one in self._places], dtype=bool)

    def find(self, number: QuotedNumber) -> list[Place]:
        """Find every place whose number reads like a quoted one when it is rounded as that is.

        The sign is left out, because a text says "0.014 lower" where a table has -0.014. A number
        that a table shows is rounded already, so it has to be the same one.

        Args:
            number: the number from a text.

        Returns:
            The places, in the order they were given.
        """
        return [self._places[at] for at in np.flatnonzero(self._fits(number))]

    def share_found_by_chance(self) -> float:
        """Say how many of the numbers from 0.000 to 0.999 are in some place.

        It shows how little it says when a number is found: where nearly all of them are, a typing
        mistake nearly always gives a number that is found too.

        Returns:
            The share of the 1,000 numbers, from 0 to 1.
        """
        numbers = [numbers_in_line(f"{thousandths / 1000:.3f}")[0] for thousandths in range(1000)]
        return sum(bool(self._fits(number).any()) for number in numbers) / len(numbers)

    def _fits(self, number: QuotedNumber) -> NDArray[np.bool_]:
        """Mark every place whose number reads like a quoted one when it is rounded as that is."""
        step = float(Decimal(1).scaleb(-number.decimals - (2 if number.is_percent else 0)))
        distance = np.abs(self._values - _as_fraction(number))
        allowed = np.where(self._shown, 0.0, step / 2)
        edge = _ON_THE_EDGE * np.maximum(1.0, self._values)
        return distance <= allowed + edge
