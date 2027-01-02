"""Read a result file as places and values, so that two files can be compared place by place.

"The files differ" helps nobody. "Row 3 (S2), Lowest u" does. Each kind of file has one reader
here, and every reader gives the same thing: for each place in the file the value that stands there.
"""

from __future__ import annotations

import csv
import io
import json
import re
import zlib
from collections.abc import Callable, Mapping
from itertools import islice, takewhile
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib import image

from ambagai.config.changes import flat_settings

Values = Mapping[str, Any]

# A number with a fraction, such as a mean, makes no name for a row; a word, a count, a floor and a
# scenario such as S4@0.1 do.
_IN_A_ROW_NAME = re.compile(r"[^.]*(@0\.\d{1,2})?|0\.\d{1,2}")
_WORDS_IN_A_ROW_NAME = 3
# The first cell of every row in the table of a trial.
_TRIAL = "trial"
# The code that wrote a file is not a number in it. It changes with every commit, also with the one
# that stores the results. The hashes of the files beside it change with the last digit of a number
# and with the way a picture is packed, and those files are compared themselves.
_NOT_COMPARED = ("code.", "files.")
_STREAM = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.DOTALL)


class UnreadableFileError(ValueError):
    """A result file is damaged. The message says which one and how."""


def _row_name(number: int, cells: list[str]) -> str:
    """Name a row of a table by its number and the words it begins with: ``row 3 (S2, low)``."""
    own = cells[cells[:1] == [_TRIAL] :]
    words = takewhile(lambda cell: cell and _IN_A_ROW_NAME.fullmatch(cell), own)
    return f"row {number} ({', '.join(islice(words, _WORDS_IN_A_ROW_NAME))})"


def read_csv(content: bytes) -> Values:
    """Read a table: one value for every cell, as it is written."""
    header, *rows = csv.reader(io.StringIO(content.decode("utf-8"), newline=""))
    return {
        f"{_row_name(number, row)}, {column}": cell
        for number, row in enumerate(rows, start=1)
        for column, cell in zip(header, row, strict=True)
    }


def _keyed(node: Any) -> Any:
    """Turn every list into a dict by position, because only dicts have named places."""
    if isinstance(node, Mapping):
        return {str(key): _keyed(value) for key, value in node.items()}
    if isinstance(node, list):
        return {str(number): _keyed(value) for number, value in enumerate(node)}
    return node


def read_json(content: bytes) -> Values:
    """Read a JSON file: one value for every field, without the code version and the hashes."""
    flat = flat_settings(_keyed(json.loads(content)))
    return {key: value for key, value in flat.items() if not key.startswith(_NOT_COMPARED)}


def read_text(content: bytes) -> Values:
    """Read a text file: one value for every line."""
    lines = content.decode("utf-8").splitlines()
    return {f"line {number}": line for number, line in enumerate(lines, start=1)}


def read_png(content: bytes) -> Values:
    """Read a picture: its points as one array, whatever way they were packed."""
    return {"the picture": image.imread(io.BytesIO(content), format="png")}


def read_pdf(content: bytes) -> Values:
    """Read a PDF figure: the drawing itself, whatever way it was packed.

    Two versions of the packing library give other bytes for the same drawing, so the streams of
    the file are unpacked first.
    """
    if not content.startswith(b"%PDF"):
        raise ValueError("it does not start like a PDF")
    streams = []
    for packed in _STREAM.findall(content):
        try:
            streams.append(zlib.decompress(packed))
        except zlib.error:
            # A stream that is not packed counts as it is.
            streams.append(packed)
    return {"the drawing": b"\n".join(streams)}


READERS: Mapping[str, Callable[[bytes], Values]] = {
    ".csv": read_csv,
    ".json": read_json,
    ".md": read_text,
    ".png": read_png,
    ".pdf": read_pdf,
}


def read_values(path: Path) -> Values:
    """Read a result file.

    Args:
        path: the file.

    Returns:
        The value at every place.

    Raises:
        UnreadableFileError: when the file is damaged or of a kind that no result has.
    """
    reader = READERS.get(path.suffix)
    if reader is None:
        raise UnreadableFileError(f"{path.name} is no kind of file that a report writes")
    try:
        return reader(path.read_bytes())
    # Each library has its own errors for a cut-off file, and all of them mean the same here.
    except (ValueError, SyntaxError, EOFError, OSError, StopIteration) as error:
        raise UnreadableFileError(f"{path.name} cannot be read: {error}") from error


def _as_number(value: Any) -> float | None:
    """Return a value as a number when it is one, also when it is written as text."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# Far below the last digit that any table shows, and far above what another order of adding up
# the same numbers can change.
_CLOSE = 1e-9
# Of the full brightness of one colour. Less than that is how a system rounds, and no eye sees it.
_SAME_COLOUR = 2 / 255
# What is left of a zero when another processor adds up in another order, such as 1e-17.
_NOTHING = 1e-15


def is_same(one: Any, other: Any) -> bool:
    """Whether two values are the same, apart from the last digits of a number.

    Args:
        one: a value from a reader.
        other: the value at the same place of another file.

    Returns:
        True for equal text, for numbers that differ by less than a billionth of themselves or by
        no more than the rounding of a zero, and for pictures of the same size whose points have
        the same colours.
    """
    if isinstance(one, np.ndarray) and isinstance(other, np.ndarray):
        return one.shape == other.shape and np.allclose(one, other, rtol=0, atol=_SAME_COLOUR)
    if one == other:
        return True
    first, second = _as_number(one), _as_number(other)
    if first is None or second is None:
        return False
    return abs(first - second) <= max(_CLOSE * max(abs(first), abs(second)), _NOTHING)
