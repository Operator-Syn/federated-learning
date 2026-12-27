"""One saved point as one file, which is either whole or refused.

A file has two lines of text and then the numbers::

    ambagai-point 1 <SHA-256 of everything after this line>
    {"arrays": [["weights", "<f4", [64, 51]], ...], "facts": {...}}
    <the bytes of the arrays, one after another>

:func:`write_point` writes to a temporary name first, so a stop in the middle never leaves half a
file under the real name. A power cut or a failing disk can still damage a file afterwards, and
the code in the first line shows that: one changed byte gives another code. :func:`read_point`
then raises :class:`PointError` and the caller starts from an earlier place.

Numbers come back exactly as they were, bit for bit, NaN and infinity included. Reading never runs
code from the file, so a file from elsewhere cannot do harm.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ambagai.logging.whole_files import write_whole

# The number after the name changes when older files cannot be read any more.
_FIRST_WORDS = b"ambagai-point 1 "


class PointError(ValueError):
    """A saved point cannot be used. The message says why, without naming the folder."""


@dataclass(frozen=True)
class PointContent:
    """What a saved point holds.

    Attributes:
        arrays: numbers by name.
        facts: everything else, as plain values that JSON can write.
    """

    arrays: Mapping[str, np.ndarray]
    facts: Mapping[str, Any] = field(default_factory=dict)


# ------------------------------------------------------------------------------------- as bytes
def _as_bytes(name: str, values: np.ndarray) -> bytes:
    """Return the bytes of an array.

    Args:
        name: its name, for the message.
        values: the array.

    Returns:
        Its values, row by row.

    Raises:
        TypeError: when it holds Python objects, whose bytes are places in memory and not values.
    """
    if values.dtype.hasobject:
        raise TypeError(f"the array {name!r} of a saved point holds Python objects")
    return values.tobytes()


def pack_point(content: PointContent) -> bytes:
    """Turn a point into the bytes of its file.

    Args:
        content: the point.

    Returns:
        The two lines and the numbers.

    Raises:
        TypeError: when an array holds Python objects or a fact cannot be written as JSON.
    """
    numbers = [_as_bytes(name, values) for name, values in content.arrays.items()]
    arrays = [[name, values.dtype.str, values.shape] for name, values in content.arrays.items()]
    header = json.dumps({"arrays": arrays, "facts": content.facts}).encode("ascii")
    body = b"".join([header, b"\n", *numbers])
    return _FIRST_WORDS + hashlib.sha256(body).hexdigest().encode("ascii") + b"\n" + body


def _checked_body(data: bytes) -> bytes:
    """Return what follows the first line, once it is known to be whole.

    Args:
        data: a whole file.

    Returns:
        The content.

    Raises:
        PointError: when the file is of another kind or version, is cut off or was changed.
    """
    first, line_break, body = data.partition(b"\n")
    if not line_break or not first.startswith(_FIRST_WORDS):
        raise PointError("it is not a saved point that this version can read")
    if hashlib.sha256(body).hexdigest().encode("ascii") != first.removeprefix(_FIRST_WORDS):
        raise PointError("it is damaged: its content does not match its checksum")
    return body


def _split_arrays(
    described: list[tuple[str, str, list[int]]], data: bytes
) -> dict[str, np.ndarray]:
    """Cut the numbers of a file back into arrays.

    Args:
        described: the name, type and shape of each, in the order of the bytes.
        data: the bytes of all of them.

    Returns:
        The arrays by name; each one is a copy that can be changed.
    """
    arrays, start = {}, 0
    for name, kind, shape in described:
        count = math.prod(shape)
        values = np.frombuffer(data, dtype=kind, count=count, offset=start)
        arrays[name] = values.reshape(shape).copy()
        start += values.nbytes
    return arrays


def unpack_point(data: bytes) -> PointContent:
    """Read a point from the bytes of its file.

    Args:
        data: what :func:`pack_point` made.

    Returns:
        The point.

    Raises:
        PointError: when it is damaged or cannot be read.
    """
    header, _, numbers = _checked_body(data).partition(b"\n")
    try:
        described = json.loads(header)
        return PointContent(_split_arrays(described["arrays"], numbers), described["facts"])
    # The checksum fits, so the file is as it was written. Then another version wrote it.
    except (ValueError, KeyError, TypeError) as error:
        raise PointError(f"its content cannot be read ({type(error).__name__})") from error


# ------------------------------------------------------------------------------------ as a file
def write_point(path: Path, content: PointContent, durable: bool = False) -> None:
    """Write a point, completely or not at all, in place of an older one.

    Args:
        path: the file; its folder must exist.
        content: the point.
        durable: wait until the disk has it, so that it is there after a power cut.

    Raises:
        OSError: when the disk refuses. An older file is still there then.
    """
    write_whole(path, pack_point(content), durable)


def read_point(path: Path) -> PointContent | None:
    """Read a point.

    Args:
        path: the file.

    Returns:
        The point, or None when there is no such file.

    Raises:
        PointError: when there is one that cannot be used.
    """
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as error:
        raise PointError(f"the disk could not read it ({type(error).__name__})") from error
    return unpack_point(data)
