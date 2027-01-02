"""Read a table back from the ``.md`` file that a report wrote for a reader.

That file has the numbers as they should be seen: three decimals, a mean with its interval in one
cell, and ``n/a`` for what is missing. The thesis shows the same, so nothing is rounded twice.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


class ShownTableError(ValueError):
    """A table for a reader cannot be read. The message names its file."""


@dataclass(frozen=True)
class ShownTable:
    """A table as a reader sees it.

    Attributes:
        columns: the headings.
        rows: the cells below them, as text.
        notes: the paragraphs below the table, such as what an interval means.
    """

    columns: Sequence[str]
    rows: Sequence[Sequence[str]]
    notes: Sequence[str]


def _cells(line: str) -> list[str]:
    """Split one line of a Markdown table."""
    return [cell.strip() for cell in line.strip().removeprefix("|").removesuffix("|").split("|")]


def _paragraphs(lines: Sequence[str]) -> list[str]:
    """Join the lines between two empty ones."""
    return [" ".join(part.split()) for part in "\n".join(lines).split("\n\n") if part.strip()]


def read_shown_table(path: Path) -> ShownTable:
    """Read the table of a Markdown file with its notes.

    Args:
        path: the file.

    Returns:
        The table.

    Raises:
        ShownTableError: when the file cannot be read, has no table, or has a row with another
            number of cells.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise ShownTableError(f"{path} cannot be read ({error!r})") from error
    of_table = [number for number, line in enumerate(lines) if line.startswith("|")]
    if len(of_table) < 2:
        raise ShownTableError(f"{path} has no table")
    columns, _, *rows = [_cells(lines[number]) for number in of_table]
    if any(len(row) != len(columns) for row in rows):
        raise ShownTableError(f"{path} has a row that is not {len(columns)} cells long")
    return ShownTable(columns, rows, _paragraphs(lines[of_table[-1] + 1 :]))
