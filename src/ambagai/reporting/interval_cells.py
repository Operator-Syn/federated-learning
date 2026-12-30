"""The two forms of a table of means with intervals: numbers for the CSV, text for a reader."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from ambagai.reporting.tables import format_value
from ambagai.stats.ci import MeanInterval

# A table before it is written: one dict per row, from column heading to cell.
Row = dict[str, object]
# From this size on a number is a count or a time, and its decimals say nothing.
_WHOLE_FROM = 1000
_SMALLEST_P = 0.001


class PValue(float):
    """A p value. In the CSV it is the number; a reader sees ``< 0.001`` where it would be 0.000."""

    def text(self) -> str:
        """Write it for a reader."""
        return f"< {_SMALLEST_P}" if self < _SMALLEST_P else format_value(float(self))


def _number_text(value: float) -> str:
    """Write a number with three decimals, or a large one as a whole number: ``123,863``."""
    return f"{value:,.0f}" if abs(value) >= _WHOLE_FROM else format_value(float(value))


def _is_even(cell: MeanInterval, low: float, high: float) -> bool:
    """Whether the mean is in the middle of its interval, as with Student's t."""
    return abs((high - cell.mean) - (cell.mean - low)) <= 1e-9 * max(1.0, abs(cell.mean))


def cell_text(cell: object) -> str:
    """Write one cell for a reader.

    Args:
        cell: a mean with its interval, a p value, or anything else.

    Returns:
        ``0.731 ± 0.010`` for a mean, without the second part for a single seed. A bootstrap
        interval reaches further on one side, so both of its ends are written.
    """
    if isinstance(cell, PValue):
        return cell.text()
    if not isinstance(cell, MeanInterval):
        return format_value(cell)
    if cell.low is None or cell.high is None:
        return _number_text(cell.mean)
    if not _is_even(cell, cell.low, cell.high):
        ends = f"{_number_text(cell.low)} to {_number_text(cell.high)}"
        return f"{_number_text(cell.mean)} ({ends})"
    half = cell.high - cell.mean
    # The interval is written like the mean, so both have the same unit in the last digit.
    text = f"{half:,.0f}" if abs(cell.mean) >= _WHOLE_FROM else format_value(half)
    return f"{_number_text(cell.mean)} ± {text}"


def _numbers_of(name: str, cell: object) -> Row:
    """Spread one cell over the columns of the CSV."""
    if not isinstance(cell, MeanInterval):
        return {name: cell}
    return {name: cell.mean, f"{name} (95% low)": cell.low, f"{name} (95% high)": cell.high}


def for_reader(rows: Sequence[Row]) -> pd.DataFrame:
    """Build the table for the Markdown file.

    Args:
        rows: the table.

    Returns:
        The same rows and columns as text.
    """
    return pd.DataFrame([{name: cell_text(cell) for name, cell in row.items()} for row in rows])


def for_csv(rows: Sequence[Row]) -> pd.DataFrame:
    """Build the table for the CSV file.

    Args:
        rows: the table.

    Returns:
        The same rows; a mean is followed by the two ends of its interval, with every digit.
    """
    return pd.DataFrame(
        [
            {
                key: value
                for name, cell in row.items()
                for key, value in _numbers_of(name, cell).items()
            }
            for row in rows
        ]
    )
