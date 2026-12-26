"""Restrict records to the study window (plan chapter 05, stage 4).

Keeps rows whose ``period`` lies in ``data.window`` (both ends included, January 2024 to
December 2025 by default) and asserts one row per (station, medicine, month).
"""

from __future__ import annotations

import pandas as pd

# One row per (medicine, station, month) inside the window; also the output sort order.
KEY = ["medicine", "station_id", "period"]


class DuplicateCellError(ValueError):
    """Two rows share a (station, medicine, month) key inside the window."""


def months_between(start: str, end: str) -> list[str]:
    """List every ``YYYY-MM`` from ``start`` to ``end``, both included.

    Args:
        start: first month, for example "2024-01".
        end: last month, for example "2025-12".

    Returns:
        The months in order: "2024-11" to "2025-02" gives four months.
    """
    return [p.strftime("%Y-%m") for p in pd.period_range(start, end, freq="M")]


def _check_unique_keys(frame: pd.DataFrame) -> None:
    """Raise when two rows of ``frame`` share a ``KEY``.

    Raises:
        DuplicateCellError: naming how many rows clash and up to five of the clashing keys.
    """
    duplicated = frame.duplicated(KEY, keep=False)
    if duplicated.any():
        sample = frame.loc[duplicated, KEY].drop_duplicates().head(5).to_dict("records")
        raise DuplicateCellError(
            f"{int(duplicated.sum())} rows share a (medicine, station, month) key, e.g. {sample}"
        )


def apply_window(frame: pd.DataFrame, window: tuple[str, str]) -> pd.DataFrame:
    """Keep the rows inside the window, check their keys are unique and sort them by key.

    "YYYY-MM" text sorts in time order, so the window test is a plain string comparison.

    Args:
        frame: the relabelled table with ``period``.
        window: (first, last) month, both included (``data.window``).

    Returns:
        The rows inside the window, sorted by ``KEY``, with a fresh 0-based index.

    Raises:
        DuplicateCellError: when two rows inside the window share a key.
    """
    start, end = window
    inside = frame[(frame["period"] >= start) & (frame["period"] <= end)]
    _check_unique_keys(inside)
    return inside.sort_values(KEY).reset_index(drop=True)
