"""Restrict records to the study window (plan chapter 05, stage 4).

Keeps rows whose ``period`` lies in ``data.window`` (both ends included, January 2024 to
December 2025 by default) and asserts one row per (station, medicine, month).
"""

from __future__ import annotations

import pandas as pd

KEY = ["medicine", "station_id", "period"]


class DuplicateCellError(ValueError):
    """Two rows share a (station, medicine, month) key inside the window."""


def months_between(start: str, end: str) -> list[str]:
    """Every ``YYYY-MM`` from ``start`` to ``end`` inclusive."""
    return [p.strftime("%Y-%m") for p in pd.period_range(start, end, freq="M")]


def apply_window(frame: pd.DataFrame, window: tuple[str, str]) -> pd.DataFrame:
    """Rows inside the window, sorted by key, with a unique-key assertion."""
    start, end = window
    inside = frame[(frame["period"] >= start) & (frame["period"] <= end)]
    duplicated = inside.duplicated(KEY, keep=False)
    if duplicated.any():
        sample = inside.loc[duplicated, KEY].drop_duplicates().head(5).to_dict("records")
        raise DuplicateCellError(
            f"{int(duplicated.sum())} rows share a (medicine, station, month) key, e.g. {sample}"
        )
    return inside.sort_values(KEY).reset_index(drop=True)
