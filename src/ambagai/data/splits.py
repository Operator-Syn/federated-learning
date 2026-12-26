"""Split records by target month into history, train, validation and test (plan 05, stage 7).

Defaults (Ch3 3.3.3): history only January to December 2024, train January to August 2025,
validation September to October 2025, test November to December 2025. A month belongs to a split
by its own (target) month; history months are never targets, and the same splits serve every
approach and scenario.
"""

from __future__ import annotations

import pandas as pd

from ambagai.config.schema import SplitsConfig

HISTORY = "history"
TARGET_SPLITS = ("train", "val", "test")
SPLITS = (HISTORY, *TARGET_SPLITS)


def split_ranges(config: SplitsConfig) -> dict[str, tuple[str, str]]:
    """Map each split name to its (first month, last month), both ``YYYY-MM`` and inclusive.

    Args:
        config: the ``splits`` section.

    Returns:
        ``{"history": ..., "train": ..., "val": ..., "test": ...}`` in the order of :data:`SPLITS`.
    """
    return {
        HISTORY: config.history_only,
        "train": config.train,
        "val": config.val,
        "test": config.test,
    }


def assign_split(periods: pd.Series, config: SplitsConfig) -> pd.Series:
    """Return the split of each ``YYYY-MM`` period; missing outside every range.

    Args:
        periods: ``YYYY-MM`` strings.
        config: the ``splits`` section.

    Returns:
        A ``string`` Series on the same index, holding a name from :data:`SPLITS` or <NA>.
    """
    out = pd.Series(pd.NA, index=periods.index, dtype="string")
    for name, (start, end) in split_ranges(config).items():
        # Zero-padded "YYYY-MM" strings sort like dates, so a text comparison is a date range.
        # The config validator keeps the ranges apart, so no month matches two of them.
        out[(periods >= start) & (periods <= end)] = name
    return out


def is_target(frame: pd.DataFrame) -> pd.Series:
    """Mark the rows that are training or scoring targets: a label and a target split.

    Args:
        frame: labelled records with ``y`` and ``split`` columns.

    Returns:
        A boolean Series on the frame's index.
    """
    return frame["y"].notna() & frame["split"].isin(TARGET_SPLITS)
