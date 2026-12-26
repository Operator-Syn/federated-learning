"""Check that the notebook and ``ambagai data report`` describe the same data.

Each comparison returns a table with one row per count: what the notebook counted, what the report
says and whether they agree. :func:`require_agreement` is the only function that raises, so a cell
can show the table before the run stops on it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ambagai.data.checklog import FAIL
from ambagai.data.checks import window_counts

# Data report item -> key of ambagai.data.checks.window_counts.
SUMMARY_ITEMS = {
    "Medicines (workbooks)": "medicines",
    "Barangay health stations": "stations",
    "Month blocks": "window blocks",
    "Station-medicine-month records": "window cells",
    "Allocation positive": "allocation positive",
    "Allocation zero": "allocation zero",
    "Distributed numeric": "distributed numeric",
    "Distributed Out of Stock": "distributed Out of Stock",
    "Registered patients positive": "registered positive",
    "Registered patients blank": "blank or non-numeric registered",
}


class ReconciliationError(AssertionError):
    """The notebook's counts differ from the pipeline's."""


def failed_checks(log: pd.DataFrame) -> pd.DataFrame:
    """Return the cleaning-log rows whose check failed."""
    return log[log["status"] == FAIL]


def compare_summary(labelled: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """Compare record counts taken from ``labelled`` with the T-data-1 table."""
    reported = summary.set_index("item")["value"]
    absent = [item for item in SUMMARY_ITEMS if item not in reported.index]
    if absent:
        raise ReconciliationError(f"the data report has no row for {absent}")
    counts = window_counts(labelled)
    rows = [
        {"count": item, "notebook": counts[key], "data report": int(reported.loc[item])}
        for item, key in SUMMARY_ITEMS.items()
    ]
    return _with_agreement(pd.DataFrame(rows))


def compare_tables(ours: pd.DataFrame, reported: pd.DataFrame, key: str) -> pd.DataFrame:
    """Compare every numeric column of two tables that share the row key ``key``.

    Returns one row per column: how many cells were compared and how many differ. Floats are
    compared with a tolerance, because the report went through a CSV file.
    """
    left = ours.set_index(key)
    right = reported.set_index(key).reindex(left.index)
    numeric = [str(c) for c in left.columns if pd.api.types.is_numeric_dtype(left[c])]
    rows = []
    for column in numeric:
        mine = left[column].to_numpy(dtype="float64")
        theirs = right[column].to_numpy(dtype="float64")
        same = np.isclose(mine, theirs, equal_nan=True)
        rows.append({"column": column, "cells": len(same), "different": int((~same).sum())})
    table = pd.DataFrame(rows)
    return table.assign(agrees=table["different"] == 0)


def require_agreement(table: pd.DataFrame, what: str) -> None:
    """Raise :class:`ReconciliationError` when any row of a comparison disagrees."""
    wrong = table[~table["agrees"]]
    if len(wrong):
        raise ReconciliationError(
            f"{what}: {len(wrong)} count(s) differ from the pipeline. Rerun `ambagai data build` "
            f"and `ambagai data report`, then compare again:\n{wrong.to_string(index=False)}"
        )


def require_no_failed_checks(log: pd.DataFrame) -> None:
    """Raise :class:`ReconciliationError` when the pipeline's own checks did not all pass."""
    failed = failed_checks(log)
    if len(failed):
        names = "; ".join(failed["name"].astype(str))
        raise ReconciliationError(f"{len(failed)} pipeline check(s) failed: {names}")


def _with_agreement(table: pd.DataFrame) -> pd.DataFrame:
    """Add the ``agrees`` column to a notebook-versus-report table."""
    return table.assign(agrees=table["notebook"] == table["data report"])
