"""Construct the study's surge label from the partner's allocation series.

The partner data records no surge event, so the label is a variable this study defines and
must defend. The definition was fixed before any model was trained: a station-month is a
surge when the quantity allocated to that station for that medicine is at least ``k`` times
the median of that same series' previous ``window`` positive months, and at least
``min_units`` in absolute terms. Both conditions are needed — the ratio alone would call a
move from one unit to two a surge, and almost half the series in this data sit at one or two
units in a typical month.

Two rules follow from the definition and are enforced here rather than left to callers:

* Only months strictly before the label month enter the baseline, so the label cannot see
  its own month. Leakage in this construction would inflate every downstream metric.
* A month with no usable baseline is left unlabelled rather than imputed as a non-surge.
  The usual cause is a station that was not supplied for long enough to establish a
  typical quantity, and calling that "no surge" would invent an observation.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd

# Pre-registered defaults. Changing them is a new decision, not a tuning step, because the
# sensitivity sweep is reported against these values.
DEFAULT_K = 1.25
DEFAULT_WINDOW = 6
DEFAULT_MIN_HISTORY = 4
DEFAULT_MIN_UNITS = 5.0


def add_surge_label(
    frame: pd.DataFrame,
    *,
    k: float = DEFAULT_K,
    window: int = DEFAULT_WINDOW,
    min_history: int = DEFAULT_MIN_HISTORY,
    min_units: float = DEFAULT_MIN_UNITS,
) -> pd.DataFrame:
    """Add a ``surge`` column and the trailing baseline that produced it.

    Each station-medicine series is processed independently and in period order. A row is
    eligible when its allocation is strictly positive, because a station that was not
    allocated the item at all that month carries no supply information rather than a zero.

    Args:
        frame: tidy station-month table from :func:`ambagai_eda.data.lrd.load_lrd`.
        k: multiple of the trailing median that counts as a surge.
        window: number of prior eligible months forming the baseline.
        min_history: eligible months required before a label can be produced.
        min_units: smallest allocation, in units, that can be labelled a surge.

    Returns:
        A copy of ``frame`` with ``surge`` (1.0, 0.0 or NaN), ``baseline`` (the trailing
        median used, or NaN) and ``eligible`` (bool) added.

    Raises:
        ValueError: when a required column is missing, or a parameter is out of range.
    """
    required = {"medicine", "station", "period", "allocation"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"frame is missing columns: {sorted(missing)}")
    if k <= 1.0:
        raise ValueError("k must be greater than 1, otherwise every month is a surge")
    if window < 1 or min_history < 1:
        raise ValueError("window and min_history must be at least 1")

    out = frame.sort_values(["medicine", "station", "period"]).copy()
    out["eligible"] = out["allocation"].fillna(0.0) > 0
    out["surge"] = np.nan
    out["baseline"] = np.nan

    # 1. Walk each series in time order. The history list holds only the eligible
    #    allocations seen so far, which is what makes the baseline causal: the current
    #    month is appended after its own label is computed, never before.
    for _, group in out.groupby(["medicine", "station"], sort=False):
        positions = group.index.to_numpy()
        history: list[float] = []
        for position in positions:
            allocation = cast(float, out.at[position, "allocation"])
            eligible = bool(out.at[position, "eligible"])

            # 2. Label the month using history drawn only from earlier months.
            if eligible and len(history) >= min_history:
                baseline = float(np.median(history[-window:]))
                out.at[position, "baseline"] = baseline
                if baseline > 0:
                    is_surge = allocation >= k * baseline and allocation >= min_units
                    out.at[position, "surge"] = 1.0 if is_surge else 0.0

            # 3. Only now does this month join the history, so it can inform later rows.
            if eligible:
                history.append(float(allocation))

    return out


def label_summary(labelled: pd.DataFrame) -> pd.DataFrame:
    """Summarise the label by station.

    The evaluation gives each station a balanced accuracy only when its held-out window
    holds both classes, so a station with no positive month anywhere cannot be scored. That
    count is a property of the label, not of any model, and belongs in the EDA rather than
    in the results.

    Args:
        labelled: output of :func:`add_surge_label`.

    Returns:
        One row per station with ``labelled_months``, ``positives``, ``negatives`` and
        ``prevalence``, sorted by station name.
    """
    scored = labelled.dropna(subset=["surge"])
    summary = (
        scored.groupby("station")["surge"]
        .agg(labelled_months="size", positives="sum")
        .reset_index()
    )
    summary["positives"] = summary["positives"].astype(int)
    summary["negatives"] = summary["labelled_months"] - summary["positives"]
    summary["prevalence"] = summary["positives"] / summary["labelled_months"]
    return summary.sort_values("station").reset_index(drop=True)
