"""Compute the demand-level labels (Eq 3.3 and 3.4; plan chapter 05, stage 5).

For station s, medicine m and month t, with X the configured label series:

    M(s, m, t) = median { X(s, m, t - k) : k = 1..L, X(s, m, t - k) > 0 }

Take the L = ``labels.lookback_months`` (12) months before t, keep the ones above zero and take
their middle value (the mean of the two middle values when the count is even).

    y = below usual   if 0 < X(t) < lower * M
    y = usual         if lower * M <= X(t) <= upper * M
    y = surge         if X(t) > upper * M
    y = no label      if X(t) = 0  or  N(t) < min_positive_history

With M = 20, lower = 0.7 and upper = 1.5 the cut-offs are 0.7 x 20 = 14 and 1.5 x 20 = 30, so 13
is below usual, 14 and 30 are usual and 31 is surge. N(t) is the number of positive months among
the L before t.

``label_reason`` says why a month has or lacks a label: ``labelled``, ``blank_current`` (X(t) is
blank), ``zero_excluded`` (X(t) is 0 and ``labels.zero_current`` is ``exclude``) or
``no_history`` (fewer than ``labels.min_positive_history`` positive months). The checks run in
that order. With ``zero_current: label`` a zero month with enough history is labelled below usual,
which is Eq 3.4 read literally (0 is under the lower cut-off).

The series is a registry option (``labels.series``): ``registered`` (patient count P, the default)
or ``allocation`` (A). Each is one small class below.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, cast

import numpy as np
import pandas as pd

from ambagai.config import registry as reg
from ambagai.config.schema import LabelsConfig

BELOW_USUAL, USUAL, SURGE = 0, 1, 2
CLASS_NAMES = ("below_usual", "usual", "surge")
REASONS = ("labelled", "blank_current", "zero_excluded", "no_history")


@dataclass(frozen=True)
class RegisteredSeries:
    """Label series X = registered patient count P (Ch3 3.3.2 default)."""

    name: ClassVar[str] = "registered"
    column: ClassVar[str] = "registered"


@dataclass(frozen=True)
class AllocationSeries:
    """Label series X = allocation A (switch-in alternative, Ch3 3.3.2)."""

    name: ClassVar[str] = "allocation"
    column: ClassVar[str] = "allocation"


def series_column(config: LabelsConfig) -> str:
    """The window column that holds the configured label series."""
    series = reg.LABEL_SERIES[config.series].resolve()
    return series.column


def classify(value: float, median: float, lower: float, upper: float) -> int:
    """Eq 3.4 for one month with a usable history (``value`` >= 0, ``median`` > 0)."""
    if value > upper * median:
        return SURGE
    if value < lower * median:
        return BELOW_USUAL
    return USUAL


def label_series(
    values: np.ndarray, config: LabelsConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Label one station-medicine series over consecutive months.

    Args:
        values: X per month in calendar order; NaN for a blank cell or a month with no record.
        config: the ``labels`` section.

    Returns:
        ``(y, reason_index, median, n_positive)`` per month; ``y`` is -1 where there is no label
        and ``reason_index`` points into :data:`REASONS`.
    """
    n = len(values)
    y = np.full(n, -1, dtype=np.int64)
    reason = np.zeros(n, dtype=np.int64)
    medians = np.full(n, np.nan)
    n_pos = np.zeros(n, dtype=np.int64)
    lookback = config.lookback_months
    for t in range(n):
        past = values[max(0, t - lookback) : t]
        positive = past[past > 0]  # NaN compares False, so blanks drop out
        n_pos[t] = len(positive)
        if len(positive):
            medians[t] = float(np.median(positive))
        current = values[t]
        if np.isnan(current):
            reason[t] = REASONS.index("blank_current")
        elif current == 0 and config.zero_current == "exclude":
            reason[t] = REASONS.index("zero_excluded")
        elif n_pos[t] < config.min_positive_history:
            reason[t] = REASONS.index("no_history")
        else:
            y[t] = classify(current, medians[t], config.lower_ratio, config.upper_ratio)
    return y, reason, medians, n_pos


def pivot_series(window: pd.DataFrame, column: str, months: list[str]) -> pd.DataFrame:
    """Wide table: one row per (medicine, station_id), one column per month (NaN if absent)."""
    wide = window.pivot(index=["medicine", "station_id"], columns="period", values=column)
    return wide.reindex(columns=months)


def compute_labels(window: pd.DataFrame, config: LabelsConfig, months: list[str]) -> pd.DataFrame:
    """Add ``x``, ``m12``, ``n_positive``, ``y`` (nullable) and ``label_reason`` to the window.

    ``months`` is every month of the study window in order, so that a month with no record (for
    example Aspirin 80 mg after September 2025) still counts as one of the 12 looked back on.
    """
    column = series_column(config)
    wide = pivot_series(window, column, months)
    parts = []
    matrix = wide.to_numpy(dtype="float64")
    for key, values in zip(wide.index, matrix, strict=True):
        medicine, station = cast(tuple[str, str], key)
        y, reason, medians, n_pos = label_series(values, config)
        parts.append(
            pd.DataFrame(
                {
                    "medicine": medicine,
                    "station_id": station,
                    "period": months,
                    "y_code": y,
                    "reason_code": reason,
                    "m12": medians,
                    "n_positive": n_pos,
                }
            )
        )
    labels = pd.concat(parts, ignore_index=True)
    out = window.merge(labels, on=["medicine", "station_id", "period"], how="left", validate="1:1")
    out["label_series"] = config.series
    out["x"] = out[column]
    out["y"] = out["y_code"].where(out["y_code"] >= 0).astype("Int64")
    out["label_reason"] = pd.Categorical(
        [REASONS[i] for i in out["reason_code"]], categories=list(REASONS)
    )
    return out.drop(columns=["y_code", "reason_code"])
