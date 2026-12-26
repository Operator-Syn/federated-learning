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

# Index of the "labelled" reason; a month keeps it only when it gets a class.
_LABELLED = REASONS.index("labelled")
# Code stored in the integer label array for a month without a label (it becomes <NA> later).
_NO_LABEL = -1
# Keys that identify one station-medicine-month in the window and in the label table.
_KEYS = ["medicine", "station_id", "period"]


@dataclass(frozen=True)
class RegisteredSeries:
    """Label series X = registered patient count P (Ch3 3.3.2 default).

    Attributes:
        name: registry name used in ``labels.series``.
        column: window column that holds the series.
    """

    name: ClassVar[str] = "registered"
    column: ClassVar[str] = "registered"


@dataclass(frozen=True)
class AllocationSeries:
    """Label series X = allocation A (switch-in alternative, Ch3 3.3.2).

    Attributes:
        name: registry name used in ``labels.series``.
        column: window column that holds the series.
    """

    name: ClassVar[str] = "allocation"
    column: ClassVar[str] = "allocation"


def series_column(config: LabelsConfig) -> str:
    """Return the window column that holds the configured label series.

    Args:
        config: the ``labels`` section; ``config.series`` names a ``LABEL_SERIES`` registry entry.

    Returns:
        The column name, ``registered`` or ``allocation``.
    """
    # The registry maps the config string to one of the series classes above (AGENTS.md:
    # options are picked by registry entry, never by branching on the name here).
    series = reg.LABEL_SERIES[config.series].resolve()
    return series.column


def classify(value: float, median: float, lower: float, upper: float) -> int:
    """Apply Eq 3.4 to one month with a usable history (``value`` >= 0, ``median`` > 0).

    The two cut-offs are:

        low  = lower * median
        high = upper * median

    With median = 20, lower = 0.7 and upper = 1.5: low = 0.7 x 20 = 14 and high = 1.5 x 20 = 30,
    so 13 is below usual, 14 to 30 (both ends included) is usual and 31 is surge.

    Args:
        value: X(t), the current month's value.
        median: M, the median of the positive months before t.
        lower: ``labels.lower_ratio``.
        upper: ``labels.upper_ratio``.

    Returns:
        ``BELOW_USUAL``, ``USUAL`` or ``SURGE``.
    """
    if value > upper * median:
        return SURGE
    if value < lower * median:
        return BELOW_USUAL
    # Both cut-offs themselves count as usual (Eq 3.4 uses <= on each side).
    return USUAL


def _positive_history(values: np.ndarray, t: int, lookback: int) -> np.ndarray:
    """Return the positive values among the ``lookback`` months before month ``t``.

    Args:
        values: X per month in calendar order, NaN where blank or absent.
        t: index of the current month.
        lookback: ``labels.lookback_months`` (L in Eq 3.3).

    Returns:
        The values X(t - k) > 0 for k = 1..L that exist (early months have fewer before them).
    """
    # The slice stops before t, so the current month never enters its own history.
    past = values[max(0, t - lookback) : t]
    return past[past > 0]  # NaN compares False, so blanks drop out


def _history_stats(values: np.ndarray, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute M (Eq 3.3) and N, the count of positive months, for every month of one series.

    For each month t:

        M(t) = median { X(t - k) : k = 1..L, X(t - k) > 0 }
        N(t) = number of k in 1..L with X(t - k) > 0

    With L = 12 and positive months 10, 20, 30, 40 before t (the rest zero or blank): N = 4 and
    M = (20 + 30) / 2 = 25, the mean of the two middle values because the count is even.

    Args:
        values: X per month in calendar order, NaN where blank or absent.
        lookback: ``labels.lookback_months``.

    Returns:
        ``(medians, n_positive)``; a month with no positive history has median NaN and count 0.
    """
    n = len(values)
    medians = np.full(n, np.nan)
    n_pos = np.zeros(n, dtype=np.int64)
    for t in range(n):
        positive = _positive_history(values, t, lookback)
        n_pos[t] = len(positive)
        if len(positive):
            medians[t] = float(np.median(positive))
    return medians, n_pos


def _no_label_reason(current: float, n_positive: int, config: LabelsConfig) -> int:
    """Return why a month gets no label, or the ``labelled`` index when it gets one.

    The rules are checked in the order of :data:`REASONS` (plan 05, section 4 "Rules"): a blank
    current value first, then a zero current value when ``labels.zero_current`` is ``exclude``,
    then a history with fewer than ``labels.min_positive_history`` positive months.

    Args:
        current: X(t), NaN when blank or absent.
        n_positive: N(t), positive months among the previous L.
        config: the ``labels`` section.

    Returns:
        An index into :data:`REASONS`.
    """
    if np.isnan(current):
        return REASONS.index("blank_current")
    if current == 0 and config.zero_current == "exclude":
        return REASONS.index("zero_excluded")
    if n_positive < config.min_positive_history:
        return REASONS.index("no_history")
    return _LABELLED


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
    medians, n_pos = _history_stats(values, config.lookback_months)
    y = np.full(len(values), _NO_LABEL, dtype=np.int64)
    reason = np.zeros(len(values), dtype=np.int64)
    for t, current in enumerate(values):
        reason[t] = _no_label_reason(current, int(n_pos[t]), config)
        # Only a month that passes every rule gets a class from Eq 3.4.
        if reason[t] == _LABELLED:
            y[t] = classify(current, medians[t], config.lower_ratio, config.upper_ratio)
    return y, reason, medians, n_pos


def pivot_series(window: pd.DataFrame, column: str, months: list[str]) -> pd.DataFrame:
    """Reshape one window column to one row per (medicine, station_id), one column per month.

    Args:
        window: the windowed records, one row per (medicine, station_id, period).
        column: the column to spread over the months.
        months: every ``YYYY-MM`` of the study window, in order.

    Returns:
        The wide table; a month with no record for a pair is NaN.
    """
    wide = window.pivot(index=["medicine", "station_id"], columns="period", values=column)
    # Reindexing adds the months a pair has no record for, so every row has the full calendar.
    return wide.reindex(columns=months)


def _series_labels(
    medicine: str, station: str, values: np.ndarray, months: list[str], config: LabelsConfig
) -> pd.DataFrame:
    """Label one station-medicine series and return it as a long table.

    Args:
        medicine: medicine of the series.
        station: ``station_id`` of the series.
        values: X per month in the order of ``months``.
        months: every month of the study window.
        config: the ``labels`` section.

    Returns:
        One row per month with the keys, ``y_code``, ``reason_code``, ``m12`` and ``n_positive``.
    """
    y, reason, medians, n_pos = label_series(values, config)
    return pd.DataFrame(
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


def _label_table(wide: pd.DataFrame, months: list[str], config: LabelsConfig) -> pd.DataFrame:
    """Label every row of the wide table and stack the results.

    Args:
        wide: output of :func:`pivot_series`.
        months: every month of the study window (the columns of ``wide``).
        config: the ``labels`` section.

    Returns:
        The per-series tables of :func:`_series_labels`, concatenated in the order of ``wide``.
    """
    matrix = wide.to_numpy(dtype="float64")
    parts = []
    for key, values in zip(wide.index, matrix, strict=True):
        medicine, station = cast(tuple[str, str], key)
        parts.append(_series_labels(medicine, station, values, months, config))
    return pd.concat(parts, ignore_index=True)


def _attach_labels(
    window: pd.DataFrame, labels: pd.DataFrame, column: str, config: LabelsConfig
) -> pd.DataFrame:
    """Join the label table onto the window and turn the integer codes into readable columns.

    Args:
        window: the windowed records.
        labels: output of :func:`_label_table`.
        column: the window column used as the label series.
        config: the ``labels`` section.

    Returns:
        The window rows in their own order with ``m12``, ``n_positive``, ``label_series``, ``x``,
        ``y`` (nullable Int64) and ``label_reason`` (categorical over :data:`REASONS`) added.
    """
    # A left join keeps only months that have a record; the extra calendar months added by the
    # pivot served as history and drop out here. "1:1" guards against duplicate keys.
    out = window.merge(labels, on=_KEYS, how="left", validate="1:1")
    out["label_series"] = config.series
    out["x"] = out[column]
    # -1 marks "no label"; it becomes <NA> in a nullable integer column.
    out["y"] = out["y_code"].where(out["y_code"] >= 0).astype("Int64")
    out["label_reason"] = pd.Categorical(
        [REASONS[i] for i in out["reason_code"]], categories=list(REASONS)
    )
    return out.drop(columns=["y_code", "reason_code"])


def compute_labels(window: pd.DataFrame, config: LabelsConfig, months: list[str]) -> pd.DataFrame:
    """Add ``x``, ``m12``, ``n_positive``, ``y`` (nullable) and ``label_reason`` to the window.

    ``months`` is every month of the study window in order, so that a month with no record (for
    example Aspirin 80 mg after September 2025) still counts as one of the 12 looked back on.

    Args:
        window: the windowed records, one row per (medicine, station_id, period).
        config: the ``labels`` section.
        months: every ``YYYY-MM`` of the study window, in order.

    Returns:
        The window with ``label_series``, ``x``, ``m12``, ``n_positive``, ``y`` and
        ``label_reason`` added (see :func:`_attach_labels`).
    """
    column = series_column(config)
    wide = pivot_series(window, column, months)
    labels = _label_table(wide, months, config)
    return _attach_labels(window, labels, column, config)
