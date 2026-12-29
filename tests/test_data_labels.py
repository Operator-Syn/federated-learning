"""Demand labels, Eq 3.3 and 3.4 (T-DATA-08, T-DATA-09).

The rule under test (plan 05 section 4). The median of the positive months among the 12 before t:

    M(t) = median { X(t - k) : k = 1..12, X(t - k) > 0 }

and the level of month t:

    y = below usual   if 0 < X(t) < 0.7 * M
    y = usual         if 0.7 * M <= X(t) <= 1.5 * M
    y = surge         if X(t) > 1.5 * M
    y = no label      if X(t) = 0  or  N(t) < 6

With M = 20 the cut-offs are 0.7 x 20 = 14 and 1.5 x 20 = 30, so 13 is below usual, 14 to 30 is
usual and 31 is surge. N(t) counts the positive months among the 12 before t.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from ambagai.config.schema import LabelsConfig
from ambagai.data.labels import (
    BELOW_USUAL,
    REASONS,
    SURGE,
    USUAL,
    classify,
    compute_labels,
    label_series,
    series_column,
)
from ambagai.data.window import months_between

NAN = float("nan")


def last(values: list[float], **config: Any) -> tuple[int, str, float, int]:
    """Label of the last month of ``values``.

    Runs ``label_series`` on a hand series and keeps only its last month, which is the month the
    hand series is built around.

    Args:
        values: X per month in calendar order; NaN for a blank month.
        **config: ``LabelsConfig`` fields to override, such as ``min_positive_history``.

    Returns:
        ``(y, reason, median, n_positive)`` for the last month; ``y`` is -1 without a label and
        ``reason`` is the name from ``REASONS``.
    """
    y, reason, median, n_pos = label_series(np.array(values, dtype=float), LabelsConfig(**config))
    return int(y[-1]), REASONS[reason[-1]], float(median[-1]), int(n_pos[-1])


@pytest.mark.parametrize(
    ("current", "expected"),
    [(13, BELOW_USUAL), (14, USUAL), (20, USUAL), (30, USUAL), (31, SURGE)],
)
def test_each_class_and_both_boundaries(current: float, expected: int) -> None:
    """Each class is reached and values exactly on the cut-offs are usual (Eq 3.4, T-DATA-09).

    The history is twelve months of 20, so all 12 are positive and M = 20.
    """
    # twelve months of 20 give M = 20, so the cut-offs are 14 and 30 (both usual)
    assert last([20.0] * 12 + [current]) == (expected, "labelled", 20.0, 12)


def test_boundaries_by_classify() -> None:
    """``classify`` puts 0.7 M and 1.5 M in usual and the next float above 1.5 M in surge.

    Eq 3.4 uses "<=" on both sides of usual, so with M = 20 the values 0.7 x 20 = 14 and
    1.5 x 20 = 30 are usual. The smallest float above 30 shows the upper cut-off is inclusive
    and nothing more (T-DATA-09).
    """
    assert classify(0.7 * 20, 20, 0.7, 1.5) == USUAL
    assert classify(1.5 * 20, 20, 0.7, 1.5) == USUAL
    assert classify(np.nextafter(30.0, 31.0), 20, 0.7, 1.5) == SURGE


def test_even_count_median_averages_the_two_middle_values() -> None:
    """With an even number of positive months, M is the mean of the two middle values (Eq 3.3).

    The zeros in the history are not positive months, so they drop out of the median and of N.
    """
    # positive history 10, 20, 30, 40 (zeros dropped) -> M = (20 + 30) / 2 = 25; min history 4
    y, reason, median, n_pos = last([0, 10, 0, 20, 30, 0, 40, 26], min_positive_history=4)
    assert (median, n_pos, reason, y) == (25.0, 4, "labelled", USUAL)


def test_only_the_previous_12_months_count() -> None:
    """Only the 12 months before t enter the median; an older month drops out (Eq 3.3).

    If month 0 still counted, M would be pulled up and 16 would not be a surge. Without it,
    M = 10 and the upper cut-off is 1.5 x 10 = 15, so 16 is a surge.
    """
    # month 0 is 1000 and falls out of the window for month 13; months 1..12 are 10
    y, reason, median, n_pos = last([1000.0] + [10.0] * 12 + [16.0])
    assert (median, n_pos, y) == (10.0, 12, SURGE)


def test_fewer_than_six_positive_months_gives_no_label() -> None:
    """A month needs 6 positive months among the previous 12, or the configured minimum.

    Plan 05 section 4 (``labels.min_positive_history = 6``, T-DATA-08) and the no-history case of
    T-DATA-09. Each list's last month is the one labelled, so a list of n values has n - 1
    months of history.
    """
    assert last([5, 5, 5, 5, 5, 5])[1] == "no_history"  # five months before the last
    assert last([5, 5, 5, 5, 5, 5, 5])[1] == "labelled"  # six months before the last
    assert last([5, 5, 5], min_positive_history=1)[1] == "labelled"
    assert last([7.0])[1] == "no_history"  # no history at all


def test_zero_and_blank_months() -> None:
    """Zero and blank current months get the right reason under both ``zero_current`` options.

    Plan 05 section 4 (T-DATA-08): a zero month is not supplied and is excluded by default; with
    ``zero_current="label"`` it is labelled below usual, which is Eq 3.4 read literally (0 is under
    0.7 x 20 = 14). A blank month is never labelled under either option.
    """
    assert last([20.0] * 12 + [0.0])[1] == "zero_excluded"
    assert last([20.0] * 12 + [0.0], zero_current="label")[:2] == (BELOW_USUAL, "labelled")
    assert last([20.0] * 12 + [NAN])[1] == "blank_current"
    assert last([20.0] * 12 + [NAN], zero_current="label")[1] == "blank_current"
    # blank months in the history are not positive months: 7 blanks and 5 twenties give N = 5
    assert last([NAN] * 7 + [20.0] * 5 + [20.0])[1] == "no_history"


def test_ratio_variants_move_the_surge_cut_off() -> None:
    """The ``upper_ratio`` sensitivity variants move the surge cut-off (plan 05 section 4).

    With M = 20: at 1.3 the cut-off is 1.3 x 20 = 26, so 27 is a surge; at 2.0 it is
    2.0 x 20 = 40, so 35 is usual.
    """
    assert last([20.0] * 12 + [27.0], upper_ratio=1.3)[0] == SURGE
    assert last([20.0] * 12 + [35.0], upper_ratio=2.0)[0] == USUAL


def window_frame(registered: list[float], allocation: list[float]) -> pd.DataFrame:
    """Build a one-station, one-medicine window table that starts in January 2024.

    Args:
        registered: Registered patient count per month, from 2024-01 on.
        allocation: Allocation per month; must have the same length as ``registered``.

    Returns:
        A table with ``medicine``, ``station_id``, ``period``, ``registered`` and ``allocation``,
        one row per month.
    """
    months = months_between("2024-01", "2025-12")[: len(registered)]
    return pd.DataFrame(
        {
            "medicine": "M",
            "station_id": "BHS01",
            "period": months,
            "registered": registered,
            "allocation": allocation,
        }
    )


def test_series_switch_reads_the_configured_column() -> None:
    """``labels.series`` picks the column labels are computed on (Ch3 3.3.2, T-DATA-08).

    The last month's registered count jumps to 40 against M = 10 (40 > 1.5 x 10 = 15, a surge)
    while allocation stays at 10 (usual), so the two series give different labels. The first
    month has no history, and its ``y`` is the nullable missing value, not -1.
    """
    assert series_column(LabelsConfig()) == "registered"
    assert series_column(LabelsConfig(series="allocation")) == "allocation"
    frame = window_frame([10.0] * 12 + [40.0], [10.0] * 13)
    months = months_between("2024-01", "2025-12")
    registered = compute_labels(frame, LabelsConfig(), months)
    allocation = compute_labels(frame, LabelsConfig(series="allocation"), months)
    assert registered["y"].iloc[-1] == SURGE and allocation["y"].iloc[-1] == USUAL
    assert registered["label_reason"].iloc[0] == "no_history"
    assert registered["y"].iloc[0] is pd.NA


def test_a_missing_month_still_counts_as_one_of_the_12() -> None:
    """A month with no record still takes one of the 12 history slots (Eq 3.3, T-DATA-08).

    Thirteen months 2024-01 to 2025-01 with the 2024-06 row dropped: for 2025-01 the 12 months
    looked back on are 2024-01 to 2024-12, and with 2024-06 missing only 11 are positive. The
    output keeps one row per input row (12), so no row is made up for the missing month.
    """
    months = months_between("2024-01", "2025-12")
    frame = window_frame([10.0] * 13, [1.0] * 13).drop(index=5)  # no record for 2024-06
    out = compute_labels(frame, LabelsConfig(), months)
    assert len(out) == 12
    assert out["n_positive"].iloc[-1] == 11


def test_zero_months_are_excluded_and_counted() -> None:
    """Zero months are reported as ``zero_excluded`` with no label (plan 05 section 4, T-DATA-08).

    The series holds three zero months (months 8, 10 and 12); each gets the reason and a missing
    ``y``, so they can be counted per split later.
    """
    months = months_between("2024-01", "2025-12")
    frame = window_frame([10.0] * 8 + [0.0, 10.0, 0.0, 10.0, 0.0], [1.0] * 13)
    out = compute_labels(frame, LabelsConfig(), months)
    counts = out["label_reason"].value_counts()
    assert counts["zero_excluded"] == 3
    assert out.loc[out["label_reason"] == "zero_excluded", "y"].isna().all()
