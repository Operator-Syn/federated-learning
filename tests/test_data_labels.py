"""Demand labels, Eq 3.3 and 3.4 (T-DATA-08, T-DATA-09)."""

from __future__ import annotations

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


def last(values: list[float], **config: object) -> tuple[int, str, float, int]:
    """Label of the last month of ``values``."""
    y, reason, median, n_pos = label_series(np.array(values, dtype=float), LabelsConfig(**config))
    return int(y[-1]), REASONS[reason[-1]], float(median[-1]), int(n_pos[-1])


@pytest.mark.parametrize(
    ("current", "expected"),
    [(13, BELOW_USUAL), (14, USUAL), (20, USUAL), (30, USUAL), (31, SURGE)],
)
def test_each_class_and_both_boundaries(current: float, expected: int) -> None:
    # twelve months of 20 give M = 20, so the cut-offs are 14 and 30 (both usual)
    assert last([20.0] * 12 + [current]) == (expected, "labelled", 20.0, 12)


def test_boundaries_by_classify() -> None:
    assert classify(0.7 * 20, 20, 0.7, 1.5) == USUAL
    assert classify(1.5 * 20, 20, 0.7, 1.5) == USUAL
    assert classify(np.nextafter(30.0, 31.0), 20, 0.7, 1.5) == SURGE


def test_even_count_median_averages_the_two_middle_values() -> None:
    # positive history 10, 20, 30, 40 (zeros dropped) -> M = 25; min history 4
    y, reason, median, n_pos = last([0, 10, 0, 20, 30, 0, 40, 26], min_positive_history=4)
    assert (median, n_pos, reason, y) == (25.0, 4, "labelled", USUAL)


def test_only_the_previous_12_months_count() -> None:
    # month 0 is 1000 and falls out of the window for month 13; months 1..12 are 10
    y, reason, median, n_pos = last([1000.0] + [10.0] * 12 + [16.0])
    assert (median, n_pos, y) == (10.0, 12, SURGE)


def test_fewer_than_six_positive_months_gives_no_label() -> None:
    assert last([5, 5, 5, 5, 5, 5])[1] == "no_history"  # five months before the last
    assert last([5, 5, 5, 5, 5, 5, 5])[1] == "labelled"  # six months before the last
    assert last([5, 5, 5], min_positive_history=1)[1] == "labelled"
    assert last([7.0])[1] == "no_history"  # no history at all


def test_zero_and_blank_months() -> None:
    assert last([20.0] * 12 + [0.0])[1] == "zero_excluded"
    assert last([20.0] * 12 + [0.0], zero_current="label")[:2] == (BELOW_USUAL, "labelled")
    assert last([20.0] * 12 + [NAN])[1] == "blank_current"
    assert last([20.0] * 12 + [NAN], zero_current="label")[1] == "blank_current"
    # blank months in the history are not positive months
    assert last([NAN] * 7 + [20.0] * 5 + [20.0])[1] == "no_history"


def test_ratio_variants_move_the_surge_cut_off() -> None:
    assert last([20.0] * 12 + [27.0], upper_ratio=1.3)[0] == SURGE
    assert last([20.0] * 12 + [35.0], upper_ratio=2.0)[0] == USUAL


def window_frame(registered: list[float], allocation: list[float]) -> pd.DataFrame:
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
    months = months_between("2024-01", "2025-12")
    frame = window_frame([10.0] * 13, [1.0] * 13).drop(index=5)  # no record for 2024-06
    out = compute_labels(frame, LabelsConfig(), months)
    assert len(out) == 12
    assert out["n_positive"].iloc[-1] == 11


def test_zero_months_are_excluded_and_counted() -> None:
    months = months_between("2024-01", "2025-12")
    frame = window_frame([10.0] * 8 + [0.0, 10.0, 0.0, 10.0, 0.0], [1.0] * 13)
    out = compute_labels(frame, LabelsConfig(), months)
    counts = out["label_reason"].value_counts()
    assert counts["zero_excluded"] == 3
    assert out.loc[out["label_reason"] == "zero_excluded", "y"].isna().all()
