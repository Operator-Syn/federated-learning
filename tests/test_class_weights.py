"""Class weights on hand examples (plan chapter 08, T-TRN-01)."""

from __future__ import annotations

import numpy as np
import pytest

from ambagai.training.class_weights import balanced_weights, equal_weights


def labels(below: int, usual: int, surge: int) -> np.ndarray:
    """Labels with the given number of rows per level."""
    return np.repeat([0, 1, 2], [below, usual, surge])


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        # the example of plan 08: 200 / (3 x 10), 200 / (3 x 170), 200 / (3 x 20)
        ((10, 170, 20), [6.6667, 0.3922, 3.3333]),
        # no below-usual row: 10 / (2 x 8) and 10 / (2 x 2)
        ((0, 8, 2), [0.0, 0.625, 2.5]),
        # one level only: 5 / (1 x 5)
        ((0, 5, 0), [0.0, 1.0, 0.0]),
        # one row in all
        ((0, 0, 1), [0.0, 0.0, 1.0]),
    ],
)
def test_balanced_weights_by_hand(counts: tuple[int, int, int], expected: list[float]) -> None:
    """The formula over the levels that occur, and 0 for a missing one."""
    assert balanced_weights(labels(*counts)).tolist() == pytest.approx(expected, abs=5e-5)


def test_present_levels_share_the_weight_equally() -> None:
    """All rows together weigh n(s), and each level that occurs has the same part of it."""
    counts = (3, 100, 47)
    weights = balanced_weights(labels(*counts))
    assert (weights * counts).tolist() == pytest.approx([50, 50, 50])


def test_no_rows_give_no_weight_and_no_warning() -> None:
    """An empty station divides nothing by zero."""
    with np.errstate(all="raise"):
        assert balanced_weights(labels(0, 0, 0)).tolist() == [0, 0, 0]


def test_equal_weights_ignore_the_labels() -> None:
    """The ablation option gives every level 1."""
    assert equal_weights(labels(1, 9, 0)).tolist() == [1, 1, 1]
