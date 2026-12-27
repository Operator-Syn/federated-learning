"""Balanced accuracy and recalls on hand examples and against scikit-learn."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics import confusion_matrix as sklearn_confusion

from ambagai.metrics.balanced_accuracy import (
    MetricError,
    balanced_accuracy,
    class_recalls,
    confusion_matrix,
    missing_levels,
)

# 2 below usual (1 right), 10 usual (9 right), 10 surge (4 right)
LABELS = np.repeat([0, 1, 2], [2, 10, 10])
PREDICTIONS = np.repeat([0, 1, 1, 2, 2, 1], [1, 1, 9, 1, 4, 6])


def test_hand_example_of_the_plan() -> None:
    """Recalls 1/2, 9/10 and 4/10 average to (0.50 + 0.90 + 0.40) / 3 = 0.60."""
    assert class_recalls(LABELS, PREDICTIONS).tolist() == pytest.approx([0.5, 0.9, 0.4])
    assert balanced_accuracy(LABELS, PREDICTIONS) == pytest.approx(0.6)


def test_matches_scikit_learn_on_random_records() -> None:
    """Twenty random sets give scikit-learn's number."""
    rng = np.random.default_rng(0)
    for _ in range(20):
        labels = np.concatenate([[0, 1, 2], rng.integers(0, 3, 50)])
        predictions = rng.integers(0, 3, 53)
        expected = balanced_accuracy_score(labels, predictions)
        assert balanced_accuracy(labels, predictions) == pytest.approx(expected)
        counts = sklearn_confusion(labels, predictions, labels=[0, 1, 2])
        assert confusion_matrix(labels, predictions).tolist() == counts.tolist()


def test_the_counts_behind_the_recalls() -> None:
    """Rows are the true levels: 1 of 2, 9 of 10 and 4 of 10 are on the diagonal."""
    assert confusion_matrix(LABELS, PREDICTIONS).tolist() == [[1, 1, 0], [0, 9, 1], [0, 6, 4]]
    nothing = np.array([], dtype=int)
    assert confusion_matrix(nothing, nothing).tolist() == [[0, 0, 0]] * 3
    with pytest.raises(MetricError, match="one prediction per label"):
        confusion_matrix(LABELS, PREDICTIONS[1:])


def test_a_missing_level_stops_unless_the_caller_expects_it() -> None:
    """Without below usual: Eq 3.18 refuses; the station rule gives (0.9 + 0.4) / 2 = 0.65."""
    labels, predictions = LABELS[2:], PREDICTIONS[2:]
    with pytest.raises(MetricError, match="no record is truly below_usual"):
        balanced_accuracy(labels, predictions)
    assert balanced_accuracy(labels, predictions, present_only=True) == pytest.approx(0.65)
    assert missing_levels(labels) == ["below_usual"]
    assert missing_levels(LABELS) == []
    assert np.isnan(class_recalls(labels, predictions)).tolist() == [True, False, False]


@pytest.mark.parametrize(
    ("labels", "predictions", "message"),
    [
        ([], [], "no records"),
        ([0, 1, 2], [0, 1], "one prediction per label"),
        ([0, 1, 3], [0, 1, 2], "labels must be"),
        ([0, 1, 2], [0, 1, 7], "predictions must be"),
    ],
)
def test_unusable_input_is_named(labels: list[int], predictions: list[int], message: str) -> None:
    """Nothing to score, another length and unknown codes each have their own message."""
    with pytest.raises(MetricError, match=message):
        balanced_accuracy(np.array(labels), np.array(predictions), present_only=True)
