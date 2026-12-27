"""Recall per demand level and balanced accuracy (Ch3 3.5.2, Eq 3.18).

Two rules exist, and they differ when a level never occurs in the records:

* **Overall** (Eq 3.18): the average of all three recalls. It needs every level, so by default
  :func:`balanced_accuracy` stops when one is missing. Pooled validation and test records can
  then never turn into a two-level average unnoticed.
* **One station** (Ch3 3.5.2): the average over the levels that occur at the station. Ask for it
  with ``present_only=True``, and use :func:`missing_levels` to flag the station.

:func:`confusion_matrix` keeps the counts behind the recalls, so it can be seen which level a missed
surge was taken for. The summaries over stations and tiers are in
:mod:`ambagai.metrics.station_scores`. This module needs NumPy only.
"""

from __future__ import annotations

import numpy as np

from ambagai.data.labels import CLASS_NAMES

N_CLASSES = len(CLASS_NAMES)


class MetricError(ValueError):
    """The labels and predictions cannot be scored."""


def _check_codes(name: str, codes: np.ndarray) -> None:
    """Check that an array holds level codes only.

    Args:
        name: What the array is, for the message.
        codes: The array.

    Raises:
        MetricError: when a value is not 0, 1 or 2.
    """
    if not np.all(np.isin(codes, range(N_CLASSES))):
        raise MetricError(f"{name} must be level codes 0 to {N_CLASSES - 1}")


def _check_pair(labels: np.ndarray, predictions: np.ndarray) -> None:
    """Check that there is one prediction per label and that both hold level codes.

    Args:
        labels: True levels.
        predictions: Predicted levels.

    Raises:
        MetricError: when there is nothing to score, the shapes differ or a code is unknown.
    """
    if labels.ndim != 1 or labels.shape != predictions.shape:
        raise MetricError(
            f"need one prediction per label, got {predictions.shape} for {labels.shape}"
        )
    if labels.size == 0:
        raise MetricError("there are no records to score")
    _check_codes("labels", labels)
    _check_codes("predictions", predictions)


def class_recalls(labels: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    """Return the recall of every level.

        recall(c) = correctly predicted months of level c / all months that truly are level c

    With 10 surge months of which 4 are predicted as surge, the recall is 4 / 10 = 0.40.

    Args:
        labels: True level codes.
        predictions: Predicted level codes, in the same order.

    Returns:
        Three recalls, in the order of ``CLASS_NAMES``; NaN for a level that never occurs.

    Raises:
        MetricError: when the arrays cannot be scored.
    """
    _check_pair(labels, predictions)
    recalls = np.full(N_CLASSES, np.nan)
    for level in range(N_CLASSES):
        truly = labels == level
        if truly.any():
            recalls[level] = np.mean(predictions[truly] == level)
    return recalls


def confusion_matrix(labels: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    """Count how often each true level was predicted as each level.

    The row is the true level and the column the predicted one. The recall of a level is its number
    on the diagonal divided by the sum of its row: a surge row of 18, 32 and 223 means that 223 of
    18 + 32 + 223 = 273 surge months were found, a recall of 223 / 273 = 0.817.

    Args:
        labels: True level codes, possibly none.
        predictions: Predicted level codes, in the same order.

    Returns:
        Whole numbers of shape (3, 3), all 0 without records.

    Raises:
        MetricError: when the arrays do not belong together or hold another code.
    """
    counts = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    if np.size(labels) == np.size(predictions) == 0:
        return counts
    _check_pair(labels, predictions)
    np.add.at(counts, (labels, predictions), 1)
    return counts


def missing_levels(labels: np.ndarray) -> list[str]:
    """Name the levels that never occur, for flagging a station (Ch3 3.5.2).

    Args:
        labels: True level codes.

    Returns:
        The names, empty when all three levels occur.
    """
    return [name for level, name in enumerate(CLASS_NAMES) if not np.any(labels == level)]


def balanced_accuracy(
    labels: np.ndarray, predictions: np.ndarray, *, present_only: bool = False
) -> float:
    """Return the balanced accuracy.

        BA = (recall(below usual) + recall(usual) + recall(surge)) / 3

    With recalls 0.50, 0.90 and 0.40 that is (0.50 + 0.90 + 0.40) / 3 = 1.80 / 3 = 0.60. With
    ``present_only`` a station that has no below-usual month gets (0.90 + 0.40) / 2 = 0.65.

    Args:
        labels: True level codes.
        predictions: Predicted level codes, in the same order.
        present_only: Average over the levels that occur, the rule for a single station. Leave it
            off for pooled records.

    Returns:
        The balanced accuracy, from 0 to 1.

    Raises:
        MetricError: when the arrays cannot be scored, or a level is missing and
            ``present_only`` is off.
    """
    recalls = class_recalls(labels, predictions)
    missing = missing_levels(labels)
    if missing and not present_only:
        raise MetricError(
            f"no record is truly {' or '.join(missing)}, so Eq 3.18 cannot average three "
            "recalls; use present_only=True only for a single station"
        )
    return float(np.nanmean(recalls))
