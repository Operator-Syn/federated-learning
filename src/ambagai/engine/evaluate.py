"""Score the global model: validation every round, the test months once at the end (Ch3 3.5.2).

Both sets are pooled over all stations, as Ch3 defines overall balanced accuracy. The simulation can
do this because it holds every station's records; no station's score is sent anywhere.

The recall and balanced accuracy formulas live in :mod:`ambagai.metrics.balanced_accuracy`. This
module only decides what is scored and collects the results.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import log_softmax

from ambagai.logging.round_record import ValidationScores
from ambagai.metrics.balanced_accuracy import (
    balanced_accuracy,
    class_recalls,
    confusion_matrix,
    missing_levels,
)
from ambagai.models.base import Classifier
from ambagai.training.predict import class_scores, predict
from ambagai.training.stations import PooledExamples


class EvaluationError(ValueError):
    """A pooled set cannot give the scores a run needs; the message names the set."""


@dataclass(frozen=True)
class TestScores:
    """Results of the final model on the test months.

    Attributes:
        ba: balanced accuracy over the pooled rows (Eq 3.18).
        recalls: recall per class in class-code order, pooled.
        station_ba: balanced accuracy per station over the classes it has test rows of (Ch3
            3.5.2); None for a station without test rows.
        station_missing: the levels a station has no test row of, for every station that lacks one.
        confusion: how often each true level (row) was predicted as each level (column), pooled.
        station_confusion: the same for every station, shape (stations, 3, 3).
    """

    # Tells pytest that this is not a test class, whatever its name starts with.
    __test__ = False

    ba: float
    recalls: list[float]
    station_ba: list[float | None]
    station_missing: dict[int, list[str]]
    confusion: NDArray[np.int64]
    station_confusion: NDArray[np.int64]


def check_every_level(pooled: PooledExamples) -> None:
    """Stop before round 1 when a pooled set lacks a demand level.

    Balanced accuracy averages the recall of three levels. Without a row of one level there is no
    recall for it, and a 150-round run would end without its main result.

    Args:
        pooled: the pooled validation or test rows.

    Raises:
        EvaluationError: naming the missing levels.
    """
    missing = missing_levels(pooled.examples.labels)
    if missing:
        raise EvaluationError(
            f"the {pooled.examples.name} rows have no month of level {', '.join(missing)}, so "
            "balanced accuracy cannot be computed; check the splits and labels sections of the "
            "config"
        )


def row_losses(scores: NDArray[np.float32], labels: NDArray[np.int64]) -> NDArray[np.float64]:
    """Return the cross-entropy of every row.

        loss = -log( share the model gives to the true class )

    A model that gives the true class a share of 0.5 has a loss of -log(0.5) = 0.693 on that row,
    and one that gives it 0.9 has 0.105.

    Args:
        scores: class scores before softmax, one row per example.
        labels: the true class codes.

    Returns:
        One loss per row.
    """
    log_shares = log_softmax(scores.astype(np.float64), axis=1)
    return -log_shares[np.arange(len(labels)), labels]


def mean_over_classes(losses: NDArray[np.float64], labels: NDArray[np.int64]) -> float:
    """Average the loss within each class first, then over the classes.

    This is the class-weighted loss with the balanced weights of the scored rows themselves, so
    every level counts the same however rare it is. With losses 1 and 3 on two surge rows and 0.5
    on eight usual rows, the class means are 2 and 0.5 and the result is (2 + 0.5) / 2 = 1.25. The
    plain mean is (1 + 3 + 8 x 0.5) / 10 = 0.8. ``ASSUMPTION``: the plan asks for a class-weighted
    validation loss but does not say whose weights.

    Args:
        losses: one loss per row.
        labels: the class of each row.

    Returns:
        The mean of the class means.
    """
    return float(np.mean([losses[labels == code].mean() for code in np.unique(labels)]))


def score_validation(model: Classifier, validation: PooledExamples) -> ValidationScores:
    """Score a model on the pooled validation rows.

    Args:
        model: the network, already holding the weights to score.
        validation: the pooled validation rows.

    Returns:
        Balanced accuracy, recalls and losses, as the round log takes them.
    """
    labels = validation.examples.labels
    scores = class_scores(model, validation.examples)
    predictions = scores.argmax(axis=1)
    losses = row_losses(scores, labels)
    below, usual, surge = class_recalls(labels, predictions).tolist()
    return ValidationScores(
        ba=balanced_accuracy(labels, predictions),
        recall_below=below,
        recall_usual=usual,
        recall_surge=surge,
        loss=float(losses.mean()),
        loss_weighted=mean_over_classes(losses, labels),
    )


def _station_ba(labels: NDArray[np.int64], predictions: NDArray[np.int64]) -> float | None:
    """Score one station on its own test rows.

    Args:
        labels: its true levels, possibly none.
        predictions: the predicted levels.

    Returns:
        The mean recall over the levels it has, or None without rows.
    """
    if labels.size == 0:
        return None
    return balanced_accuracy(labels, predictions, present_only=True)


def score_test(model: Classifier, test: PooledExamples, n_stations: int) -> TestScores:
    """Score the final model on the test rows, pooled and station by station.

    Args:
        model: the network, holding the final weights.
        test: the pooled test rows.
        n_stations: how many stations the run has.

    Returns:
        The scores.
    """
    labels = test.examples.labels
    predictions = predict(model, test.examples)
    own_rows = [test.stations == station for station in range(n_stations)]
    missing = {station: missing_levels(labels[own]) for station, own in enumerate(own_rows)}
    by_station = [confusion_matrix(labels[own], predictions[own]) for own in own_rows]
    return TestScores(
        ba=balanced_accuracy(labels, predictions),
        recalls=class_recalls(labels, predictions).tolist(),
        station_ba=[_station_ba(labels[own], predictions[own]) for own in own_rows],
        station_missing={station: levels for station, levels in missing.items() if levels},
        confusion=confusion_matrix(labels, predictions),
        station_confusion=np.stack(by_station),
    )
