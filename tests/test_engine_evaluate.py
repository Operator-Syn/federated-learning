"""Scores of the global model (T-ENG-03): checked by hand and against torch and scikit-learn."""

from __future__ import annotations

from typing import Self

import numpy as np
import pytest
import torch
from sklearn.metrics import balanced_accuracy_score

from ambagai.config.schema import ModelConfig
from ambagai.engine.evaluate import (
    EvaluationError,
    check_every_level,
    mean_over_classes,
    row_losses,
    score_test,
    score_validation,
)
from ambagai.models.base import Classifier
from ambagai.models.inputs import InputShape
from ambagai.training.examples import Examples
from ambagai.training.stations import PooledExamples


class Echo(Classifier):
    """A model whose scores are its inputs, so a test decides every prediction."""

    input_kind = "flat"

    def __init__(self) -> None:
        """Hold one unused parameter, because the device is read from the parameters."""
        super().__init__()
        self.unused = torch.nn.Parameter(torch.zeros(1))

    @classmethod
    def from_config(cls, config: ModelConfig, shape: InputShape) -> Self:
        """Not used here."""
        return cls()

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        """Return the inputs as scores."""
        return inputs[0]


def pooled(scores: np.ndarray, labels: list[int], stations: list[int]) -> PooledExamples:
    """Wrap scores and labels as pooled rows for :class:`Echo`."""
    return PooledExamples(
        Examples("pooled test", (scores,), np.array(labels)), np.array(stations, dtype=np.int64)
    )


def votes(predictions: list[int]) -> np.ndarray:
    """Scores that make the model predict the given levels."""
    return np.eye(3, dtype=np.float32)[predictions] * 4


def test_loss_of_a_row_is_minus_the_log_of_its_share() -> None:
    """Equal scores give each of three levels a share of 1/3, so the loss is log 3 = 1.0986."""
    losses = row_losses(np.zeros((1, 3), dtype=np.float32), np.array([1]))
    assert losses.tolist() == pytest.approx([np.log(3)])


def test_mean_over_classes_by_hand() -> None:
    """Losses 1 and 3 on two surge rows and 0.5 on eight usual rows: (2 + 0.5) / 2 = 1.25."""
    losses = np.array([1.0, 3.0, *[0.5] * 8])
    assert mean_over_classes(losses, np.array([2, 2, *[1] * 8])) == 1.25


def test_validation_scores_agree_with_torch_and_scikit_learn() -> None:
    """300 random rows; the weighted loss equals torch's with balanced weights of the same rows."""
    rng = np.random.default_rng(0)
    scores, labels = rng.normal(size=(300, 3)).astype(np.float32), rng.integers(0, 3, 300)
    result = score_validation(Echo(), pooled(scores, labels.tolist(), [0] * 300))
    logits, truth = torch.tensor(scores, dtype=torch.float64), torch.tensor(labels)
    weights = 300 / (3 * torch.bincount(truth).double())
    plain = torch.nn.functional.cross_entropy(logits, truth).item()
    weighted = torch.nn.functional.cross_entropy(logits, truth, weight=weights).item()
    assert result.loss == pytest.approx(plain)
    assert result.loss_weighted == pytest.approx(weighted)
    assert result.ba == pytest.approx(balanced_accuracy_score(labels, scores.argmax(axis=1)))


def test_recalls_go_to_their_own_level() -> None:
    """Level 0 found 1 of 2, level 1 found 3 of 4, level 2 found 0 of 1."""
    rows = pooled(votes([0, 1, 1, 1, 1, 0, 1]), [0, 0, 1, 1, 1, 1, 2], [0] * 7)
    result = score_validation(Echo(), rows)
    recalls = (result.recall_below, result.recall_usual, result.recall_surge)
    assert recalls == (0.5, 0.75, 0.0)


def test_test_scores_pooled_and_per_station() -> None:
    """Station 0 has levels 0 and 1, station 1 levels 1 and 2, station 2 no test row at all."""
    rows = pooled(votes([0, 1, 0, 1, 2, 1]), [0, 1, 1, 1, 2, 2], [0, 0, 0, 1, 1, 1])
    result = score_test(Echo(), rows, n_stations=3)
    # Pooled recalls: 1/1, 2/3 and 1/2.
    assert result.recalls == pytest.approx([1, 2 / 3, 1 / 2])
    assert result.ba == pytest.approx((1 + 2 / 3 + 1 / 2) / 3)
    # Station 0: (1 + 1/2) / 2 = 0.75. Station 1: (1 + 1/2) / 2 = 0.75.
    assert result.station_ba == [0.75, 0.75, None]
    assert result.station_missing == {
        0: ["surge"],
        1: ["below_usual"],
        2: ["below_usual", "usual", "surge"],
    }
    assert result.confusion.tolist() == [[1, 0, 0], [1, 2, 0], [0, 1, 1]]
    assert result.station_confusion.shape == (3, 3, 3)
    assert result.station_confusion.sum(axis=0).tolist() == result.confusion.tolist()
    assert result.station_confusion[2].sum() == 0


def test_a_pooled_set_without_a_level_stops_before_training() -> None:
    """The message names the set and the missing level."""
    check_every_level(pooled(votes([0, 1, 2]), [0, 1, 2], [0, 0, 0]))
    with pytest.raises(EvaluationError, match="pooled test rows.*surge"):
        check_every_level(pooled(votes([0, 1]), [0, 1], [0, 0]))
