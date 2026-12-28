"""How long the pooled model has to train to match a federated run, in two ways.

Chapter 3 asks to compare federated training with centralized training on the pooled records. It
does not say how long the centralized model trains. Two answers are reported side by side:

* **equal passes**: every record is used equally often in both;
* **equal steps**: both models take equally many training steps.

They are far apart, because 47 stations take their steps at the same time and the server averages
them, while the pooled model takes all of its steps one after another.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import numpy as np
from numpy.typing import NDArray

from ambagai.config.schema import ResolvedConfig
from ambagai.training.centralized import comparable_epochs

EQUAL_PASSES, EQUAL_STEPS = "equal_passes", "equal_steps"


@dataclass(frozen=True)
class Effort:
    """How much both sides train.

    Attributes:
        rounds: T.
        local_epochs: E.
        steps_per_round: steps by which one federated round moves the model
            (:func:`averaged_steps_per_pass` times E).
        steps_per_pass: steps of the pooled model in one pass over all records.
        passes: pooled passes per way of comparing, :data:`EQUAL_PASSES` and :data:`EQUAL_STEPS`.
    """

    rounds: int
    local_epochs: int
    steps_per_round: float
    steps_per_pass: int
    passes: dict[str, int]

    @property
    def federated_steps(self) -> float:
        """Steps of the whole federated run, T times the steps of a round."""
        return self.rounds * self.steps_per_round


def averaged_steps_per_pass(n_train: NDArray[np.int64], batch_size: int) -> float:
    """Return how many steps the averaged model moves while every station uses its records once.

        steps = sum over s of  n(s) / N  x  ceil( n(s) / batch size )

    The stations train side by side from the same model. The average moves as far as the stations'
    own moves do on average, each weighted by its share of the records (Eq 3.6), so their steps are
    averaged with the same weights and not added up.

    Two stations with 160 and 32 rows and batches of 16 take 10 and 2 steps. Their shares are
    160 / 192 = 0.83 and 32 / 192 = 0.17, so the average moves 0.83 x 10 + 0.17 x 2 = 8.7 steps.
    The pooled model takes 192 / 16 = 12 steps with the same records.

    Args:
        n_train: training rows per station, not all 0.
        batch_size: rows per step.

    Returns:
        The number of steps, usually not a whole number.
    """
    steps = np.ceil(n_train / batch_size)
    return float((n_train * steps).sum() / n_train.sum())


def plan_effort(config: ResolvedConfig, n_train: NDArray[np.int64]) -> Effort:
    """Work out how long the pooled model trains under both ways of comparing.

        equal passes = T x E
        equal steps  = T x E x (averaged steps per pass) / (pooled steps per pass)

    The second is rounded to whole passes, at least one.

    Args:
        config: the federated run's config.
        n_train: training rows per station.

    Returns:
        The effort of both sides.
    """
    batch_size, epochs = config.train.batch_size, config.train.local_epochs
    per_round = epochs * averaged_steps_per_pass(n_train, batch_size)
    per_pass = ceil(int(n_train.sum()) / batch_size)
    return Effort(
        rounds=config.fl.T,
        local_epochs=epochs,
        steps_per_round=per_round,
        steps_per_pass=per_pass,
        passes={
            EQUAL_PASSES: comparable_epochs(config.fl.T, epochs),
            EQUAL_STEPS: max(1, round(config.fl.T * per_round / per_pass)),
        },
    )
