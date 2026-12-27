"""Centralized reference training for validation check 1 (Ch3 3.5.5, plan chapter 08).

The same model, loss and optimizer are trained on the training records of all stations pooled
together. Federated training with every station in every round should come close to this run; a
large gap points at a fault in the federated code. It is a check, not a thesis approach: real
stations would never pool their records.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ambagai.config.schema import TrainConfig
from ambagai.logging.stopwatch import Stopwatch
from ambagai.metrics.balanced_accuracy import balanced_accuracy
from ambagai.models.base import Classifier
from ambagai.models.params import Params, get_params, is_finite, set_params
from ambagai.models.torch_seed import torch_seeded_from
from ambagai.training.events import log_pooled_end, log_pooled_epoch, log_pooled_start
from ambagai.training.examples import Examples, pool_examples
from ambagai.training.predict import predict
from ambagai.training.sgd import TrainingError, sgd_epochs, training_device


@dataclass(frozen=True)
class EpochRecord:
    """One epoch of the centralized run, one point of its curve in check 1.

    Attributes:
        epoch: The epoch, from 1.
        train_loss: Mean training loss of the epoch.
        train_ba: Balanced accuracy on the training records after it. When it rises while
            ``val_ba`` falls, the model overfits.
        val_ba: Overall validation balanced accuracy after it (Eq 3.18).
    """

    epoch: int
    train_loss: float
    train_ba: float
    val_ba: float


@dataclass(frozen=True)
class CentralizedRun:
    """The result of the centralized run.

    Attributes:
        params: The parameters after the last epoch.
        epochs: One record per epoch, in order.
    """

    params: Params
    epochs: list[EpochRecord]


def comparable_epochs(rounds: int, local_epochs: int) -> int:
    """Return how many centralized epochs match a federated run with every station selected.

        epochs = T * E

    With K = 47 every station goes through its own records E times in each of T rounds, so every
    record is used T x E times: 150 rounds of 2 epochs are 150 x 2 = 300 centralized epochs.

    Args:
        rounds: T (``fl.T``).
        local_epochs: E (``train.local_epochs``).

    Returns:
        The number of epochs.
    """
    return rounds * local_epochs


def _require_usable(model: Classifier, loss: float, epoch: int, lr: float) -> None:
    """Stop when training has run away to NaN or infinity.

    A federated round can leave out one bad update; here there is only one model, so a run that
    broke down has no result to compare.

    Args:
        model: The model after the epoch.
        loss: The epoch's mean loss.
        epoch: The epoch, from 1.
        lr: The learning rate, the usual cause.

    Raises:
        TrainingError: when the loss or a parameter is not a finite number.
    """
    if not (math.isfinite(loss) and is_finite(get_params(model))):
        raise TrainingError(
            f"centralized training broke down in epoch {epoch} (loss {loss:g}); "
            f"try a train.lr below {lr:g}"
        )


def train_centralized(
    model: Classifier,
    start_params: Params,
    stations: Sequence[Examples],
    validation: Examples,
    config: TrainConfig,
    epochs: int,
    rng: np.random.Generator,
) -> CentralizedRun:
    """Train on the pooled training records of all stations and score every epoch.

    The class weights come from the pooled labels, with the same formula a station uses.

    Args:
        model: A model of the run's architecture; its weights are overwritten.
        start_params: The initial global model of the same seed, so both runs start alike.
        stations: The training records of every station, in station order.
        validation: The pooled validation records, with all three levels.
        config: The ``train`` section.
        epochs: Epochs to train, from :func:`comparable_epochs`.
        rng: The stream that shuffles. Use ``streams.local(n_clients, 0)``: real stations have
            the positions 0 to n_clients - 1, so no station ever uses this one.

    Returns:
        The final parameters and the curve.

    Raises:
        TrainingError: when no station has training records, or training runs away.
        MetricError: when a level is missing from the training or the validation records.
    """
    pooled = pool_examples("pooled training records", stations)
    if pooled.n_rows == 0:
        raise TrainingError("no station has training records, so there is nothing to train on")
    model.to(training_device(config))
    set_params(model, start_params)
    records: list[EpochRecord] = []
    log_pooled_start(pooled, config, epochs)
    whole_run, one_epoch = Stopwatch(), Stopwatch()
    # As in local_train: dropout follows a child of the stream, the stream itself only shuffles.
    with torch_seeded_from(rng.spawn(1)[0]):
        for epoch, loss in enumerate(sgd_epochs(model, pooled, config, epochs, rng), start=1):
            _require_usable(model, loss, epoch, config.lr)
            train_ba, val_ba = (
                balanced_accuracy(rows.labels, predict(model, rows))
                for rows in (pooled, validation)
            )
            records.append(EpochRecord(epoch, loss, train_ba, val_ba))
            log_pooled_epoch(records[-1], one_epoch.seconds)
            one_epoch = Stopwatch()
    run = CentralizedRun(get_params(model), records)
    log_pooled_end(run, whole_run.seconds)
    return run
