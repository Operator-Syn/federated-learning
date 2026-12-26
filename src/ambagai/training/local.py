"""Training of the global model on one station's own records (Ch3 3.4.7, plan chapter 08)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ambagai.config.schema import TrainConfig
from ambagai.models.base import Classifier
from ambagai.models.params import Params, get_params, set_params
from ambagai.models.torch_seed import torch_seeded_from
from ambagai.training.examples import Examples
from ambagai.training.sgd import sgd_epochs, training_device


@dataclass(frozen=True)
class LocalUpdate:
    """What a station sends back after training.

    Attributes:
        params: The station's parameters after training, w(s, t).
        n_rows: n(s), its training rows, for the weighted average (Eq 3.6).
        mean_loss: Mean training loss over the local epochs; NaN when it has no rows or its
            training ran away.
        epoch_losses: Mean training loss of each local epoch, in order; empty without rows. They
            show whether the station was still learning when it stopped.
    """

    params: Params
    n_rows: int
    mean_loss: float
    epoch_losses: tuple[float, ...] = ()


def local_train(
    model: Classifier,
    global_params: Params,
    examples: Examples,
    config: TrainConfig,
    rng: np.random.Generator,
) -> LocalUpdate:
    """Train the global model for E epochs on one station's records.

    The result depends only on the arguments' values. The model object is a workspace: its old
    weights are overwritten first, so one object serves every station of a round.

    A station without training rows has nothing to learn from. It returns the global model as it
    got it, with n(s) = 0, so it has no say in the average.

    When training runs away (a learning rate that is too high for this station), the update is
    returned as it is, with its NaN or infinite values. The round loop checks every update with
    ``params.is_finite`` and keeps a bad one out of the average; repairing it here would hide it.

    Args:
        model: A model of the run's architecture.
        global_params: The global model of this round, w(t); not changed.
        examples: The station's training records.
        config: The ``train`` section (E, learning rate, batch size, class weights).
        rng: The stream ``streams.local(s, t)`` of this station and round.

    Returns:
        The station's update.

    Raises:
        ParamsError: when the global parameters do not fit the model or are not finite.
        TrainingError: when the configured GPU is missing.
    """
    model.to(training_device(config))
    set_params(model, global_params)
    if examples.n_rows == 0:
        return LocalUpdate(get_params(model), n_rows=0, mean_loss=math.nan)
    # Dropout masks, when used, follow a child of the station's stream; the stream itself only
    # shuffles, so turning dropout on does not change the order of the batches.
    with torch_seeded_from(rng.spawn(1)[0]):
        losses = list(sgd_epochs(model, examples, config, config.local_epochs, rng))
    return LocalUpdate(get_params(model), examples.n_rows, float(np.mean(losses)), tuple(losses))
