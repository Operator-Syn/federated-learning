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
from ambagai.training.saved_state import (
    TrainingPoints,
    capture_training,
    restore_training,
    training_key,
)
from ambagai.training.sgd import new_optimizer, sgd_epochs, training_device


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


def _train_from_point(
    model: Classifier,
    examples: Examples,
    config: TrainConfig,
    rng: np.random.Generator,
    points: TrainingPoints,
    key: str,
) -> list[float]:
    """Do the epochs that no earlier try finished, and save a point after each.

    With E = 5 and a point after epoch 3, this trains epochs 4 and 5 and returns five losses.

    Args:
        model: The model with the global weights.
        examples: The station's training records.
        config: The ``train`` section.
        rng: The station's stream.
        points: Where the points are.
        key: What this training starts with.

    Returns:
        The mean loss of every epoch, those of earlier tries included.
    """
    optimizer, losses = new_optimizer(model, config), []
    state = points.resume(key)
    if state is not None:
        restore_training(state, model, optimizer, rng)
        losses = list(state.losses)
    left = config.local_epochs - len(losses)
    for loss in sgd_epochs(model, examples, config, left, rng, optimizer):
        losses.append(loss)
        points.save(capture_training(key, losses, model, optimizer, rng))
    return losses


def local_train(
    model: Classifier,
    global_params: Params,
    examples: Examples,
    config: TrainConfig,
    rng: np.random.Generator,
    points: TrainingPoints | None = None,
) -> LocalUpdate:
    """Train the global model for E epochs on one station's records.

    The result depends only on the arguments' values. The model object is a workspace: its old
    weights are overwritten first, so one object serves every station of a round.

    A station without training rows has nothing to learn from. It returns the global model as it
    got it, with n(s) = 0, so it has no say in the average.

    When training runs away (a learning rate that is too high for this station), the update is
    returned as it is, with its NaN or infinite values. The round loop checks every update with
    ``params.is_finite`` and keeps a bad one out of the average; repairing it here would hide it.

    With ``points``, a state is saved after every epoch, and a training that failed goes on from the
    last one. The result is the same, bit for bit, with and without it. On a GPU nothing is saved,
    because dropout draws from another generator there.

    Args:
        model: A model of the run's architecture.
        global_params: The global model of this round, w(t); not changed.
        examples: The station's training records.
        config: The ``train`` section (E, learning rate, batch size, class weights).
        rng: The stream ``streams.local(s, t)`` of this station and round.
        points: Where the saved points of this training are kept; None saves nothing.

    Returns:
        The station's update.

    Raises:
        ParamsError: when the global parameters do not fit the model or are not finite.
        TrainingError: when the configured GPU is missing.
    """
    device = training_device(config)
    model.to(device)
    set_params(model, global_params)
    if examples.n_rows == 0:
        return LocalUpdate(get_params(model), n_rows=0, mean_loss=math.nan)
    # Dropout masks, when used, follow a child of the station's stream; the stream itself only
    # shuffles, so turning dropout on does not change the order of the batches.
    with torch_seeded_from(rng.spawn(1)[0]):
        if points is None or device.type != "cpu":
            losses = list(sgd_epochs(model, examples, config, config.local_epochs, rng))
        else:
            # Making the child above left the stream itself where it was, so the key is the same
            # at every try.
            key = training_key(model, global_params, examples, config, rng)
            losses = _train_from_point(model, examples, config, rng, points, key)
    return LocalUpdate(get_params(model), examples.n_rows, float(np.mean(losses)), tuple(losses))
