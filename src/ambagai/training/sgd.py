"""Class-weighted SGD over one set of records, shared by the local and centralized trainers.

Both trainers use the same steps, so validation check 1 compares two ways of combining the data
and not two training programs.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import partial

import numpy as np
import torch
from torch.nn import functional

from ambagai.config import registry as reg
from ambagai.config.schema import TrainConfig
from ambagai.models.base import Classifier
from ambagai.training.examples import Examples
from ambagai.training.loss_divisors import LossDivisor


class TrainingError(RuntimeError):
    """Training cannot start or broke down; the message says what to change."""


def training_device(config: TrainConfig) -> torch.device:
    """Return the device to train on.

    Args:
        config: The ``train`` section.

    Returns:
        The device named by ``train.device``.

    Raises:
        TrainingError: when it is ``cuda`` and this machine has no usable GPU.
    """
    if config.device == "cuda" and not torch.cuda.is_available():
        raise TrainingError("train.device is 'cuda', but no GPU is available; use 'cpu'")
    return torch.device(config.device)


def to_tensors(
    examples: Examples, device: torch.device
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    """Hand the records to torch.

    Args:
        examples: The records.
        device: Where the tensors go.

    Returns:
        The input tensors and the labels.
    """
    inputs = tuple(torch.from_numpy(values).to(device) for values in examples.inputs)
    return inputs, torch.from_numpy(examples.labels).to(device)


def _batches(n_rows: int, batch_size: int, rng: np.random.Generator) -> Iterator[torch.Tensor]:
    """Yield the rows of each batch of one epoch, in a new random order.

    The last batch holds what is left: 200 rows in batches of 16 give 12 full batches and one of
    200 - 12 x 16 = 8.

    Args:
        n_rows: Number of rows.
        batch_size: Rows per batch.
        rng: The stream that shuffles.

    Yields:
        Row positions. Every row comes up exactly once.
    """
    order = torch.from_numpy(rng.permutation(n_rows))
    yield from order.split(batch_size)


def batch_loss(
    logits: torch.Tensor, labels: torch.Tensor, class_weights: torch.Tensor, divisor: LossDivisor
) -> torch.Tensor:
    """Return the class-weighted cross-entropy of one batch.

    Each row's loss l is multiplied by the weight w of its level, and the results are added up
    and divided:

        rows:     loss = (w1 * l1 + w2 * l2 + ...) / number of rows
        weights:  loss = (w1 * l1 + w2 * l2 + ...) / (w1 + w2 + ...)

    Two rows with weights 3 and 1 and losses 0.5 and 0.1 add up to 1.5 + 0.1 = 1.6. That gives
    1.6 / 2 = 0.8 by rows and 1.6 / 4 = 0.4 by weights.

    Ch3 3.4.7 asks for a class-weighted loss and does not say which one; dividing by rows was
    decided on Dec 26, 2026 (``docs/decisions.md``). By rows, a row counts the same whichever
    rows share its batch, so a rare row with a large weight makes a larger step. By weights
    (PyTorch's own mean) steps stay even, but the weights cancel in a batch with a single level.

    Args:
        logits: Scores, shape (rows, classes).
        labels: Level codes of the rows.
        class_weights: One weight per level.
        divisor: What the sum is divided by, from the option in ``train.loss_reduction``.

    Returns:
        The loss, a single number to derive the step from.
    """
    summed = functional.cross_entropy(logits, labels, weight=class_weights, reduction="sum")
    return summed / divisor(class_weights[labels])


def _train_epoch(
    model: Classifier,
    tensors: tuple[tuple[torch.Tensor, ...], torch.Tensor],
    loss_function: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    optimizer: torch.optim.Optimizer,
    batches: Iterator[torch.Tensor],
) -> float:
    """Take one SGD step per batch and return the epoch's mean loss.

    Args:
        model: The model, changed in place.
        tensors: Inputs and labels.
        loss_function: The loss of a batch, from its scores and labels.
        optimizer: The optimizer over the model's parameters.
        batches: Row positions of each batch.

    Returns:
        The mean of the batch losses, each measured just before its step and counted once per
        row: batches of 16 and 8 rows with losses 0.9 and 0.6 give
        (16 x 0.9 + 8 x 0.6) / 24 = 0.8.
    """
    inputs, labels = tensors
    loss_sum, n_rows = 0.0, 0
    model.train()  # a prediction between epochs leaves the model in evaluation mode
    for rows in batches:
        loss = loss_function(model(*(values[rows] for values in inputs)), labels[rows])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_sum += float(loss.detach()) * len(rows)
        n_rows += len(rows)
    return loss_sum / n_rows


def new_optimizer(model: Classifier, config: TrainConfig) -> torch.optim.Optimizer:
    """Create the optimizer, without any memory of earlier steps.

    Args:
        model: The model, already on the configured device.
        config: The ``train`` section.

    Returns:
        The optimizer over the model's parameters.
    """
    return torch.optim.SGD(
        model.parameters(),
        lr=config.lr,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
    )


def sgd_epochs(
    model: Classifier,
    examples: Examples,
    config: TrainConfig,
    epochs: int,
    rng: np.random.Generator,
    optimizer: torch.optim.Optimizer | None = None,
) -> Iterator[float]:
    """Train a model in place, one epoch per step of the iterator.

    Without an optimizer from the caller there is a new one on every call, so nothing carries over
    from an earlier round.

    Args:
        model: The model with its starting weights, already on the configured device.
        examples: The records, at least one.
        config: The ``train`` section.
        epochs: How many times to go through the records.
        rng: The stream that shuffles the batches.
        optimizer: The optimizer over the model's parameters, from :func:`new_optimizer`. A training
            that goes on from a saved point passes the one that has its memory back.

    Yields:
        The mean loss of each epoch. The model holds that epoch's weights at that moment. When
        training runs away, the loss and the weights are NaN or infinite; the caller decides what
        to do about it.

    Raises:
        TrainingError: when the configured GPU is missing.
    """
    device = training_device(config)
    tensors = to_tensors(examples, device)
    class_weights = reg.CLASS_WEIGHTINGS[config.class_weights].resolve()(examples.labels)
    loss_function = partial(
        batch_loss,
        class_weights=torch.tensor(class_weights, dtype=torch.float32, device=device),
        divisor=reg.LOSS_REDUCTIONS[config.loss_reduction].resolve(),
    )
    optimizer = optimizer or new_optimizer(model, config)
    for _ in range(epochs):
        batches = _batches(examples.n_rows, config.batch_size, rng)
        yield _train_epoch(model, tensors, loss_function, optimizer, batches)
