"""Everything a training needs to go on from the end of an epoch as if it had never stopped.

After epoch e of E, the rest of the training depends on five things only:

* the model's weights;
* the optimizer's memory of earlier steps, which exists only with ``train.momentum`` above 0;
* where the stream that shuffles the rows is, because the next epoch draws the next order from it;
* where torch's own generator is, because dropout draws from it;
* the losses so far, because the mean loss is over all epochs.

:class:`TrainingState` holds exactly these. A training that takes them back ends with the same
bits as one without a break. A state also carries a key made from everything the training started
with (:func:`training_key`), so that it is never used for another round, station, model or other
rows.

The order of the rows is drawn anew in each epoch. A state is therefore taken between two epochs and
never in the middle of one (``ASSUMPTION``, plan chapter 09): an epoch of a station takes some
milliseconds.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import torch

from ambagai.checkpoints.point_file import PointContent, PointError
from ambagai.config.schema import TrainConfig
from ambagai.logging.fingerprint import fingerprint
from ambagai.models.base import Classifier
from ambagai.models.params import Params, get_params, load_params
from ambagai.training.examples import Examples

# How the optimizer names what it keeps about a parameter.
_MOMENTUM = "momentum_buffer"


@dataclass(frozen=True)
class TrainingState:
    """A training between two epochs.

    Attributes:
        key: what the training started with, from :func:`training_key`.
        losses: the mean loss of every finished epoch.
        params: the model's weights.
        momentum: the optimizer's memory, one array per weight or bias; empty without momentum.
        shuffling: the state of the stream that shuffles the rows.
        dropout: the state of torch's generator.
    """

    key: str
    losses: tuple[float, ...]
    params: Params
    momentum: Params
    shuffling: Mapping[str, Any]
    dropout: np.ndarray

    @property
    def epochs(self) -> int:
        """How many epochs are finished."""
        return len(self.losses)


class TrainingPoints(Protocol):
    """Where the saved points of one training are kept."""

    def resume(self, key: str) -> TrainingState | None:
        """Return the last state that was saved for this key, or None to start from the beginning.

        Args:
            key: what the training starts with now.
        """
        ...

    def save(self, state: TrainingState) -> None:
        """Keep a state in place of the one before it. It never stops the training.

        Args:
            state: the training after an epoch.
        """
        ...


# ------------------------------------------------------------------------------- whose state it is
def training_key(
    model: Classifier,
    global_params: Params,
    examples: Examples,
    config: TrainConfig,
    rng: np.random.Generator,
) -> str:
    """Make one code from everything the result of a training depends on.

    Args:
        model: the model that is trained. Its description names every layer with its settings, such
            as the share of units that dropout switches off, which no weight shows.
        global_params: the weights it starts from.
        examples: the station's rows.
        config: the ``train`` section.
        rng: the stream of this station and round, not used yet. It stands for the seed, the
            station and the round.

    Returns:
        A SHA-256 as text. Any change in one of the five gives another one.
    """
    parts = [
        repr(model),
        fingerprint(*global_params, *examples.inputs, examples.labels),
        config.model_dump_json(),
        json.dumps(rng.bit_generator.state, sort_keys=True),
    ]
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------------- take and restore
def _momentum_of(model: Classifier, optimizer: torch.optim.Optimizer) -> Params:
    """Copy the optimizer's memory.

    Args:
        model: the model it trains.
        optimizer: the optimizer.

    Returns:
        One array per weight or bias, or nothing when it keeps no memory.
    """
    kept = [optimizer.state[weights].get(_MOMENTUM) for weights in model.parameters()]
    return [values.detach().cpu().numpy().copy() for values in kept if values is not None]


def _restore_momentum(
    model: Classifier, optimizer: torch.optim.Optimizer, momentum: Params
) -> None:
    """Give the optimizer its memory back.

    Args:
        model: the model it trains.
        optimizer: a new optimizer.
        momentum: what :func:`_momentum_of` returned.
    """
    if not momentum:
        return
    for weights, values in zip(model.parameters(), momentum, strict=True):
        optimizer.state[weights][_MOMENTUM] = torch.tensor(values, device=weights.device)


def capture_training(
    key: str,
    losses: Sequence[float],
    model: Classifier,
    optimizer: torch.optim.Optimizer,
    rng: np.random.Generator,
) -> TrainingState:
    """Copy the state of a training at the end of an epoch.

    Args:
        key: what the training started with.
        losses: the losses so far.
        model: the model.
        optimizer: its optimizer.
        rng: the stream that shuffles.

    Returns:
        The state; training on does not change it.
    """
    return TrainingState(
        key=key,
        losses=tuple(losses),
        params=get_params(model),
        momentum=_momentum_of(model, optimizer),
        shuffling=rng.bit_generator.state,
        dropout=torch.random.get_rng_state().numpy().copy(),
    )


def restore_training(
    state: TrainingState,
    model: Classifier,
    optimizer: torch.optim.Optimizer,
    rng: np.random.Generator,
) -> None:
    """Put a training back to where it was.

    Args:
        state: the state.
        model: a model of the same architecture; its weights are overwritten.
        optimizer: a new optimizer over its parameters.
        rng: the stream that shuffles; it is moved to where it was.
    """
    # Also when training had run away already: the round loop rejects such a model, and a
    # continued training has to end the same way.
    load_params(model, state.params)
    _restore_momentum(model, optimizer, state.momentum)
    rng.bit_generator.state = state.shuffling
    torch.random.set_rng_state(torch.from_numpy(state.dropout.copy()))


# ----------------------------------------------------------------------------------- for a file
def _numbered(name: str, arrays: Params) -> dict[str, np.ndarray]:
    """Name the arrays of a list ``<name>_0``, ``<name>_1`` and so on."""
    return {f"{name}_{number}": values for number, values in enumerate(arrays)}


def _collected(name: str, arrays: dict[str, np.ndarray]) -> Params:
    """Put the arrays that :func:`_numbered` named back in order."""
    count = sum(key.startswith(f"{name}_") for key in arrays)
    return [arrays[f"{name}_{number}"] for number in range(count)]


def to_point(state: TrainingState) -> PointContent:
    """Describe a state as the content of a file.

    Args:
        state: the state.

    Returns:
        The content.
    """
    return PointContent(
        arrays={
            **_numbered("params", state.params),
            **_numbered("momentum", state.momentum),
            "dropout": state.dropout,
        },
        facts={"key": state.key, "losses": state.losses, "shuffling": state.shuffling},
    )


def from_point(content: PointContent) -> TrainingState:
    """Read a state back.

    Args:
        content: what :func:`to_point` returned.

    Returns:
        The state.

    Raises:
        PointError: when it is a point of something else than a training.
    """
    arrays, facts = dict(content.arrays), content.facts
    try:
        return TrainingState(
            key=facts["key"],
            losses=tuple(facts["losses"]),
            params=_collected("params", arrays),
            momentum=_collected("momentum", arrays),
            shuffling=facts["shuffling"],
            dropout=arrays["dropout"],
        )
    except KeyError as error:
        raise PointError(f"it is not the point of a training, {error} is missing") from error
