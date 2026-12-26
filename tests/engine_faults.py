"""Training functions that go wrong, for tests of what an engine does with a broken station.

They are in a module of their own because Flower's worker processes import them by name.
"""

from __future__ import annotations

import os
import signal
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from ambagai.config.schema import TrainConfig
from ambagai.models.base import Classifier
from ambagai.models.params import Params
from ambagai.training.examples import Examples
from ambagai.training.local import LocalUpdate, local_train

# Names a file; the first station to find it missing creates it and has its process killed.
KILL_ONCE_VARIABLE = "AMBAGAI_TEST_KILL_ONCE"
# Names a file that a station creates when it starts to train.
TRAINING_VARIABLE = "AMBAGAI_TEST_TRAINING"


def trains_badly(
    model: Classifier,
    params: Params,
    examples: Examples,
    config: TrainConfig,
    rng: np.random.Generator,
) -> LocalUpdate:
    """Train normally, then put one NaN in the result."""
    update = local_train(model, params, examples, config, rng)
    update.params[0][0, 0] = np.nan
    return update


def breaks_at_bhs05(
    model: Classifier,
    params: Params,
    examples: Examples,
    config: TrainConfig,
    rng: np.random.Generator,
) -> LocalUpdate:
    """Send a broken model from station 4 (BHS05) and good ones from the others."""
    train = trains_badly if examples.name == "BHS05" else local_train
    return train(model, params, examples, config, rng)


def always_fails(
    model: Classifier,
    params: Params,
    examples: Examples,
    config: TrainConfig,
    rng: np.random.Generator,
) -> LocalUpdate:
    """Fail like a station with a mistake in its code, after most of the work is done."""
    local_train(model, params, examples, config, rng)
    raise ArithmeticError("made up in '/home/someone/their files/code.py'")


def fails_at_bhs05(
    model: Classifier,
    params: Params,
    examples: Examples,
    config: TrainConfig,
    rng: np.random.Generator,
) -> LocalUpdate:
    """Fail at station 4 (BHS05), and train normally at the others."""
    train = always_fails if examples.name == "BHS05" else local_train
    return train(model, params, examples, config, rng)


def loses_a_row_at_bhs05(
    model: Classifier,
    params: Params,
    examples: Examples,
    config: TrainConfig,
    rng: np.random.Generator,
) -> LocalUpdate:
    """Report one row less at station 4 (BHS05)."""
    update = local_train(model, params, examples, config, rng)
    return replace(update, n_rows=update.n_rows - (examples.name == "BHS05"))


class FailsAtFirst:
    """Fails at every first try and works at the second. For engines in one process only."""

    def __init__(self) -> None:
        """Start with no try made."""
        self.calls = 0

    def __call__(
        self,
        model: Classifier,
        params: Params,
        examples: Examples,
        config: TrainConfig,
        rng: np.random.Generator,
    ) -> LocalUpdate:
        """Train, and raise an error at the first, third, ... call."""
        self.calls += 1
        train = always_fails if self.calls % 2 else local_train
        return train(model, params, examples, config, rng)


def is_killed_once(
    model: Classifier,
    params: Params,
    examples: Examples,
    config: TrainConfig,
    rng: np.random.Generator,
) -> LocalUpdate:
    """Have the operating system kill the first process that gets here, then train normally."""
    try:
        # In one step, so that two processes that get here together cannot both be the first.
        Path(os.environ[KILL_ONCE_VARIABLE]).touch(exist_ok=False)
    except FileExistsError:
        return local_train(model, params, examples, config, rng)
    os.kill(os.getpid(), signal.SIGKILL)
    raise AssertionError("the process is gone by now")


def takes_three_seconds(
    model: Classifier,
    params: Params,
    examples: Examples,
    config: TrainConfig,
    rng: np.random.Generator,
) -> LocalUpdate:
    """Say that training has started and take long enough to be interrupted in the middle."""
    Path(os.environ[TRAINING_VARIABLE]).touch()
    time.sleep(3)
    return local_train(model, params, examples, config, rng)


def never_ends(
    model: Classifier,
    params: Params,
    examples: Examples,
    config: TrainConfig,
    rng: np.random.Generator,
) -> LocalUpdate:
    """Say that training has started and never come back."""
    Path(os.environ[TRAINING_VARIABLE]).touch()
    while True:
        time.sleep(60)


def dies_at_bhs05_and_hangs_at_bhs06(
    model: Classifier,
    params: Params,
    examples: Examples,
    config: TrainConfig,
    rng: np.random.Generator,
) -> LocalUpdate:
    """Kill the process at station 4 and never come back at station 5, at every try."""
    if examples.name == "BHS05":
        os.kill(os.getpid(), signal.SIGKILL)
    train = never_ends if examples.name == "BHS06" else local_train
    return train(model, params, examples, config, rng)


def fails_at_bhs05_and_bhs06(
    model: Classifier,
    params: Params,
    examples: Examples,
    config: TrainConfig,
    rng: np.random.Generator,
) -> LocalUpdate:
    """Fail at the same two stations with an ordinary error."""
    train = always_fails if examples.name in ("BHS05", "BHS06") else local_train
    return train(model, params, examples, config, rng)
