"""Training functions that go wrong, for tests of what an engine does with a broken station.

They are in a module of their own because Flower's worker processes import them by name.
"""

from __future__ import annotations

import os
import signal
import time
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


def crashes(
    model: Classifier,
    params: Params,
    examples: Examples,
    config: TrainConfig,
    rng: np.random.Generator,
) -> LocalUpdate:
    """Fail like a station with a mistake in its code."""
    raise ArithmeticError("made up")


def is_killed_once(
    model: Classifier,
    params: Params,
    examples: Examples,
    config: TrainConfig,
    rng: np.random.Generator,
) -> LocalUpdate:
    """Have the operating system kill the first process that gets here, then train normally."""
    marker = Path(os.environ[KILL_ONCE_VARIABLE])
    if not marker.exists():
        marker.touch()
        os.kill(os.getpid(), signal.SIGKILL)
    return local_train(model, params, examples, config, rng)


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


def crashes_beside_a_slow_one(
    model: Classifier,
    params: Params,
    examples: Examples,
    config: TrainConfig,
    rng: np.random.Generator,
) -> LocalUpdate:
    """Take long at the first station that gets here, and fail at every other one."""
    try:
        Path(os.environ[TRAINING_VARIABLE]).touch(exist_ok=False)
    except FileExistsError:
        return crashes(model, params, examples, config, rng)
    return takes_three_seconds(model, params, examples, config, rng)
