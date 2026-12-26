"""The station's side of a Flower round: train the received model on the station's own rows.

Flower calls each station a client and runs the clients in a few worker processes, so one process
plays several stations in turn. A process reads the rows of a station from the prepared data the
first time that station trains in it. The server never sends rows, only the model.

Training is the native engine's own :func:`ambagai.training.local.local_train`, with the random
stream of this station and round. The result depends on neither the process nor on what it trained
before.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, lru_cache

import numpy as np
from flwr.app import Context, Message
from flwr.clientapp import ClientApp

from ambagai.config.schema import ResolvedConfig, TrainConfig
from ambagai.engine.determinism import pin_determinism
from ambagai.engine.flower.messages import pack_identity, pack_update, unpack_task
from ambagai.engine.seeds import derive_streams
from ambagai.models.base import Classifier
from ambagai.models.build import build_model
from ambagai.models.params import Params
from ambagai.training.examples import Examples
from ambagai.training.local import LocalUpdate, local_train
from ambagai.training.prepared import PreparedFiles
from ambagai.training.stations import load_station, read_input_shape, read_station_ids

# The key under which Flower tells a simulated client which of the clients it is, from 0.
_POSITION_KEY = "partition-id"

# Trains a model on one station's rows, as ``local_train`` does.
TrainStation = Callable[
    [Classifier, Params, Examples, TrainConfig, np.random.Generator], LocalUpdate
]


@dataclass(frozen=True)
class StationJob:
    """What a worker process needs to know about the run. Small, because it goes with every message.

    Attributes:
        files: the prepared data, already checked by the server.
        config_json: the resolved config as text, which unlike the config itself can be a cache key.
        seed: the run's seed.
    """

    files: PreparedFiles
    config_json: str
    seed: int


@lru_cache(maxsize=1)
def _open_worker(job: StationJob) -> tuple[ResolvedConfig, Classifier]:
    """Get this process ready for a run, once.

    Args:
        job: the run.

    Returns:
        The config, and a model to train in. Its first weights are never used: every training
        starts by loading the received ones.
    """
    config = ResolvedConfig.model_validate_json(job.config_json)
    pin_determinism(config.engine)
    unused = derive_streams(job.seed).model_init
    return config, build_model(config.model, read_input_shape(job.files), unused)


@cache
def _station_rows(job: StationJob, station: int) -> Examples:
    """Read one station's training rows, once per process.

    Args:
        job: the run.
        station: its position.

    Returns:
        Its rows, in the view the run's model takes.
    """
    _, model = _open_worker(job)
    return load_station(job.files, model.input_kind, read_station_ids(job.files)[station])


def train_at_station(
    job: StationJob, station: int, params: Params, round_number: int, train: TrainStation
) -> LocalUpdate:
    """Train the global model at one station.

    Args:
        job: the run.
        station: the station's position.
        params: w(t).
        round_number: t.
        train: the training function.

    Returns:
        The station's update.
    """
    config, model = _open_worker(job)
    rng = derive_streams(job.seed).local(station, round_number)
    return train(model, params, _station_rows(job, station), config.train, rng)


def _position(context: Context) -> int:
    """Return which station this client is.

    Args:
        context: what Flower tells the client about itself.

    Returns:
        The station's position.
    """
    return int(context.node_config[_POSITION_KEY])


def build_client_app(job: StationJob, train: TrainStation = local_train) -> ClientApp:
    """Build the program every station runs.

    Args:
        job: the run.
        train: the training function; tests pass one that fails on purpose. It must be importable,
            because it runs in another process.

    Returns:
        The Flower client app, answering the roll call and the orders to train.
    """
    app = ClientApp()

    @app.query()
    def answer_roll_call(message: Message, context: Context) -> Message:
        """Say which station this is."""
        return Message(pack_identity(_position(context)), reply_to=message)

    @app.train()
    def train_on_own_rows(message: Message, context: Context) -> Message:
        """Train the received model and send it back."""
        params, round_number = unpack_task(message.content)
        update = train_at_station(job, _position(context), params, round_number, train)
        return Message(pack_update(update), reply_to=message)

    return app
