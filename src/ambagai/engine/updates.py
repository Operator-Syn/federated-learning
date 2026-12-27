"""Train the stations that answer in a round and sort out what cannot be used.

Three groups of stations stay apart in every round:

* selected, S(t): chosen by the mechanism;
* returned: selected and answered. They are what a mechanism learns. A station whose training fails
  twice (:mod:`ambagai.engine.attempts`) is not among them;
* aggregated, A(t): returned with a usable model. Only these are averaged (Eq 3.6), and only these
  count in the participation rate (Eq 3.17).

A returned model with a value that is not a finite number is rejected: averaged in, that one value
would spread to the global model and from there to every station. The run warns, records the station
and goes on, because in real use one broken computer must not stop the others. This is an
``ASSUMPTION``: neither the thesis nor the plan says what happens to such an update.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ambagai.config.schema import TrainConfig
from ambagai.engine.attempts import AttemptLog, StationTraining, train_station
from ambagai.engine.seeds import SeedStreams
from ambagai.models.base import Classifier
from ambagai.models.params import Params, distance, is_finite
from ambagai.training.examples import Examples
from ambagai.training.local import LocalUpdate, local_train


@dataclass(frozen=True)
class RoundUpdates:
    """The updates of one round after checking them.

    Attributes:
        accepted: the usable models by station position, in the order the stations were selected.
        rejected: returned stations whose model was left out.
        train_loss: mean training loss of every returned station; NaN for one without rows.
        epoch_losses: the same for each local epoch; empty for a station without rows.
        update_sizes: how far every returned model is from the one that was sent, w(s, t) - w(t).
    """

    accepted: dict[int, Params]
    rejected: list[int]
    train_loss: dict[int, float]
    epoch_losses: dict[int, tuple[float, ...]]
    update_sizes: dict[int, float]

    @property
    def aggregated(self) -> list[int]:
        """A(t), the stations whose models are averaged."""
        return list(self.accepted)


def train_stations(
    model: Classifier,
    global_params: Params,
    stations: Sequence[int],
    train: Sequence[Examples],
    config: TrainConfig,
    streams: SeedStreams,
    round_number: int,
) -> dict[int, StationTraining]:
    """Train the current global model on each station's own rows, one station after another.

    The stations do not affect each other: each starts from the same global model and shuffles with
    its own stream for this round. One that fails gets a second try and never stops the others.

    Args:
        model: the network to train in; its own weights are overwritten each time.
        global_params: w(t).
        stations: positions of the returning stations.
        train: training rows of every station, in position order.
        config: the ``train`` section.
        streams: the run's streams.
        round_number: t.

    Returns:
        What became of each station's training, by position.
    """

    def train_one(station: int) -> StationTraining:
        """Train one station, with a second try when the first fails."""
        attempts = AttemptLog()

        def one_try() -> LocalUpdate:
            """Try once. The stream is new on every call, so both tries get the same numbers."""
            rng = streams.local(station, round_number)
            return local_train(model, global_params, train[station], config, rng, attempts)

        return train_station(one_try, train[station].n_rows, attempts)

    return {station: train_one(station) for station in stations}


def skipped_stations(trainings: Mapping[int, StationTraining]) -> list[int]:
    """List the stations that have nothing to send, because every try failed.

    Args:
        trainings: what became of each training, by station position.

    Returns:
        Their positions, in the order of the mapping.
    """
    return [station for station, training in trainings.items() if training.update is None]


def check_updates(updates: Mapping[int, LocalUpdate], sent: Params) -> RoundUpdates:
    """Separate the usable models from the broken ones.

    Args:
        updates: every returned update by station position.
        sent: w(t), the model every station started from.

    Returns:
        The checked updates.
    """
    usable = {station: is_finite(update.params) for station, update in updates.items()}
    return RoundUpdates(
        accepted={station: updates[station].params for station, ok in usable.items() if ok},
        rejected=[station for station, ok in usable.items() if not ok],
        train_loss={station: update.mean_loss for station, update in updates.items()},
        epoch_losses={station: update.epoch_losses for station, update in updates.items()},
        update_sizes={
            station: distance(update.params, sent) for station, update in updates.items()
        },
    )
