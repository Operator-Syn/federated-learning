"""The centralized reference trainer (plan chapter 08, T-TRN-03)."""

from __future__ import annotations

import pytest

from ambagai.config.schema import ModelConfig, TrainConfig
from ambagai.engine.seeds import derive_streams
from ambagai.metrics.balanced_accuracy import MetricError, balanced_accuracy
from ambagai.models.base import Classifier
from ambagai.models.build import build_model
from ambagai.models.params import get_params, params_hash, set_params
from ambagai.training.centralized import CentralizedRun, comparable_epochs, train_centralized
from ambagai.training.examples import Examples, pool_examples
from ambagai.training.local import local_train
from ambagai.training.predict import predict
from ambagai.training.sgd import TrainingError
from tests.training_fixtures import SHAPE, flat_examples, sequence_examples

STATIONS = [flat_examples(n, seed=n, name=f"BHS{n:02d}") for n in (20, 0, 31)]
VALIDATION = flat_examples(30, seed=99, name="pooled validation")
SHUFFLE_STATION = 47  # one past the last real station


def new_model(name: str = "mlp", dropout: float = 0.0) -> Classifier:
    """A small model with the starting weights of seed 0."""
    config = ModelConfig(name=name, dropout=dropout)
    return build_model(config, SHAPE, derive_streams(0).model_init)


def run(
    epochs: int = 3,
    stations: list[Examples] = STATIONS,
    validation: Examples = VALIDATION,
    dropout: float = 0.0,
    **changes: object,
) -> CentralizedRun:
    """Run the centralized trainer on a new model."""
    model = new_model(dropout=dropout)
    config = TrainConfig.model_validate(changes)
    stream = derive_streams(0).local(SHUFFLE_STATION, 0)
    return train_centralized(model, get_params(model), stations, validation, config, epochs, stream)


def test_epochs_match_the_federated_passes() -> None:
    """150 rounds of 2 local epochs use every record 300 times."""
    assert comparable_epochs(rounds=150, local_epochs=2) == 300


def test_every_epoch_is_logged_and_the_model_learns() -> None:
    """Epochs are numbered from 1, the loss falls and separable rows are learned."""
    result = run(epochs=15, lr=0.1)
    assert [record.epoch for record in result.epochs] == list(range(1, 16))
    assert result.epochs[-1].train_loss < result.epochs[0].train_loss
    assert result.epochs[-1].val_ba > 0.95


def test_the_last_logged_score_belongs_to_the_returned_parameters() -> None:
    """Loading the result and scoring it again gives the last numbers of both curves."""
    result = run(epochs=2, lr=0.05)  # half learned, so the two scores differ
    model = new_model()
    set_params(model, result.params)
    training = pool_examples("pooled", STATIONS)
    in_training, in_validation = (
        balanced_accuracy(rows.labels, predict(model, rows)) for rows in (training, VALIDATION)
    )
    assert in_training != in_validation  # otherwise mixing them up would go unnoticed
    assert result.epochs[-1].train_ba == in_training
    assert result.epochs[-1].val_ba == in_validation


@pytest.mark.parametrize("dropout", [0.0, 0.5])
def test_it_is_local_training_on_the_pooled_records(dropout: float) -> None:
    """Same weights, loss and steps: one station holding every record ends at the same model.

    With dropout on, this also shows that scoring between epochs does not switch it off.
    """
    model = new_model(dropout=dropout)
    pooled = pool_examples("pooled", STATIONS)
    stream = derive_streams(0).local(SHUFFLE_STATION, 0)
    config = TrainConfig(local_epochs=3)
    update = local_train(model, get_params(model), pooled, config, stream)
    assert params_hash(update.params) == params_hash(run(epochs=3, dropout=dropout).params)


def test_the_same_stream_gives_the_same_run() -> None:
    """Parameters and curve are identical."""
    first, again = run(), run()
    assert params_hash(first.params) == params_hash(again.params)
    assert first.epochs == again.epochs


def test_the_sequence_view_trains_too() -> None:
    """The trainer does not know which model it holds."""
    model = new_model("lstm")
    stream = derive_streams(0).local(SHUFFLE_STATION, 0)
    result = train_centralized(
        model,
        get_params(model),
        [sequence_examples(20)],
        sequence_examples(9),
        TrainConfig(),
        1,
        stream,
    )
    assert len(result.epochs) == 1


def test_runs_without_a_result_stop_with_a_message() -> None:
    """No records at all, a run-away loss and a validation set without surge are each named."""
    with pytest.raises(TrainingError, match="nothing to train on"):
        run(stations=[flat_examples(0)])
    with pytest.raises(TrainingError, match=r"broke down in epoch \d+ .*train.lr below 1e\+30"):
        run(epochs=5, lr=1e30)
    two_levels = Examples("pooled validation", (VALIDATION.inputs[0][:2],), VALIDATION.labels[:2])
    with pytest.raises(MetricError, match="surge"):
        run(validation=two_levels)
