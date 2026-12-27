"""A training that goes on from a saved point ends with the same bits (plan chapter 09)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from ambagai.config.schema import ModelConfig, TrainConfig
from ambagai.engine.seeds import derive_streams
from ambagai.engine.training_points import FilePoint, MemoryPoint, PointStore, usable_point
from ambagai.models.base import Classifier
from ambagai.models.build import build_model
from ambagai.models.params import Params, get_params, is_finite, params_hash
from ambagai.training.examples import Examples
from ambagai.training.local import LocalUpdate, local_train
from ambagai.training.saved_state import TrainingState, training_key
from tests.training_fixtures import SHAPE, flat_examples, sequence_examples

EXAMPLES = {"mlp": flat_examples, "lstm": sequence_examples}
EPOCHS = 4


class StopsAfter:
    """Saved points of a training that is broken off right after it saved a certain epoch."""

    def __init__(self, store: PointStore, epoch: int | None) -> None:
        """Choose the epoch; None never breaks off."""
        self.store, self.epoch = store, epoch
        self.started_after: int | None = None
        self.n_saved = 0

    def resume(self, key: str) -> TrainingState | None:
        """Return what is saved and remember which epoch it was."""
        state = usable_point(self.store, key).state
        self.started_after = state.epochs if state else 0
        return state

    def save(self, state: TrainingState) -> None:
        """Save, then break off at the chosen epoch."""
        self.store.write(state)
        self.n_saved += 1
        if state.epochs == self.epoch:
            raise MemoryError("made up")


def new_model(name: str, dropout: float) -> Classifier:
    """A small model with the starting weights of seed 0."""
    config = ModelConfig.model_validate({"name": name, "dropout": dropout})
    return build_model(config, SHAPE, derive_streams(0).model_init)


def train(
    model: Classifier,
    start: Params,
    examples: Examples,
    points: StopsAfter | None,
    **changes: object,
) -> LocalUpdate:
    """Train station 0 in round 1 for four epochs."""
    config = TrainConfig.model_validate({"local_epochs": EPOCHS, **changes})
    return local_train(model, start, examples, config, derive_streams(0).local(0, 1), points)


def same(left: LocalUpdate, right: LocalUpdate) -> bool:
    """Whether two updates are equal to the last bit, NaN included."""
    return (
        params_hash(left.params) == params_hash(right.params)
        and np.array_equal(left.epoch_losses, right.epoch_losses, equal_nan=True)
        and np.array_equal(left.mean_loss, right.mean_loss, equal_nan=True)
    )


def new_store(kind: str, folder: Path) -> PointStore:
    """A store of either kind."""
    return MemoryPoint() if kind == "memory" else FilePoint(folder / "a.point")


# ------------------------------------------------------------------------------- the same bits
@pytest.mark.parametrize("kind", ["memory", "file"])
@pytest.mark.parametrize("stop", [1, 2, 3, 4])
@pytest.mark.parametrize(
    ("name", "dropout", "momentum"), [("mlp", 0.0, 0.0), ("mlp", 0.4, 0.9), ("lstm", 0.3, 0.9)]
)
def test_going_on_gives_what_no_break_gives(
    tmp_path: Path, name: str, dropout: float, momentum: float, stop: int, kind: str
) -> None:
    """Whatever the epoch, with every kind of state in use, and in a model used in between."""
    model, examples = new_model(name, dropout), EXAMPLES[name](40)
    start, store = get_params(model), new_store(kind, tmp_path)
    whole = train(model, start, examples, None, momentum=momentum)
    with pytest.raises(MemoryError):
        train(model, start, examples, StopsAfter(store, stop), momentum=momentum)
    # Another station trains in the same model before the second try.
    train(model, start, EXAMPLES[name](30, seed=5), None, momentum=momentum)
    torch.rand(3)
    second = StopsAfter(new_store(kind, tmp_path) if kind == "file" else store, None)
    continued = train(model, start, examples, second, momentum=momentum)
    assert same(continued, whole)
    assert (second.started_after, second.n_saved) == (stop, EPOCHS - stop)


def test_two_breaks_in_one_training(tmp_path: Path) -> None:
    """After epoch 1 and again after epoch 3."""
    model, examples = new_model("mlp", 0.4), flat_examples(40)
    start, store = get_params(model), new_store("file", tmp_path)
    whole = train(model, start, examples, None, momentum=0.9)
    for stop in (1, 3):
        with pytest.raises(MemoryError):
            train(model, start, examples, StopsAfter(store, stop), momentum=0.9)
    assert same(train(model, start, examples, StopsAfter(store, None), momentum=0.9), whole)


def test_saving_changes_nothing() -> None:
    """A training that saves after every epoch equals one that never saves."""
    model, examples = new_model("mlp", 0.4), flat_examples(40)
    start = get_params(model)
    saving = train(model, start, examples, StopsAfter(MemoryPoint(), None))
    assert same(saving, train(model, start, examples, None))


@pytest.mark.filterwarnings("error")
def test_a_training_that_ran_away_ends_the_same_way(tmp_path: Path) -> None:
    """Its values are not finite. The round loop has to see and reject the same model."""
    model, examples = new_model("mlp", 0.0), flat_examples(200)
    start, store = get_params(model), new_store("file", tmp_path)
    whole = train(model, start, examples, None, lr=1e30)
    with pytest.raises(MemoryError):
        train(model, start, examples, StopsAfter(store, 2), lr=1e30)
    continued = train(model, start, examples, StopsAfter(store, None), lr=1e30)
    assert not is_finite(whole.params) and same(continued, whole)


def test_a_station_without_rows_needs_no_point() -> None:
    """It returns the model it got."""
    model, points = new_model("mlp", 0.0), StopsAfter(MemoryPoint(), 1)
    assert train(model, get_params(model), flat_examples(0), points).n_rows == 0
    assert points.n_saved == 0


# ------------------------------------------------------------------------------- whose point it is
def test_the_key_changes_with_everything_the_result_depends_on() -> None:
    """Layers, dropout, weights, inputs, labels, settings, seed, station and round each give another
    key."""
    params, examples = [np.zeros((2, 2), dtype=np.float32)], flat_examples(6)
    other_label = Examples(examples.name, examples.inputs, np.roll(examples.labels, 1))
    config = TrainConfig()
    streams = derive_streams(0)

    model = new_model("mlp", 0.2)

    def key(
        model: Classifier = model,
        params: Params = params,
        examples: Examples = examples,
        config: TrainConfig = config,
        rng: np.random.Generator | None = None,
    ) -> str:
        """The key with one thing changed."""
        return training_key(model, params, examples, config, rng or streams.local(3, 7))

    keys = {
        key(),
        key(model=new_model("mlp", 0.0)),
        key(model=new_model("mlp", 0.5)),
        key(model=new_model("lstm", 0.2)),
        key(params=[params[0] + 1]),
        key(examples=flat_examples(6, seed=1)),
        key(examples=other_label),
        key(config=TrainConfig(lr=0.123)),
        key(rng=derive_streams(1).local(3, 7)),
        key(rng=streams.local(4, 7)),
        key(rng=streams.local(3, 8)),
    }
    assert len(keys) == 11 and key() in keys


@pytest.mark.parametrize("name", ["mlp", "lstm"])
@pytest.mark.parametrize("other_dropout", [0.0, 0.5])
def test_the_point_of_a_model_with_another_dropout_is_not_used(
    tmp_path: Path, name: str, other_dropout: float
) -> None:
    """The weights are the same and fit, so only the key can tell the two models apart."""
    model, other = new_model(name, 0.2), new_model(name, other_dropout)
    examples = EXAMPLES[name](40)
    start, store = get_params(model), new_store("file", tmp_path)
    with pytest.raises(MemoryError):
        train(other, start, examples, StopsAfter(store, 2))
    second = StopsAfter(store, None)
    assert same(train(model, start, examples, second), train(model, start, examples, None))
    assert second.started_after == 0


def test_the_point_of_another_training_is_not_used(tmp_path: Path) -> None:
    """The training starts from the beginning and still gives the right result."""
    model, examples = new_model("mlp", 0.0), flat_examples(40)
    start, store = get_params(model), new_store("file", tmp_path)
    with pytest.raises(MemoryError):
        train(model, start, flat_examples(40, seed=9), StopsAfter(store, 2))
    second = StopsAfter(store, None)
    assert same(train(model, start, examples, second), train(model, start, examples, None))
    assert second.started_after == 0
