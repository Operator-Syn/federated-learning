"""The local trainer (plan chapter 08, T-TRN-02 and T-TRN-04)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from ambagai.config import registry as reg
from ambagai.config.schema import ModelConfig, TrainConfig
from ambagai.engine.seeds import derive_streams
from ambagai.models.base import Classifier
from ambagai.models.build import build_model
from ambagai.models.params import Params, ParamsError, get_params, is_finite, params_hash
from ambagai.training.class_weights import balanced_weights
from ambagai.training.examples import Examples
from ambagai.training.local import LocalUpdate, local_train
from ambagai.training.loss_divisors import LossDivisor, row_count, weight_sum
from ambagai.training.sgd import TrainingError, batch_loss
from tests.training_fixtures import SHAPE, flat_examples, sequence_examples

EXAMPLES = {"mlp": flat_examples, "lstm": sequence_examples}


def new_model(name: str = "mlp", **changes: object) -> Classifier:
    """A small model with the starting weights of seed 0."""
    config = ModelConfig.model_validate({"name": name, **changes})
    return build_model(config, SHAPE, derive_streams(0).model_init)


def train(
    model: Classifier,
    examples: Examples,
    start: Params | None = None,
    t: int = 1,
    **changes: object,
) -> LocalUpdate:
    """Train station 0 in round t with the default settings and some changes."""
    start = get_params(model) if start is None else start
    config = TrainConfig.model_validate(changes)
    return local_train(model, start, examples, config, derive_streams(0).local(0, t))


# ------------------------------------------------------------- the training itself
def numpy_sgd(
    start: Params, examples: Examples, orders: list[np.ndarray], reduction: str
) -> Params:
    """Train a one-hidden-layer MLP by hand, without torch.

    For each batch of 16: h = max(0, x W1 + b1), scores = h W2 + b2, p = softmax(scores). The
    gradient of the scores is (p - one-hot label) times the row's weight, divided by the batch's
    rows or by the sum of its weights, and every parameter moves by 0.1 times its gradient.

    Args:
        start: Starting parameters in torch's layout.
        examples: The records.
        orders: Row order of every epoch.
        reduction: ``rows`` or ``weights``.

    Returns:
        The parameters afterwards.
    """
    w1, b1, w2, b2 = (values.astype(np.float64) for values in start)
    (x_all,), y_all = examples.inputs, examples.labels
    weights = balanced_weights(y_all)
    for order in orders:
        for first in range(0, len(order), 16):
            rows = order[first : first + 16]
            x, y = x_all[rows], y_all[rows]
            hidden_raw = x @ w1.T + b1
            hidden = np.maximum(hidden_raw, 0)
            scores = hidden @ w2.T + b2
            p = np.exp(scores - scores.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            divisor = len(rows) if reduction == "rows" else weights[y].sum()
            grad_scores = (p - np.eye(3)[y]) * weights[y][:, None] / divisor
            grad_hidden = (grad_scores @ w2) * (hidden_raw > 0)
            w2 -= 0.1 * grad_scores.T @ hidden
            b2 -= 0.1 * grad_scores.sum(axis=0)
            w1 -= 0.1 * grad_hidden.T @ x
            b1 -= 0.1 * grad_hidden.sum(axis=0)
    return [w1, b1, w2, b2]


@pytest.mark.parametrize("reduction", ["rows", "weights"])
@pytest.mark.parametrize("n_rows", [1, 16, 17, 40])
def test_matches_sgd_worked_out_in_numpy(n_rows: int, reduction: str) -> None:
    """Two epochs in batches of 16 in the stream's order give the hand-made result.

    17 rows end in a batch of one row and 40 rows in a batch of eight. The labels are uneven,
    so the class weights count.
    """
    rows = np.random.default_rng(1).normal(size=(n_rows, SHAPE.flat))
    labels = np.where(np.arange(n_rows) % 7 == 0, 2, 1)
    examples = Examples("BHS01", (rows,), labels)
    model = new_model(mlp={"hidden": [6]})
    start = get_params(model)
    update = train(model, examples, start, lr=0.1, loss_reduction=reduction)
    stream = derive_streams(0).local(0, 1)
    orders = [stream.permutation(n_rows) for _ in range(2)]
    expected = numpy_sgd(start, examples, orders, reduction)
    for got, wanted in zip(update.params, expected, strict=True):
        assert np.allclose(got, wanted, atol=1e-5)


@pytest.mark.parametrize("name", ["mlp", "lstm"])
def test_one_epoch_lowers_the_loss_on_separable_rows(name: str) -> None:
    """A second call from the trained weights starts from a lower loss than the first."""
    model, examples = new_model(name), EXAMPLES[name](90)
    first = train(model, examples, local_epochs=1, lr=0.1)
    second = train(model, examples, first.params, local_epochs=1, lr=0.1)
    assert second.mean_loss < first.mean_loss


@pytest.mark.parametrize(("divisor", "expected"), [(row_count, 0.8), (weight_sum, 0.4)])
def test_batch_loss_by_hand(divisor: LossDivisor, expected: float) -> None:
    """Weights 3 and 1, losses 0.5 and 0.1: 1.6 / 2 rows = 0.8 and 1.6 / weight 4 = 0.4."""
    # scores that are already log-probabilities, so a row's loss is minus its label's entry
    other = [math.log(1 - math.exp(-loss)) for loss in (0.5, 0.1)]
    logits = torch.tensor([[-0.5, other[0]], [other[1], -0.1]])
    loss = batch_loss(logits, torch.tensor([0, 1]), torch.tensor([3.0, 1.0]), divisor)
    assert float(loss) == pytest.approx(expected, abs=1e-6)


def test_a_new_loss_reduction_needs_one_registry_entry() -> None:
    """A registered third option is accepted by the config and used, with no other edit."""
    model, examples = new_model(), flat_examples(40)
    start = get_params(model)
    reg.LOSS_REDUCTIONS.register("same_as_rows", "ambagai.training.loss_divisors:row_count")
    try:
        added = train(model, examples, start, loss_reduction="same_as_rows")
    finally:
        reg.LOSS_REDUCTIONS.unregister("same_as_rows")
    assert params_hash(added.params) == params_hash(train(model, examples, start).params)


def test_weights_cancel_in_a_batch_with_one_level_only_when_dividing_by_them() -> None:
    """Two surge rows of weight 5 and loss log(3): 5 x 1.0986 by rows, 1.0986 by weights."""
    logits, labels = torch.zeros(2, 3), torch.tensor([2, 2])
    weights = torch.tensor([1.0, 1.0, 5.0])
    assert float(batch_loss(logits, labels, weights, row_count)) == pytest.approx(5 * math.log(3))
    assert float(batch_loss(logits, labels, weights, weight_sum)) == pytest.approx(math.log(3))


def test_mean_loss_of_an_unweighted_model_by_hand() -> None:
    """A model with all weights 0 gives each level 1/3, so the loss is log(3) = 1.0986."""
    model, examples = new_model(), flat_examples(9)
    zeros = [np.zeros_like(values) for values in get_params(model)]
    update = train(model, examples, zeros, local_epochs=1)
    assert update.mean_loss == pytest.approx(math.log(3), abs=1e-5)
    assert update.n_rows == 9


# ------------------------------------------------------------------ determinism
@pytest.mark.parametrize("name", ["mlp", "lstm"])
@pytest.mark.parametrize("dropout", [0.0, 0.5])
def test_same_stream_gives_identical_parameters(name: str, dropout: float) -> None:
    """Neither torch's own random state nor what the model trained on before matters."""
    model, examples = new_model(name, dropout=dropout), EXAMPLES[name](40)
    start = get_params(model)
    first = train(model, examples, start)
    torch.rand(7)
    train(model, EXAMPLES[name](30, seed=5), start, t=8)
    again = train(model, examples, start)
    assert params_hash(first.params) == params_hash(again.params)
    assert first.mean_loss == again.mean_loss


def test_another_round_shuffles_differently() -> None:
    """The same station and start in round 2 end at other parameters than in round 1."""
    model, examples = new_model(), flat_examples(40)
    start = get_params(model)
    hashes = {params_hash(train(model, examples, start, t=t).params) for t in (1, 2)}
    assert len(hashes) == 2


def test_no_optimizer_state_is_carried_between_rounds() -> None:
    """With momentum on, a call after another one equals a call on a new model."""
    examples = flat_examples(40)
    used, start = new_model(), get_params(new_model())
    train(used, examples, start, t=1, momentum=0.9)
    second = train(used, examples, start, t=2, momentum=0.9)
    fresh = train(new_model(), examples, start, t=2, momentum=0.9)
    assert params_hash(second.params) == params_hash(fresh.params)


def test_the_global_model_is_not_changed() -> None:
    """The next station of the round must start from the same parameters."""
    model = new_model()
    start = get_params(model)
    before = params_hash(start)
    update = train(model, flat_examples(40), start)
    assert params_hash(start) == before != params_hash(update.params)


# --------------------------------------------------------------- unusual stations
@pytest.mark.parametrize("name", ["mlp", "lstm"])
def test_a_station_without_rows_returns_the_global_model(name: str) -> None:
    """It counts 0 rows, so it has no say in the average, and it has no loss."""
    model = new_model(name)
    start = get_params(model)
    update = train(model, EXAMPLES[name](0), start)
    assert params_hash(update.params) == params_hash(start)
    assert update.n_rows == 0 and math.isnan(update.mean_loss)


@pytest.mark.parametrize("levels", [[1], [1, 1, 1, 1], [1, 2, 1, 1], [0, 1, 1, 1]])
def test_stations_that_miss_levels_still_train(levels: list[int]) -> None:
    """One row, one level or two levels give a finite update."""
    rows = np.random.default_rng(0).normal(size=(len(levels), SHAPE.flat))
    update = train(new_model(), Examples("BHS30", (rows,), np.array(levels)))
    assert is_finite(update.params) and math.isfinite(update.mean_loss)


@pytest.mark.filterwarnings("error")
def test_a_run_away_update_is_returned_for_the_round_loop_to_reject() -> None:
    """A huge learning rate gives non-finite values, returned as they are and visible."""
    update = train(new_model(), flat_examples(200), lr=1e30, local_epochs=5)
    assert not is_finite(update.params)
    assert update.n_rows == 200


def test_a_broken_global_model_is_refused() -> None:
    """Training never starts from NaN."""
    model = new_model()
    start = get_params(model)
    start[0][0, 0] = np.nan
    with pytest.raises(ParamsError, match="NaN or infinite"):
        train(model, flat_examples(10), start)


@pytest.mark.skipif(torch.cuda.is_available(), reason="this machine has a GPU")
def test_a_missing_gpu_is_named() -> None:
    """``train.device: cuda`` without a GPU says what to change."""
    with pytest.raises(TrainingError, match="use 'cpu'"):
        train(new_model(), flat_examples(10), device="cuda")
