"""The MLP, the LSTM and the model builder (plan chapter 08, T-MOD-01)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from ambagai.config.schema import ModelConfig
from ambagai.engine.seeds import derive_streams
from ambagai.models.build import build_model
from ambagai.models.inputs import InputShape
from ambagai.models.params import count_parameters, get_params, mlp_parameter_count, params_hash
from ambagai.training.predict import class_scores, predict
from tests.training_fixtures import SHAPE, flat_examples, sequence_examples

# The sizes the real feature build gives with a 3-month window.
REAL_SHAPE = InputShape(flat=83, step=13, static=48)


def config(**changes: object) -> ModelConfig:
    """The ``model`` section with some keys changed."""
    return ModelConfig.model_validate(changes)


def init(seed: int = 0) -> np.random.Generator:
    """A fresh ``model_init`` stream."""
    return derive_streams(seed).model_init


def test_mlp_layers_follow_the_plan() -> None:
    """Linear 83 to 64, ReLU, 64 to 32, ReLU, 32 to 3; no dropout or batch normalization."""
    layers = [
        m for m in build_model(config(), REAL_SHAPE, init()).modules() if not list(m.children())
    ]
    assert [type(layer) for layer in layers] == [nn.Linear, nn.ReLU, nn.Linear, nn.ReLU, nn.Linear]
    widths = [(m.in_features, m.out_features) for m in layers if isinstance(m, nn.Linear)]
    assert widths == [(83, 64), (64, 32), (32, 3)]


def test_hidden_sizes_come_from_the_config() -> None:
    """Every hidden-layer choice of the tuning grid builds with its own size."""
    for hidden in ([32, 16], [128, 64], [8]):
        model = build_model(config(mlp={"hidden": hidden}), REAL_SHAPE, init())
        assert count_parameters(model) == mlp_parameter_count(83, hidden, 3)


def test_lstm_layers_follow_the_plan() -> None:
    """One LSTM layer of 32 units; its output layer reads 32 + 48 = 80 numbers."""
    model = build_model(config(name="lstm"), REAL_SHAPE, init())
    lstm = next(m for m in model.modules() if isinstance(m, nn.LSTM))
    linear = next(m for m in model.modules() if isinstance(m, nn.Linear))
    assert (lstm.input_size, lstm.hidden_size, lstm.num_layers) == (13, 32, 1)
    assert (linear.in_features, linear.out_features) == (80, 3)


def test_model_sizes_with_the_real_inputs() -> None:
    """MLP 7,555 parameters. LSTM 4 x (32 x 45 + 64) = 6,016, plus 80 x 3 + 3 = 243: 6,259."""
    assert count_parameters(build_model(config(), REAL_SHAPE, init())) == 7555
    assert count_parameters(build_model(config(name="lstm"), REAL_SHAPE, init())) == 6259


def test_forward_shapes_for_both_views() -> None:
    """Five rows give five rows of three scores; the LSTM also reads six months."""
    mlp = build_model(config(), SHAPE, init())
    assert mlp.input_kind == "flat"
    assert mlp(torch.zeros(5, 4)).shape == (5, 3)
    lstm = build_model(config(name="lstm"), SHAPE, init())
    assert lstm.input_kind == "sequence"
    for window in (3, 6):
        assert lstm(torch.zeros(5, window, 3), torch.zeros(5, 2)).shape == (5, 3)


def test_stacked_lstm_layers_read_the_top_one() -> None:
    """With two layers the scores come from the top layer after the last month."""
    model = build_model(config(name="lstm", lstm={"num_layers": 2}), SHAPE, init())
    lstm = next(m for m in model.modules() if isinstance(m, nn.LSTM))
    linear = next(m for m in model.modules() if isinstance(m, nn.Linear))
    months, static = torch.rand(4, 3, 3), torch.rand(4, 2)
    top_layer, _ = lstm(months)  # the top layer's state after every month
    expected = linear(torch.cat([top_layer[:, -1], static], dim=1))
    assert torch.allclose(model(months, static), expected)


def test_lstm_uses_the_month_order_and_the_static_block() -> None:
    """Reversing the months or changing a static value changes the scores."""
    lstm = build_model(config(name="lstm"), SHAPE, init())
    months, static = torch.arange(9.0).reshape(1, 3, 3), torch.zeros(1, 2)
    scores = lstm(months, static)
    assert not torch.equal(scores, lstm(months.flip(1), static))
    assert not torch.equal(scores, lstm(months, static + 1))


@pytest.mark.parametrize("name", ["mlp", "lstm"])
def test_starting_weights_depend_on_the_seed_only(name: str) -> None:
    """The same seed gives the same weights whatever torch drew before; another seed does not."""
    first = build_model(config(name=name), SHAPE, init(3))
    torch.rand(100)
    again = build_model(config(name=name), SHAPE, init(3))
    other = build_model(config(name=name), SHAPE, init(4))
    assert params_hash(get_params(first)) == params_hash(get_params(again))
    assert params_hash(get_params(first)) != params_hash(get_params(other))


def test_building_a_model_leaves_torch_random_numbers_alone() -> None:
    """The next number torch draws is the one it would have drawn anyway."""
    torch.manual_seed(5)
    expected = torch.rand(3)
    torch.manual_seed(5)
    build_model(config(), SHAPE, init())
    assert torch.equal(torch.rand(3), expected)


def test_prediction_ignores_dropout_and_names_the_highest_score() -> None:
    """With dropout on, two predictions still agree, and each is the level with the top score."""
    for name, examples in (("mlp", flat_examples(20)), ("lstm", sequence_examples(20))):
        model = build_model(config(name=name, dropout=0.5), SHAPE, init())
        model.train()
        first = predict(model, examples)
        assert first.tolist() == predict(model, examples).tolist()
        scores = model(*(torch.from_numpy(values) for values in examples.inputs))
        assert first.tolist() == scores.argmax(dim=1).tolist()
        # torch runs the LSTM through another routine without gradients, so rounding may differ
        assert np.allclose(class_scores(model, examples), scores.detach().numpy(), atol=1e-6)


@pytest.mark.parametrize("name", ["mlp", "lstm"])
def test_prediction_of_no_rows_is_empty(name: str) -> None:
    """A station without records gives an empty answer, not an error."""
    examples = flat_examples(0) if name == "mlp" else sequence_examples(0)
    model = build_model(config(name=name), SHAPE, init())
    assert predict(model, examples).shape == (0,)
    assert class_scores(model, examples).shape == (0, 3)


def test_input_sizes_come_from_the_feature_metadata() -> None:
    """The sizes are the lengths of the three name lists; a missing or empty list is named."""
    meta = {"flat_features": ["a", "b"], "sequence_step_features": ["p"], "static_features": ["m"]}
    assert InputShape.from_feature_meta(meta) == InputShape(flat=2, step=1, static=1)
    with pytest.raises(ValueError, match="static_features"):
        InputShape.from_feature_meta({k: v for k, v in meta.items() if k != "static_features"})
    with pytest.raises(ValueError, match="flat view"):
        InputShape.from_feature_meta({**meta, "flat_features": []})
