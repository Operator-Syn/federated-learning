"""Parameter helpers (plan chapter 08, T-MOD-02)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from ambagai.config.schema import ModelConfig, ResolvedConfig
from ambagai.engine.seeds import derive_streams
from ambagai.models.base import Classifier
from ambagai.models.build import build_model
from ambagai.models.params import (
    Params,
    ParamsError,
    add,
    count_parameters,
    get_params,
    is_finite,
    params_hash,
    scale,
    set_params,
    subtract,
)
from tests.training_fixtures import SHAPE


def new_model(name: str = "mlp", seed: int = 0) -> Classifier:
    """Build a small model from a seed's ``model_init`` stream."""
    return build_model(ModelConfig(name=name), SHAPE, derive_streams(seed).model_init)


def small(*values: float) -> Params:
    """A parameter list with one float32 array."""
    return [np.array(values, dtype=np.float32)]


@pytest.mark.parametrize("name", ["mlp", "lstm"])
def test_params_round_trip_between_two_models(name: str) -> None:
    """Loading model A's parameters into model B makes them identical, bit for bit."""
    source, target = new_model(name, seed=1), new_model(name, seed=2)
    assert params_hash(get_params(source)) != params_hash(get_params(target))
    set_params(target, get_params(source))
    assert params_hash(get_params(source)) == params_hash(get_params(target))


def test_params_are_copies_in_both_directions() -> None:
    """Changing a list never changes the model it came from or went into."""
    model = new_model()
    params = get_params(model)
    before = params_hash(params)
    params[0][:] = 9.0
    assert params_hash(get_params(model)) == before
    loaded = get_params(model)
    set_params(model, loaded)
    loaded[0][:] = 9.0
    assert params_hash(get_params(model)) == before


def test_averaging_two_copies_returns_the_model() -> None:
    """Half of a model plus half of its copy is the model again, exactly."""
    params = get_params(new_model())
    average = add(scale(params, 0.5), scale(params, 0.5))
    assert params_hash(average) == params_hash(params)


def test_arithmetic_on_hand_numbers() -> None:
    """1.5 + 2 = 3.5; 3.5 - 2 = 1.5; and 100 and 300 rows give 0.25 x 1 + 0.75 x 5 = 4."""
    assert add(small(1.5), small(2.0))[0].tolist() == [3.5]
    assert subtract(small(3.5), small(2.0))[0].tolist() == [1.5]
    assert add(scale(small(1.0), 0.25), scale(small(5.0), 0.75))[0].tolist() == [4.0]


def test_arithmetic_leaves_its_inputs_and_the_precision_alone() -> None:
    """A NumPy float64 share does not turn float32 parameters into float64."""
    params = small(1.0, 2.0)
    scaled = scale(params, np.float64(1) / 3)  # type: ignore[arg-type]
    assert scaled[0].dtype == np.float32
    assert params[0].tolist() == [1.0, 2.0]


def test_lists_that_do_not_fit_are_refused() -> None:
    """Another number of arrays or another shape stops, instead of broadcasting."""
    with pytest.raises(ParamsError, match="2 parameter arrays"):
        add(small(1.0), [*small(1.0), *small(1.0)])
    with pytest.raises(ParamsError, match=r"array 0 has shape \(1,\)"):
        subtract(small(1.0, 2.0), small(1.0))
    with pytest.raises(ParamsError, match="the model has"):
        set_params(new_model("mlp"), get_params(new_model("lstm")))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_values_never_reach_a_model(bad: float) -> None:
    """The model keeps its old parameters when one new value is not a finite number."""
    model = new_model()
    before = params_hash(get_params(model))
    params = scale(get_params(model), 2.0)
    params[-1][0] = bad
    assert not is_finite(params)
    with pytest.raises(ParamsError, match="NaN or infinite"):
        set_params(model, params)
    assert params_hash(get_params(model)) == before
    assert is_finite(get_params(model))


def test_hash_sees_the_smallest_change_and_the_shape() -> None:
    """The last bit of one value, or the same values in another shape, give another hash."""
    params = small(1.0, 2.0)
    nudged = [np.nextafter(params[0], np.float32(9), dtype=np.float32)]
    assert params_hash(params) == params_hash(small(1.0, 2.0))
    assert params_hash(params) != params_hash(nudged)
    assert params_hash(params) != params_hash([params[0].reshape(2, 1)])


def test_hash_sees_the_order_of_values_and_arrays_but_not_the_byte_order() -> None:
    """Swapped numbers or swapped layers are another model; big-endian storage is the same one."""
    params = [*small(1.0, 2.0), *small(3.0, 4.0)]
    assert params_hash(params) != params_hash([*small(2.0, 1.0), *small(3.0, 4.0)])
    assert params_hash(params) != params_hash(params[::-1])
    assert params_hash(params) == params_hash([values.astype(">f4") for values in params])


def test_parameter_count_sets_the_timing_model_size() -> None:
    """B is 4 bytes per parameter: 4 inputs give 320 + 2,080 + 99 = 2,499 x 4 = 9,996 bytes."""
    n_parameters = count_parameters(new_model("mlp"))
    assert n_parameters == (4 * 64 + 64) + (64 * 32 + 32) + (32 * 3 + 3) == 2499
    assert ResolvedConfig().with_model_size(n_parameters).timing.model_size == 9996


def test_params_module_imports_without_torch() -> None:
    """The config layer imports this module, so it must not load torch."""
    code = "import sys, ambagai.models.params; raise SystemExit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-I", "-c", code]).returncode == 0
