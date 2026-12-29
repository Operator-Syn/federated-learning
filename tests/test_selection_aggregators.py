"""The two ways to combine returned models: FedAvg (T-SEL-03) and weighted changes (T-SEL-04)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ambagai.selection.aggregators import add_weighted_changes, fedavg_weights, weighted_average
from ambagai.selection.base import Params, SelectionError

SHAPES = [(4, 3), (3,), (3, 2), (2,)]


def made_up_model(seed: int) -> Params:
    """A small model of two layers with random float32 values."""
    rng = np.random.default_rng(seed)
    return [rng.normal(size=shape).astype(np.float32) for shape in SHAPES]


def assert_same_bytes(first: Params, second: Params) -> None:
    """Both models hold exactly the same numbers, types and shapes."""
    assert [a.dtype for a in first] == [b.dtype for b in second]
    assert [a.shape for a in first] == [b.shape for b in second]
    assert [a.tobytes() for a in first] == [b.tobytes() for b in second]


# ------------------------------------------------------------------------------------ weights
def test_weights_are_the_shares_of_the_returned_rows() -> None:
    """The plan's example: 100 and 300 rows give 100 / 400 and 300 / 400."""
    assert fedavg_weights(np.array([100, 999, 300]), [0, 2]) == {0: 0.25, 2: 0.75}


def test_weights_add_up_to_one() -> None:
    """200 random sets of returned stations out of 47."""
    rng = np.random.default_rng(0)
    n_train = rng.integers(1, 260, size=47)
    for size in rng.integers(1, 48, size=200):
        weights = fedavg_weights(n_train, rng.permutation(47)[:size].tolist())
        assert len(weights) == size
        assert math.fsum(weights.values()) == pytest.approx(1.0, abs=1e-12)


def test_nobody_returned_and_nobody_with_rows_both_give_no_weight() -> None:
    """N(t) is 0 in both cases, and nothing is divided by it."""
    assert fedavg_weights(np.array([5, 0, 0]), []) == {}
    assert fedavg_weights(np.array([5, 0, 0]), [1, 2]) == {}


def test_a_station_without_rows_weighs_nothing_beside_the_others() -> None:
    """0 / 5 = 0 for the station without rows and 5 / 5 = 1 for the other."""
    assert fedavg_weights(np.array([5, 0]), [0, 1]) == {0: 1.0, 1: 0.0}


@pytest.mark.parametrize("returned", [[-1], [3], [0, 0]])
def test_an_unknown_or_repeated_station_is_refused(returned: list[int]) -> None:
    """-1 must not mean the last station, and a station counts once."""
    with pytest.raises(SelectionError):
        fedavg_weights(np.array([5, 1, 2]), returned)


# ---------------------------------------------------------------------------------- averaging
def test_the_hand_example_of_the_plan() -> None:
    """0.25 x 1 + 0.75 x 5 = 4, in every value of every layer."""
    ones, fives = ([np.full(shape, v, np.float32) for shape in SHAPES] for v in (1, 5))
    average = weighted_average(made_up_model(0), {0: ones, 1: fives}, {0: 0.25, 1: 0.75})
    assert_same_bytes(average, [np.full(shape, 4, np.float32) for shape in SHAPES])


def test_one_returned_model_comes_back_unchanged() -> None:
    """Its weight is n / n = 1, bit for bit."""
    model = made_up_model(1)
    weights = fedavg_weights(np.array([7, 3]), [1])
    assert_same_bytes(weighted_average(made_up_model(0), {1: model}, weights), model)


def test_averaging_copies_of_one_model_gives_that_model() -> None:
    """Bit for bit for any row counts, because the sum is rounded only once."""
    model = made_up_model(2)
    rng = np.random.default_rng(3)
    for _ in range(50):
        n_train = rng.integers(1, 260, size=15)
        weights = fedavg_weights(n_train, range(15))
        average = weighted_average(made_up_model(0), dict.fromkeys(range(15), model), weights)
        assert_same_bytes(average, model)


def test_the_average_matches_a_plain_calculation() -> None:
    """Against NumPy's own weighted average of the stacked models."""
    n_train = np.array([12, 250, 3, 77])
    updates = {station: made_up_model(10 + station) for station in range(4)}
    average = weighted_average(made_up_model(0), updates, fedavg_weights(n_train, range(4)))
    for layer, got in enumerate(average):
        stacked = np.stack([updates[station][layer].astype(float) for station in range(4)])
        expected = np.average(stacked, axis=0, weights=n_train)
        np.testing.assert_allclose(got, expected, rtol=1e-6)


def test_the_order_of_return_changes_nothing() -> None:
    """The same stations in another order give the same bytes."""
    n_train = np.array([12, 250, 3, 77])
    updates = {station: made_up_model(10 + station) for station in range(4)}
    backwards = dict(reversed(updates.items()))
    first = weighted_average(made_up_model(0), updates, fedavg_weights(n_train, [0, 1, 2, 3]))
    again = weighted_average(made_up_model(0), backwards, fedavg_weights(n_train, [2, 3, 1, 0]))
    assert_same_bytes(first, again)


def test_the_order_of_the_weights_changes_nothing() -> None:
    """Adding numbers of very different sizes in another order can change the last digits."""
    rng = np.random.default_rng(0)
    updates = {s: [rng.normal(size=500) * 10.0**s] for s in range(6)}
    weights = {s: (s + 1) / 21 for s in range(6)}
    backwards = dict(reversed(weights.items()))
    model = [np.zeros(500)]
    assert_same_bytes(
        weighted_average(model, updates, weights), weighted_average(model, updates, backwards)
    )


def test_an_empty_round_carries_the_model_over() -> None:
    """w(t + 1) = w(t) bit for bit, in arrays of its own."""
    model = made_up_model(4)
    carried = weighted_average(model, {}, {})
    assert_same_bytes(carried, model)
    assert not any(np.shares_memory(a, b) for a, b in zip(carried, model, strict=True))


def test_a_round_where_only_stations_without_rows_returned_carries_the_model_over() -> None:
    """N(t) = 0, so there is nothing to average although a model came back."""
    model = made_up_model(4)
    weights = fedavg_weights(np.array([5, 0]), [1])
    assert_same_bytes(weighted_average(model, {1: made_up_model(5)}, weights), model)


def test_the_inputs_are_left_alone() -> None:
    """Averaging changes neither the global model nor a returned one."""
    model, update = made_up_model(6), made_up_model(7)
    weighted_average(model, {0: update, 1: model}, {0: 0.5, 1: 0.5})
    assert_same_bytes(model, made_up_model(6))
    assert_same_bytes(update, made_up_model(7))


# --------------------------------------------------------------------------- weighted changes
def test_weighted_changes_by_hand() -> None:
    """One parameter at 2; stations send 3 and 6 with weights 0.5 and 0.25: 2 + 0.5 + 1 = 3.5."""
    new = add_weighted_changes(
        [np.array([2.0])], {0: [np.array([3.0])], 4: [np.array([6.0])]}, {0: 0.5, 4: 0.25}
    )
    assert new[0].tolist() == [3.5]


def test_weights_that_add_up_to_1_give_the_average() -> None:
    """Adding the changes is then another way to write Eq 3.6."""
    model, updates = made_up_model(0), {s: made_up_model(10 + s) for s in range(4)}
    weights = fedavg_weights(np.array([12, 250, 3, 77]), range(4))
    changed = add_weighted_changes(model, updates, weights)
    for got, expected in zip(changed, weighted_average(model, updates, weights), strict=True):
        np.testing.assert_allclose(got, expected, rtol=1e-6)


def test_the_order_of_return_changes_nothing_for_weighted_changes() -> None:
    """Sums of very different sizes give the same bytes in any order of return."""
    rng = np.random.default_rng(0)
    model = [np.zeros(500)]
    updates = {s: [rng.normal(size=500) * 10.0**s] for s in range(6)}
    weights = {s: (s + 1) / 7 for s in range(6)}
    first = add_weighted_changes(model, updates, weights)
    again = add_weighted_changes(
        model, dict(reversed(updates.items())), dict(reversed(weights.items()))
    )
    assert_same_bytes(first, again)


def test_a_station_that_sends_the_global_model_changes_nothing() -> None:
    """E3CS puts w(t) in place of a failed update, which is the same as leaving the station out."""
    model, update = made_up_model(0), made_up_model(1)
    without = add_weighted_changes(model, {1: update}, {1: 0.3})
    assert_same_bytes(add_weighted_changes(model, {0: model, 1: update}, {0: 9.0, 1: 0.3}), without)


def test_weighted_changes_of_nobody_carry_the_model_over() -> None:
    """w(t + 1) = w(t) bit for bit, in arrays of its own."""
    model = made_up_model(4)
    carried = add_weighted_changes(model, {}, {})
    assert_same_bytes(carried, model)
    assert not any(np.shares_memory(a, b) for a, b in zip(carried, model, strict=True))


@pytest.mark.parametrize("weights", [{}, {0: 0.5}, {0: 0.5, 1: 0.5, 2: 0.5}])
def test_weighted_changes_need_exactly_one_weight_per_model(weights: dict[int, float]) -> None:
    """A rejected station has no model here, so a weight for it stops the run (issue #70)."""
    model = made_up_model(1)
    with pytest.raises(SelectionError, match="sent a model"):
        add_weighted_changes(made_up_model(0), {0: model, 1: model}, weights)


def test_a_broken_model_never_reaches_the_weighted_changes() -> None:
    """The message names the station, as for the average."""
    broken = made_up_model(8)
    broken[0][0] = np.nan
    with pytest.raises(SelectionError, match="station 3 .*not a finite number"):
        add_weighted_changes(made_up_model(0), {3: broken}, {3: 0.5})


def test_weights_that_make_the_model_overflow_are_named() -> None:
    """A model full of infinities would be rejected at every station from then on."""
    update = {0: [np.array([1.0], np.float32)]}
    with pytest.raises(SelectionError, match="weights are too large"):
        add_weighted_changes([np.array([0.0], np.float32)], update, {0: 1e39})


@pytest.mark.parametrize("weight", [np.nan, np.inf])
def test_a_weight_that_is_no_number_is_not_called_too_large(weight: float) -> None:
    """The message names the station, because the cause is in how its weight was worked out."""
    model = made_up_model(1)
    with pytest.raises(SelectionError, match="not a finite number: station 4 has (nan|inf)$"):
        add_weighted_changes(made_up_model(0), {2: model, 4: model}, {2: 0.5, 4: weight})


# ------------------------------------------------------------------------------- bad updates
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a_value_that_is_not_a_number_never_reaches_the_average(bad: float) -> None:
    """The message names the station."""
    broken = made_up_model(8)
    broken[2][1, 0] = bad
    with pytest.raises(SelectionError, match="station 1 .*not a finite number"):
        weighted_average(made_up_model(0), {0: made_up_model(9), 1: broken}, {0: 0.5, 1: 0.5})


def test_a_model_of_another_shape_is_refused() -> None:
    """NumPy would otherwise stretch a (3,) layer over a (4, 3) one without a word."""
    with pytest.raises(SelectionError, match="station 0 has shapes"):
        weighted_average(made_up_model(0), {0: made_up_model(1)[1:]}, {0: 1.0})


def test_weights_and_models_must_name_the_same_stations() -> None:
    """A model without a weight, and a weight without a model."""
    model = made_up_model(1)
    with pytest.raises(SelectionError, match="sent a model"):
        weighted_average(made_up_model(0), {0: model, 1: model}, {0: 1.0})
    with pytest.raises(SelectionError, match="sent a model"):
        weighted_average(made_up_model(0), {0: model}, {0: 0.5, 1: 0.5})
