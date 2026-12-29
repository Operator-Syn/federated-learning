"""Combine the returned models into the next global model (Ch3 3.4.1 and 3.4.4).

FedAvg (Eq 3.6) averages the returned models:

    w(t + 1) = sum over s in A(t) of [ n(s) / N(t) ] * w(s, t)
    N(t)     = sum over s in A(t) of n(s)

Each returned model counts by its share of the returned training rows. With two stations returning,
n(1) = 100 and n(2) = 300, N = 100 + 300 = 400 and
w(t + 1) = (100 / 400) x w(1, t) + (300 / 400) x w(2, t).

A mechanism with weights of its own, which need not add up to 1, adds the changes the stations made
instead (F3AST, Eq 3.11; E3CS):

    w(t + 1) = w(t) + sum over s in A(t) of a(s) * ( w(s, t) - w(t) )

With one parameter at 2, two stations that returned 3 and 6, and the weights 0.5 and 0.25, the next
value is 2 + 0.5 x (3 - 2) + 0.25 x (6 - 2) = 2 + 0.5 + 1 = 3.5.

The weights and the averaging are separate functions, so every mechanism reuses the checks and one
of the two sums.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from ambagai.selection.base import Params, SelectionError


# ------------------------------------------------------------------------------------ weights
def _check_returned(returned: Sequence[int], n_stations: int) -> list[int]:
    """Return A(t) as plain integers after checking it.

    Without the range check a position of -1 would silently mean the last station.

    Args:
        returned: positions of the returned stations.
        n_stations: how many stations the run has.

    Returns:
        The positions in ascending order.

    Raises:
        SelectionError: when a position is not a station or is listed twice.
    """
    stations = sorted(int(station) for station in returned)
    outside = [station for station in stations if not 0 <= station < n_stations]
    if outside:
        raise SelectionError(f"returned stations {outside} are not in 0 to {n_stations - 1}")
    if len(set(stations)) != len(stations):
        raise SelectionError(f"a returned station is listed twice: {stations}")
    return stations


def fedavg_weights(n_train: np.ndarray, returned: Sequence[int]) -> dict[int, float]:
    """Return each returned station's weight n(s) / N(t).

    Args:
        n_train: n(s), training rows per station.
        returned: A(t), positions of the stations whose models arrived.

    Returns:
        Weight per returned station, adding up to 1. Empty when nobody returned, and also when the
        returned stations have no training row between them (N(t) = 0): nothing was learned in such
        a round, so there is nothing to average.

    Raises:
        SelectionError: when a returned position is not a station or is listed twice.
    """
    stations = _check_returned(returned, n_train.size)
    total = sum(int(n_train[station]) for station in stations)
    if total == 0:
        return {}
    return {station: int(n_train[station]) / total for station in stations}


# ---------------------------------------------------------------------------------- averaging
def check_senders(updates: Mapping[int, Params], returned: Sequence[int]) -> None:
    """Check that there is one model for every returned station and no other.

    Args:
        updates: the returned models by station position.
        returned: A(t).

    Raises:
        SelectionError: when the two name different stations.
    """
    if set(updates) != set(returned):
        raise SelectionError(
            f"stations {sorted(returned)} returned but stations {sorted(updates)} sent a model"
        )


def _check_model(station: int, model: Params, w_global: Params) -> None:
    """Check that a returned model can be averaged with the others.

    One value that is not a number would spread to the global model and from there to every station,
    so it stops the run in the round it appears.

    Args:
        station: the station the model came from, for the message.
        model: the returned model.
        w_global: the current global model, which has the right shapes.

    Raises:
        SelectionError: when the shapes differ or a value is not a finite number.
    """
    shapes = [array.shape for array in model]
    expected = [array.shape for array in w_global]
    if shapes != expected:
        raise SelectionError(
            f"the model returned by station {station} has shapes {shapes}, expected {expected}"
        )
    if not all(np.isfinite(array).all() for array in model):
        raise SelectionError(
            f"the model returned by station {station} holds a value that is not a finite number; "
            "its training diverged (a lower train.lr is the usual fix)"
        )


def _check_models(w_global: Params, updates: Mapping[int, Params]) -> None:
    """Check every returned model, in the order of the stations.

    Args:
        w_global: the current global model.
        updates: the returned models by station position.

    Raises:
        SelectionError: when a model has the wrong shape or a value that is not a finite number.
    """
    for station in sorted(updates):
        _check_model(station, updates[station], w_global)


def _check_weighted(weights: Mapping[int, float], updates: Mapping[int, Params]) -> None:
    """Check that exactly the stations that sent a model have a weight.

    Args:
        weights: the weight of each station.
        updates: the returned models by station position.

    Raises:
        SelectionError: when the two name different stations.
    """
    if set(weights) != set(updates):
        raise SelectionError(
            f"stations {sorted(weights)} have a weight but stations {sorted(updates)} sent a model"
        )


def _check_weights_finite(weights: Mapping[int, float]) -> None:
    """Check that every weight is a number, so that a broken one is not taken for a large one.

    Args:
        weights: the weight of each station.

    Raises:
        SelectionError: when a weight is not a finite number. The message names the stations.
    """
    broken = [station for station in sorted(weights) if not np.isfinite(weights[station])]
    if broken:
        found = ", ".join(f"station {station} has {weights[station]}" for station in broken)
        raise SelectionError(f"an averaging weight is not a finite number: {found}")


def _rounded_once(totals: Sequence[np.ndarray], w_global: Params) -> Params:
    """Turn sums in double precision into a model with the types of the global one."""
    return [
        total.astype(array.dtype, copy=False) for total, array in zip(totals, w_global, strict=True)
    ]


def weighted_average(
    w_global: Params, updates: Mapping[int, Params], weights: Mapping[int, float]
) -> Params:
    """Add up the returned models, each multiplied by its weight.

    The sum is kept in double precision and rounded once at the end, so averaging copies of one
    model gives back exactly that model. Stations are added in ascending order, so the result does
    not depend on the order in which they returned.

    Args:
        w_global: w(t), kept when there is nothing to average.
        updates: the returned models by station position.
        weights: the weight of each station. A returned station without a weight is left out only
            when no station has one (see :func:`fedavg_weights`).

    Returns:
        w(t + 1) as new arrays with the types of ``w_global``; a copy of w(t) when no station has a
        weight.

    Raises:
        SelectionError: when the weighted stations are not the ones that sent a model, or a model
            cannot be averaged.
    """
    _check_models(w_global, updates)
    if not weights:
        return [array.copy() for array in w_global]
    _check_weighted(weights, updates)
    totals = [np.zeros(array.shape, dtype=np.float64) for array in w_global]
    for station in sorted(weights):
        for total, array in zip(totals, updates[station], strict=True):
            total += weights[station] * array.astype(np.float64)
    return _rounded_once(totals, w_global)


def add_weighted_changes(
    w_global: Params, updates: Mapping[int, Params], weights: Mapping[int, float]
) -> Params:
    """Add the change each returned model made to the global model, multiplied by its weight.

    The weights need not add up to 1. A station that failed or whose update was rejected is in
    neither mapping: it changes nothing, exactly as if it had sent the current global model back.

    Like :func:`weighted_average`, the sum is kept in double precision, rounded once at the end and
    made in ascending station order.

    Args:
        w_global: w(t).
        updates: the returned models by station position.
        weights: a(s) of exactly these stations.

    Returns:
        w(t + 1) as new arrays with the types of ``w_global``; a copy of w(t) when none returned.

    Raises:
        SelectionError: when the weighted stations are not the ones that sent a model, a model
            cannot be averaged, a weight is not a finite number, or the weights are so large that
            the new model is no longer finite.
    """
    _check_models(w_global, updates)
    _check_weighted(weights, updates)
    _check_weights_finite(weights)
    before = [array.astype(np.float64) for array in w_global]
    totals = [array.copy() for array in before]
    for station in sorted(weights):
        for total, old, array in zip(totals, before, updates[station], strict=True):
            total += weights[station] * (array.astype(np.float64) - old)
    with np.errstate(over="ignore"):  # a value too large for the type is reported just below
        new = _rounded_once(totals, w_global)
    if not all(np.isfinite(array).all() for array in new):
        raise SelectionError(
            "the new global model holds a value that is not a finite number: the averaging weights "
            f"are too large (they add up to {sum(weights.values()):.3g})"
        )
    return new
