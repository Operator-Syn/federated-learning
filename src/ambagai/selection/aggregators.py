"""Combine the returned models into the next global model (FedAvg, Ch3 3.4.1, Eq 3.6).

    w(t + 1) = sum over s in A(t) of [ n(s) / N(t) ] * w(s, t)
    N(t)     = sum over s in A(t) of n(s)

Each returned model counts by its share of the returned training rows. With two stations returning,
n(1) = 100 and n(2) = 300, N = 100 + 300 = 400 and
w(t + 1) = (100 / 400) x w(1, t) + (300 / 400) x w(2, t).

The weights and the averaging are separate functions, so a mechanism with weights of its own (M5)
can reuse the checks and the averaging.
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
    for station in sorted(updates):
        _check_model(station, updates[station], w_global)
    if not weights:
        return [array.copy() for array in w_global]
    if set(weights) != set(updates):
        raise SelectionError(
            f"stations {sorted(weights)} have a weight but stations {sorted(updates)} sent a model"
        )
    totals = [np.zeros(array.shape, dtype=np.float64) for array in w_global]
    for station in sorted(weights):
        for total, array in zip(totals, updates[station], strict=True):
            total += weights[station] * array.astype(np.float64)
    return [
        total.astype(array.dtype, copy=False) for total, array in zip(totals, w_global, strict=True)
    ]
