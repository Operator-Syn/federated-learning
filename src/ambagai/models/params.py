"""Model parameters as plain arrays, and the model size the timing model needs.

Parameters
----------
A model's parameters travel between the server and the stations as :data:`Params`: one NumPy
array per weight or bias, in the order of ``model.parameters()``. The aggregators combine such
lists with :func:`add`, :func:`subtract` and :func:`scale`, so they need no torch. With two
stations whose first weight is 2.0 and 4.0 and equal shares, the new weight is

    0.5 * 2.0 + 0.5 * 4.0 = 1.0 + 2.0 = 3.0

:func:`params_hash` gives a list one short fingerprint, so two runs can be compared exactly.

Model size
----------
``timing.model_size`` (Ch3 3.4.9) is the number of bytes a station uploads or downloads per
round: ``n_parameters * 4`` (float32). A config cannot know ``n_parameters`` when it is parsed,
because the input dimension comes from the built features, so the size is *derived* once a model
exists::

    n = count_parameters(model)                     # or mlp_parameter_count(input_dim, ...)
    cfg = cfg.with_model_size(n)                    # sets timing.model_size = model_size_bytes(n)

This module is deliberately free of torch imports, because the config schema imports it:
the functions only duck-type ``model.parameters()``, and :func:`set_params` imports torch when it
is called.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

if TYPE_CHECKING:
    from torch import nn

BYTES_PER_PARAMETER = 4  # float32

# One array per weight or bias, in the order of ``model.parameters()``.
Params = list[np.ndarray]


class ParamsError(ValueError):
    """Two parameter lists do not fit together, or one holds unusable values."""


class _HasNumel(Protocol):
    """Anything that can say how many numbers it holds, like a tensor."""

    def numel(self) -> int:
        """Return the number of values."""
        ...


class _HasParameters(Protocol):
    """Anything with a ``parameters()`` method, like a ``torch.nn.Module``."""

    def parameters(self) -> Iterable[_HasNumel]:
        """Return the weights and biases."""
        ...


# ------------------------------------------------------------------------------- model size
def model_size_bytes(n_parameters: int) -> int:
    """Return the serialized size in bytes of a model with ``n_parameters`` float32 weights.

    Args:
        n_parameters: Number of weights and biases.

    Returns:
        ``n_parameters * 4``.

    Raises:
        TypeError: when the count is not an int.
        ValueError: when the count is below 1.
    """
    if isinstance(n_parameters, bool) or not isinstance(n_parameters, int):
        raise TypeError(f"n_parameters must be an int, got {type(n_parameters).__name__}")
    if n_parameters < 1:
        raise ValueError(f"n_parameters must be >= 1, got {n_parameters}")
    return n_parameters * BYTES_PER_PARAMETER


def count_parameters(model: Any) -> int:
    """Count the parameters of a model exposing ``parameters()`` (e.g. a ``torch.nn.Module``).

    Args:
        model: The model.

    Returns:
        The number of weights and biases, the ``n_parameters`` of the timing model's B.
    """
    holder: _HasParameters = model
    return sum(int(p.numel()) for p in holder.parameters())


def mlp_parameter_count(input_dim: int, hidden: Sequence[int], n_classes: int) -> int:
    """Parameters of a fully connected net ``input_dim -> hidden... -> n_classes`` with biases.

    A layer from a to b units has a * b weights and b biases. With 10 inputs, hidden layers of 64
    and 32 and 3 classes that is 10 x 64 + 64 = 704, then 64 x 32 + 32 = 2,080, then
    32 x 3 + 3 = 99, together 2,883.

    Args:
        input_dim: Number of inputs. It must come from the real feature matrix; it is never
            defaulted here.
        hidden: Hidden layer sizes.
        n_classes: Number of outputs.

    Returns:
        The number of weights and biases.

    Raises:
        ValueError: when ``input_dim`` is below 1.
    """
    if input_dim < 1:
        raise ValueError(f"input_dim must be >= 1, got {input_dim}")
    widths = [input_dim, *hidden, n_classes]
    return sum(a * b + b for a, b in zip(widths[:-1], widths[1:], strict=True))


# ----------------------------------------------------------------------- reading and writing
def get_params(model: nn.Module) -> Params:
    """Copy a model's parameters out as arrays.

    Args:
        model: The model to read, on any device.

    Returns:
        One array per weight or bias. They are copies: training the model further does not
        change them.
    """
    return [p.detach().cpu().numpy().copy() for p in model.parameters()]


def set_params(model: nn.Module, params: Params) -> None:
    """Load parameters into a model, in place.

    Everything is checked before the first value is written, so a refused list leaves the model
    as it was.

    Args:
        model: The model to write to.
        params: One array per weight or bias, as :func:`get_params` returns them.

    Raises:
        ParamsError: when the shapes do not fit the model or a value is not a finite number.
    """
    _check_same_shapes([tuple(t.shape) for t in model.parameters()], params, "the model")
    if not is_finite(params):
        raise ParamsError("the parameters to load hold NaN or infinite values")
    load_params(model, params)


def load_params(model: nn.Module, params: Params) -> None:
    """Load parameters into a model as they are, NaN and infinite values included.

    Only for going on with a training that was saved. Everything else uses :func:`set_params`,
    which refuses such values.

    Args:
        model: The model to write to.
        params: One array per weight or bias.

    Raises:
        ParamsError: when the shapes do not fit the model.
    """
    import torch  # here, not at the top: the config layer imports this module without torch

    targets = list(model.parameters())
    _check_same_shapes([tuple(t.shape) for t in targets], params, "the model")
    with torch.no_grad():
        for target, values in zip(targets, params, strict=True):
            target.copy_(torch.tensor(values))


# -------------------------------------------------------------------------------- checks
def _check_same_shapes(expected: Sequence[tuple[int, ...]], params: Params, owner: str) -> None:
    """Check that a parameter list has the expected arrays.

    Args:
        expected: The shape each array must have.
        params: The list to check.
        owner: Where the expected shapes come from, for the message.

    Raises:
        ParamsError: when the number of arrays or one shape differs.
    """
    if len(params) != len(expected):
        raise ParamsError(f"got {len(params)} parameter arrays, but {owner} has {len(expected)}")
    for index, (shape, values) in enumerate(zip(expected, params, strict=True)):
        if values.shape != shape:
            raise ParamsError(
                f"parameter array {index} has shape {values.shape}, but {owner} has {shape} there"
            )


def is_finite(params: Params) -> bool:
    """Say whether every value is a normal number, neither NaN nor infinite.

    One bad value would spread to every station through the average, so the round loop asks this
    about every returned update before it is combined.

    Args:
        params: The parameters.

    Returns:
        True when every value is finite.
    """
    return all(bool(np.isfinite(values).all()) for values in params)


# ---------------------------------------------------------------------------- arithmetic
def _combine(
    left: Params, right: Params, operation: Callable[[np.ndarray, np.ndarray], np.ndarray]
) -> Params:
    """Apply an operation to two parameter lists, array by array.

    Args:
        left: The first list.
        right: The second list, with the same shapes.
        operation: What to do with each pair of arrays.

    Returns:
        A new list.

    Raises:
        ParamsError: when the lists do not have the same shapes.
    """
    _check_same_shapes([values.shape for values in left], right, "the other list")
    return [operation(a, b) for a, b in zip(left, right, strict=True)]


def add(left: Params, right: Params) -> Params:
    """Add two parameter lists: 1.5 and 2.0 give 3.5.

    Args:
        left: The first list.
        right: The second list, with the same shapes.

    Returns:
        A new list with ``left + right``.

    Raises:
        ParamsError: when the lists do not have the same shapes.
    """
    return _combine(left, right, np.add)


def subtract(left: Params, right: Params) -> Params:
    """Subtract one parameter list from another: 3.5 and 2.0 give 1.5.

    A station's change to the model is ``subtract(returned, sent)``.

    Args:
        left: The list to subtract from.
        right: The list to take away, with the same shapes.

    Returns:
        A new list with ``left - right``.

    Raises:
        ParamsError: when the lists do not have the same shapes.
    """
    return _combine(left, right, np.subtract)


def scale(params: Params, factor: float) -> Params:
    """Multiply every value by one number: 3.0 times 0.25 gives 0.75.

    Args:
        params: The parameters.
        factor: The number, for example a station's share of the returned training rows.

    Returns:
        A new list, in the same precision as ``params``.
    """
    # A NumPy float64 factor would turn float32 arrays into float64; a Python float does not.
    plain = float(factor)
    return [values * plain for values in params]


def distance(left: Params, right: Params) -> float:
    """Say how far two parameter lists are apart, as one number.

        distance = sqrt( (l1 - r1)^2 + (l2 - r2)^2 + ... )

    With the values 4 and 6 against 1 and 2 the differences are 3 and 4, so the distance is
    sqrt(9 + 16) = 5. The log uses it for how much a station changed the model it received.

    Args:
        left: The first list.
        right: The second list, with the same shapes.

    Returns:
        The distance; NaN or infinite when a value is.

    Raises:
        ParamsError: when the lists do not have the same shapes.
    """
    # A broken update may hold infinite values. They are meant to show in the result, not to warn.
    with np.errstate(over="ignore", invalid="ignore"):
        squares = [
            float(np.square(values.astype(np.float64)).sum()) for values in subtract(left, right)
        ]
    return math.sqrt(sum(squares))


# --------------------------------------------------------------------------- fingerprint
def params_hash(params: Params) -> str:
    """Return one fingerprint of all the values, for comparing two runs exactly.

    The shapes and the bytes of every array go through SHA-256, in order. A change in the last
    bit of one weight gives another fingerprint.

    Args:
        params: The parameters.

    Returns:
        The SHA-256 as 64 hexadecimal digits.
    """
    digest = hashlib.sha256()
    for values in params:
        digest.update(repr(values.shape).encode())
        # A fixed type and byte order, so the same values give the same digest on any machine.
        digest.update(np.ascontiguousarray(values, dtype="<f4").tobytes())
    return digest.hexdigest()
