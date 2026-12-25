"""Model parameter accounting: the single source for ``timing.model_size``.

``timing.model_size`` (Ch3 3.4.9) is the number of bytes a station uploads or downloads per
round: ``n_parameters * 4`` (float32). A config cannot know ``n_parameters`` when it is parsed,
because the input dimension comes from the built features, so the size is *derived* once a model
exists::

    n = count_parameters(model)                     # or mlp_parameter_count(input_dim, ...)
    cfg = cfg.with_model_size(n)                    # sets timing.model_size = model_size_bytes(n)

This module is deliberately free of torch imports: ``count_parameters`` only duck-types
``model.parameters()``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, Protocol

BYTES_PER_PARAMETER = 4  # float32


class _HasNumel(Protocol):
    def numel(self) -> int: ...


class _HasParameters(Protocol):
    def parameters(self) -> Iterable[_HasNumel]: ...


def model_size_bytes(n_parameters: int) -> int:
    """Return the serialized size in bytes of a model with ``n_parameters`` float32 weights."""
    if isinstance(n_parameters, bool) or not isinstance(n_parameters, int):
        raise TypeError(f"n_parameters must be an int, got {type(n_parameters).__name__}")
    if n_parameters < 1:
        raise ValueError(f"n_parameters must be >= 1, got {n_parameters}")
    return n_parameters * BYTES_PER_PARAMETER


def count_parameters(model: Any) -> int:
    """Count the parameters of a model exposing ``parameters()`` (e.g. a ``torch.nn.Module``)."""
    holder: _HasParameters = model
    return sum(int(p.numel()) for p in holder.parameters())


def mlp_parameter_count(input_dim: int, hidden: Sequence[int], n_classes: int) -> int:
    """Parameters of a fully connected net ``input_dim -> hidden... -> n_classes`` with biases.

    ``input_dim`` must come from the real feature matrix; it is never defaulted here.
    """
    if input_dim < 1:
        raise ValueError(f"input_dim must be >= 1, got {input_dim}")
    widths = [input_dim, *hidden, n_classes]
    return sum(a * b + b for a, b in zip(widths[:-1], widths[1:], strict=True))
