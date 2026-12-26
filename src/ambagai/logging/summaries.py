"""Short summaries of many numbers, for the values of an event."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def spread(values: ArrayLike) -> dict[str, float]:
    """Give the smallest, the middle and the largest of some numbers: 1, 2 and 9 give 1, 2 and 9.

    Args:
        values: at least one number.

    Returns:
        ``min``, ``median`` and ``max``.
    """
    numbers = np.asarray(values)
    return {
        "min": numbers.min().item(),
        "median": float(np.median(numbers)),
        "max": numbers.max().item(),
    }
