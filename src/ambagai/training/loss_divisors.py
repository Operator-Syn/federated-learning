"""What the summed class-weighted loss of a batch is divided by (plan chapter 08).

Each function is one option of ``train.loss_reduction``, registered in
``ambagai.config.registry``. It gets the class weight of every row in the batch and returns the
divisor. A new option is one function here and one registry entry.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

# The class weight of every row in a batch -> the divisor of the batch's summed loss.
LossDivisor = Callable[[torch.Tensor], torch.Tensor | int]


def row_count(row_weights: torch.Tensor) -> int:
    """Divide by the number of rows (registry ``rows``, the default).

    Args:
        row_weights: The class weight of every row in the batch.

    Returns:
        How many rows there are: weights 3 and 1 give 2.
    """
    return len(row_weights)


def weight_sum(row_weights: torch.Tensor) -> torch.Tensor:
    """Divide by the sum of the weights (registry ``weights``), as PyTorch's own mean does.

    Args:
        row_weights: The class weight of every row in the batch.

    Returns:
        Their sum: weights 3 and 1 give 4.
    """
    return row_weights.sum()
