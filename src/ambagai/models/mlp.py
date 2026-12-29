"""The multilayer perceptron, the default model (Ch3 3.4.7, Table 3.3)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar, Self

import torch
from torch import nn

from ambagai.config.schema import ModelConfig
from ambagai.models.base import Classifier
from ambagai.models.inputs import InputKind, InputShape


def _hidden_layer(n_in: int, n_out: int, dropout: float) -> list[nn.Module]:
    """Build one hidden layer: linear, ReLU and, when asked for, dropout.

    Args:
        n_in: Units before the layer.
        n_out: Units of the layer.
        dropout: Share of units switched off while training; 0 adds no dropout step.

    Returns:
        The steps in order.
    """
    steps: list[nn.Module] = [nn.Linear(n_in, n_out), nn.ReLU()]
    if dropout > 0:
        steps.append(nn.Dropout(dropout))
    return steps


class MLP(Classifier):
    """A fully connected network over the flat view (registry ``mlp``).

    With the default hidden sizes: Linear(inputs, 64), ReLU, Linear(64, 32), ReLU, Linear(32, 3).

    Args:
        n_inputs: Columns of the flat view.
        hidden: Hidden layer sizes, first to last.
        n_classes: Demand levels.
        dropout: Share of hidden units switched off while training.
    """

    input_kind: ClassVar[InputKind] = "flat"

    def __init__(
        self, n_inputs: int, hidden: Sequence[int], n_classes: int, dropout: float = 0.0
    ) -> None:
        """Build the layers."""
        super().__init__()
        widths = [n_inputs, *hidden]
        layers: list[nn.Module] = []
        for n_in, n_out in zip(widths[:-1], widths[1:], strict=True):
            layers += _hidden_layer(n_in, n_out, dropout)
        layers.append(nn.Linear(widths[-1], n_classes))
        self.layers = nn.Sequential(*layers)

    @classmethod
    def from_config(cls, config: ModelConfig, shape: InputShape) -> Self:
        """Build the MLP with the hidden sizes of ``model.mlp.hidden``.

        Args:
            config: The ``model`` section.
            shape: Sizes of the input views; only ``flat`` is used.

        Returns:
            A new model.
        """
        return cls(shape.flat, config.mlp.hidden, config.n_classes, config.dropout)

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        """Score a batch of flat rows.

        Args:
            *inputs: One tensor of shape (rows, inputs).

        Returns:
            Logits of shape (rows, classes).
        """
        (flat,) = inputs
        return self.layers(flat)
