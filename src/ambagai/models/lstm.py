"""The LSTM classifier over the last months of a target (Ch3 3.4.7)."""

from __future__ import annotations

from typing import ClassVar, Self

import torch
from torch import nn

from ambagai.config.schema import ModelConfig
from ambagai.models.base import Classifier
from ambagai.models.inputs import InputKind, InputShape


class LSTMClassifier(Classifier):
    """An LSTM over the months, joined with the static features (registry ``lstm``).

    The LSTM reads the W months oldest first. Its last hidden state, the summary after the most
    recent month, is put side by side with the static block (calendar month, medicine, group),
    and one linear layer turns both into the class scores. With 32 hidden units and 48 static
    features that layer has 32 + 48 = 80 inputs.

    Args:
        n_step: Fields of one month.
        n_static: Columns of the static block.
        hidden_size: Units of the LSTM.
        num_layers: LSTM layers on top of each other.
        n_classes: Demand levels.
        dropout: Share of the last hidden state switched off while training.
    """

    input_kind: ClassVar[InputKind] = "sequence"

    def __init__(
        self,
        n_step: int,
        n_static: int,
        hidden_size: int,
        num_layers: int,
        n_classes: int,
        dropout: float = 0.0,
    ) -> None:
        """Build the layers."""
        super().__init__()
        self.lstm = nn.LSTM(n_step, hidden_size, num_layers=num_layers, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size + n_static, n_classes)

    @classmethod
    def from_config(cls, config: ModelConfig, shape: InputShape) -> Self:
        """Build the LSTM with the sizes under ``model.lstm``.

        Args:
            config: The ``model`` section.
            shape: Sizes of the input views; ``step`` and ``static`` are used.

        Returns:
            A new model.
        """
        return cls(
            n_step=shape.step,
            n_static=shape.static,
            hidden_size=config.lstm.hidden_size,
            num_layers=config.lstm.num_layers,
            n_classes=config.n_classes,
            dropout=config.dropout,
        )

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        """Score a batch of sequences.

        Args:
            *inputs: The months, shape (rows, W, fields), oldest first, and the static block,
                shape (rows, static).

        Returns:
            Logits of shape (rows, classes).
        """
        sequence, static = inputs
        _, (hidden, _) = self.lstm(sequence)
        # hidden has one entry per LSTM layer; the last one is the top layer
        last = self.dropout(hidden[-1])
        return self.output(torch.cat([last, static], dim=1))
