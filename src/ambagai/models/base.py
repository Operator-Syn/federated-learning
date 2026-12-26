"""What every model provides (plan chapters 02 and 08).

A model is a normal ``torch.nn.Module`` that also says which input view it reads. The rest of the
code calls it as ``model(*inputs)``, so training and prediction are written once and never ask
which model they hold.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar, Self

import torch
from torch import nn

from ambagai.config.schema import ModelConfig
from ambagai.models.inputs import InputKind, InputShape


class Classifier(nn.Module, ABC):
    """Base of the models behind ``model.name``.

    A subclass returns one score per demand level (logits). The highest score is the predicted
    level; softmax turns the scores into probabilities without changing their order.

    Subclasses use no batch normalization. Its running statistics are not parameters, so
    averaging the parameters of several stations would not combine them (plan chapter 08).

    Attributes:
        input_kind: ``"flat"`` or ``"sequence"``.
    """

    input_kind: ClassVar[InputKind]

    @classmethod
    @abstractmethod
    def from_config(cls, config: ModelConfig, shape: InputShape) -> Self:
        """Build the model from the ``model`` section and the input sizes.

        Args:
            config: The ``model`` section.
            shape: Sizes of the input views.

        Returns:
            A new model with PyTorch's default starting weights.
        """

    @abstractmethod
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        """Score a batch.

        Args:
            *inputs: The tensors of this model's view: ``(flat,)`` or ``(sequence, static)``.

        Returns:
            Logits of shape (rows, classes).
        """
