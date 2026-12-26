"""Predict demand levels with a trained model."""

from __future__ import annotations

import numpy as np
import torch

from ambagai.models.base import Classifier
from ambagai.training.examples import N_CLASSES, Examples
from ambagai.training.sgd import to_tensors


def class_scores(model: Classifier, examples: Examples) -> np.ndarray:
    """Return the model's score for every record and level (logits, before softmax).

    Args:
        model: The model, on any device. It is left in evaluation mode.
        examples: The records; their labels are not used.

    Returns:
        A float32 array of shape (records, 3).
    """
    if examples.n_rows == 0:
        return np.empty((0, N_CLASSES), dtype=np.float32)  # an LSTM refuses a batch without rows
    device = next(model.parameters()).device
    inputs, _ = to_tensors(examples, device)
    model.eval()  # switches dropout off
    with torch.no_grad():
        return model(*inputs).cpu().numpy()


def predict(model: Classifier, examples: Examples) -> np.ndarray:
    """Return the predicted level of every record: the one with the highest score.

    Scores 0.2, 1.5 and 0.9 give level 1, usual.

    Args:
        model: The model, on any device. It is left in evaluation mode.
        examples: The records; their labels are not used.

    Returns:
        Level codes 0 to 2 as int64, one per record.
    """
    return class_scores(model, examples).argmax(axis=1)
