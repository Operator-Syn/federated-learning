"""Predict demand levels with a trained model."""

from __future__ import annotations

import numpy as np
import torch

from ambagai.models.base import Classifier
from ambagai.training.examples import Examples
from ambagai.training.sgd import to_tensors


def predict(model: Classifier, examples: Examples) -> np.ndarray:
    """Return the predicted level of every record: the one with the highest score.

    Args:
        model: The model, on any device. It is left in evaluation mode.
        examples: The records; their labels are not used.

    Returns:
        Level codes 0 to 2 as int64, one per record.
    """
    if examples.n_rows == 0:
        return np.empty(0, dtype=np.int64)  # an LSTM refuses a batch without rows
    device = next(model.parameters()).device
    inputs, _ = to_tensors(examples, device)
    model.eval()  # switches dropout off
    with torch.no_grad():
        return model(*inputs).argmax(dim=1).cpu().numpy()
