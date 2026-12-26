"""Small made-up record sets shared by the model and training tests. No partner data."""

from __future__ import annotations

import numpy as np

from ambagai.models.inputs import InputShape
from ambagai.training.examples import Examples

# Small views: 4 flat columns, 3 fields per month, 2 static columns.
SHAPE = InputShape(flat=4, step=3, static=2)
WINDOW = 3


def separable_rows(n_rows: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Make flat rows whose level is easy to read off.

    Row i has level i mod 3. Its column with the same number is 2 higher than the others, plus a
    little noise.

    Args:
        n_rows: Number of rows.
        seed: Seed of the noise.

    Returns:
        The rows, shape (n_rows, 4), and their levels.
    """
    labels = np.arange(n_rows) % 3
    rows = np.random.default_rng(seed).normal(0.0, 0.1, size=(n_rows, SHAPE.flat))
    rows[np.arange(n_rows), labels] += 2.0
    return rows, labels


def flat_examples(n_rows: int, seed: int = 0, name: str = "BHS01") -> Examples:
    """Make a separable set for the MLP.

    Args:
        n_rows: Number of rows.
        seed: Seed of the noise.
        name: Name of the set.

    Returns:
        The set.
    """
    rows, labels = separable_rows(n_rows, seed)
    return Examples(name, (rows,), labels)


def sequence_examples(n_rows: int, seed: int = 0, name: str = "BHS01") -> Examples:
    """Make a separable set for the LSTM: the level shows in every month of the sequence.

    Args:
        n_rows: Number of rows.
        seed: Seed of the noise.
        name: Name of the set.

    Returns:
        The set.
    """
    rows, labels = separable_rows(n_rows, seed)
    months = np.repeat(rows[:, None, : SHAPE.step], WINDOW, axis=1)
    return Examples(name, (months, np.zeros((n_rows, SHAPE.static))), labels)
