"""One set of records in the form a model trains on or predicts.

A station's training records, the pooled training records and the pooled validation records are
all :class:`Examples`. Building one checks it, so a bad value stops the run here with the name of
the data, instead of turning into a model full of NaN some rounds later.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ambagai.data.labels import CLASS_NAMES

N_CLASSES = len(CLASS_NAMES)


class ExamplesError(ValueError):
    """A set of records cannot be used; the message names the set and the problem."""


# ----------------------------------------------------------------------------- checks
def _as_inputs(name: str, values: np.ndarray) -> np.ndarray:
    """Copy one input array to float32 and check its values.

    Args:
        name: The set of records, for the message.
        values: The input array.

    Returns:
        A float32 copy.

    Raises:
        ExamplesError: when a value is not a finite number.
    """
    try:
        # A number too large for float32 becomes infinite here and is refused just below.
        with np.errstate(over="ignore"):
            inputs = np.array(values, dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise ExamplesError(f"{name}: an input is not a number ({error})") from error
    # nonzero gives the position of every bad value; the first axis is its row
    bad_rows = np.unique(np.nonzero(~np.isfinite(inputs))[0])
    if bad_rows.size:
        raise ExamplesError(
            f"{name}: {bad_rows.size} rows have inputs that are missing or not finite "
            f"(first at row {bad_rows[0]}); build the features again"
        )
    return inputs


def _as_labels(name: str, values: np.ndarray) -> np.ndarray:
    """Copy the labels to int64 and check that each is a level code.

    Args:
        name: The set of records, for the message.
        values: The labels.

    Returns:
        An int64 copy.

    Raises:
        ExamplesError: when a label is missing or not 0, 1 or 2.
    """
    try:
        numbers = np.array(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ExamplesError(f"{name}: a label is missing or not a number") from error
    if numbers.ndim != 1:
        raise ExamplesError(f"{name}: labels must be one column, got shape {numbers.shape}")
    # Checked as floats first: converting a NaN or 1.5 to a whole number would hide it.
    if not np.all(np.isin(numbers, range(N_CLASSES))):
        raise ExamplesError(
            f"{name}: labels must all be filled in and level codes 0 to {N_CLASSES - 1} "
            f"({', '.join(CLASS_NAMES)})"
        )
    return numbers.astype(np.int64)


# ---------------------------------------------------------------------------- examples
@dataclass(frozen=True)
class Examples:
    """Inputs and labels of one set of records, checked when it is built.

    Attributes:
        name: What the records are, for messages: a station id, or "pooled validation".
        inputs: The arrays of the model's view, one row per record: ``(flat,)`` for a flat model,
            ``(sequence, static)`` for a sequence model. Stored as float32.
        labels: The level code of every record: 0 below usual, 1 usual, 2 surge. Stored as int64.
    """

    name: str
    inputs: tuple[np.ndarray, ...]
    labels: np.ndarray

    def __post_init__(self) -> None:
        """Convert the arrays and check that they belong together.

        Raises:
            ExamplesError: when an array is missing, holds a bad value or has another length.
        """
        if not self.inputs:
            raise ExamplesError(f"{self.name}: there are no input arrays")
        labels = _as_labels(self.name, self.labels)
        inputs = tuple(_as_inputs(self.name, values) for values in self.inputs)
        lengths = [len(values) for values in inputs]
        if any(length != len(labels) for length in lengths):
            raise ExamplesError(
                f"{self.name}: {len(labels)} labels, but the inputs have {lengths} rows"
            )
        # The class is frozen, so the converted copies go in through object.__setattr__.
        object.__setattr__(self, "inputs", inputs)
        object.__setattr__(self, "labels", labels)

    @property
    def n_rows(self) -> int:
        """Number of records, n(s) for a station's training records."""
        return len(self.labels)


def pool_examples(name: str, parts: Sequence[Examples]) -> Examples:
    """Put several sets under each other, in the given order.

    Args:
        name: Name of the pooled set.
        parts: The sets, for example the training records of every station.

    Returns:
        One set with all their rows: sets of 200 and 150 rows give 350.

    Raises:
        ExamplesError: when there is nothing to pool or the sets have different inputs.
    """
    if not parts:
        raise ExamplesError(f"{name}: there are no sets to pool")
    widths = {tuple(values.shape[1:] for values in part.inputs) for part in parts}
    if len(widths) > 1:
        raise ExamplesError(f"{name}: the sets have different inputs: {sorted(widths)}")
    columns = zip(*(part.inputs for part in parts), strict=True)
    return Examples(
        name=name,
        inputs=tuple(np.concatenate(arrays) for arrays in columns),
        labels=np.concatenate([part.labels for part in parts]),
    )
