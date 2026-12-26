"""Checked record sets: bad data stops with the name of the set."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ambagai.training.examples import Examples, ExamplesError, pool_examples
from tests.training_fixtures import flat_examples, sequence_examples


def test_arrays_are_converted_and_copied() -> None:
    """Inputs become float32 and labels int64; the caller's arrays stay its own."""
    rows, labels = np.ones((2, 3)), np.array([0, 2], dtype=np.int8)
    examples = Examples("BHS01", (rows,), labels)
    rows[:] = 5
    assert examples.inputs[0].dtype == np.float32 and examples.labels.dtype == np.int64
    assert examples.inputs[0].max() == 1 and examples.n_rows == 2


def test_an_empty_set_is_allowed() -> None:
    """A station can have no rows; that is a fact about it, not an error."""
    assert Examples("BHS09", (np.empty((0, 3)),), np.empty(0)).n_rows == 0


@pytest.mark.parametrize("bad", [np.nan, np.inf, 1e300])
def test_a_bad_input_is_named_with_its_row(bad: float) -> None:
    """NaN, infinity and a number too large for float32 stop with the station and the row."""
    rows = np.ones((4, 3))
    rows[2, 1] = bad
    with pytest.raises(ExamplesError, match="BHS07: 1 rows .*first at row 2"):
        Examples("BHS07", (rows,), np.zeros(4))


@pytest.mark.parametrize("bad", [-1, 3, 1.5, np.nan])
def test_a_bad_label_is_refused(bad: float) -> None:
    """Only 0, 1 and 2 are levels."""
    with pytest.raises(ExamplesError, match="BHS07: labels must all be filled in and level codes"):
        Examples("BHS07", (np.ones((2, 3)),), np.array([1, bad]))


def test_missing_labels_and_text_are_refused() -> None:
    """A blank in a nullable pandas column, or text, is named instead of guessed."""
    blank = pd.array([1, None], dtype="Int64")
    with pytest.raises(ExamplesError, match="labels must all be filled in"):
        Examples("BHS07", (np.ones((2, 3)),), blank)  # type: ignore[arg-type]
    with pytest.raises(ExamplesError, match="an input is not a number"):
        Examples("BHS07", (np.array([["x"], ["y"]]),), np.zeros(2))


def test_arrays_that_do_not_belong_together_are_refused() -> None:
    """Every array needs one row per label, and there must be an array."""
    with pytest.raises(ExamplesError, match=r"2 labels, but the inputs have \[2, 3\] rows"):
        Examples("BHS07", (np.ones((2, 1)), np.ones((3, 1))), np.zeros(2))
    with pytest.raises(ExamplesError, match="no input arrays"):
        Examples("BHS07", (), np.zeros(2))
    with pytest.raises(ExamplesError, match="one column"):
        Examples("BHS07", (np.ones((2, 1)),), np.zeros((2, 1)))


def test_pooling_keeps_every_row_in_order() -> None:
    """Sets of 4, 0 and 3 rows give 7 rows, first set first, for both views."""
    for make in (flat_examples, sequence_examples):
        parts = [make(4, seed=1), make(0), make(3, seed=2)]
        pooled = pool_examples("pooled", parts)
        assert pooled.n_rows == 7
        for array, first, last in zip(pooled.inputs, parts[0].inputs, parts[2].inputs, strict=True):
            assert np.array_equal(array, np.concatenate([first, last]))
        assert pooled.labels.tolist() == [0, 1, 2, 0, 0, 1, 2]


def test_pooling_refuses_nothing_and_mixed_views() -> None:
    """An empty list, or flat rows next to sequences, cannot be pooled."""
    with pytest.raises(ExamplesError, match="no sets to pool"):
        pool_examples("pooled", [])
    with pytest.raises(ExamplesError, match="different inputs"):
        pool_examples("pooled", [flat_examples(3), sequence_examples(3)])
