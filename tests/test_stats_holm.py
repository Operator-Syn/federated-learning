"""Holm's correction against statsmodels, and the families of tests (T-STAT-03, 04)."""

from __future__ import annotations

import numpy as np
import pytest
from statsmodels.stats.multitest import multipletests

from ambagai.stats.families import sort_into_families
from ambagai.stats.holm import adjust


def test_a_correction_by_hand() -> None:
    """3 x 0.01, then 2 x 0.03, then 1 x 0.04, which is raised to the 0.06 before it."""
    assert adjust([0.04, 0.01, 0.03]) == pytest.approx([0.06, 0.03, 0.06])
    assert adjust([0.5, 0.9]) == [1.0, 1.0]
    assert adjust([0.02]) == [0.02] and adjust([]) == []


@pytest.mark.parametrize("m", [1, 2, 16, 21, 40])
def test_the_same_as_statsmodels(m: int) -> None:
    """Also with p values that are equal, which the exact test gives often."""
    rng = np.random.default_rng(m)
    for scale in (1.0, 0.05):
        for _ in range(20):
            values = np.round(rng.random(m) * scale, 3)
            wanted = multipletests(values, alpha=0.05, method="holm")
            found = adjust(values.tolist())
            assert found == pytest.approx(wanted[1].tolist())
            # A value of exactly 0.05 can fall on either side by its last digit.
            clear = np.abs(np.asarray(found) - 0.05) > 1e-9
            assert np.array_equal((np.asarray(found) <= 0.05)[clear], wanted[0][clear])


@pytest.mark.parametrize("wrong", [[0.1, float("nan")], [-0.1], [1.1]])
def test_a_missing_p_is_not_left_out(wrong: list[float]) -> None:
    """A smaller family would make the others look better."""
    with pytest.raises(ValueError, match="from 0 to 1"):
        adjust(wrong)


def test_one_family_or_one_for_every_measure() -> None:
    """Two scenarios with two measures: four tests together, or two and two."""
    metrics = ["min_u", "overall_test_ba"] * 2
    assert sort_into_families("exp3", metrics, "per_experiment") == {"exp3": [0, 1, 2, 3]}
    assert sort_into_families("exp3", metrics, "per_metric") == {
        "exp3, min_u": [0, 2],
        "exp3, overall_test_ba": [1, 3],
    }
