"""The Wilcoxon signed-rank test against hand counts and against SciPy (T-STAT-02)."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pytest
from scipy import stats

from ambagai.stats.wilcoxon import NO_PAIRS, signed_rank, smallest_p

# Every sign pattern of up to 13 pairs, so SciPy's permutation test is exact as well.
EVERY_PATTERN = stats.PermutationMethod(n_resamples=2**14)


def scipys(values: Any, method: Any) -> tuple[float, float]:
    """The p value and the statistic of SciPy, whose type stubs lack both and this method."""
    found: Any = stats.wilcoxon(values, method=method)
    return float(found.pvalue), float(found.statistic)


def test_a_p_value_by_hand() -> None:
    """Ranks 1, 2, 3 up and 4 down: 7 of 16 patterns have a sum of at most 4."""
    found = signed_rank([1.0, 2.0, 3.0, -4.0])
    assert (found.w_plus, found.w_minus, found.n_used) == (6, 4, 4)
    assert found.p == 2 * 7 / 16


def test_ten_seeds_that_agree_give_the_smallest_p() -> None:
    """2 of 1,024 patterns. This number limits how many tests a family can have."""
    for sign in (1, -1):
        found = signed_rank([sign * step for step in range(1, 11)])
        assert found.p == found.smallest_p == smallest_p(10) == 2 / 1024
    assert signed_rank([-1, *range(2, 11)]).p == 4 / 1024


@pytest.mark.parametrize("n", [1, 2, 5, 9, 10, 11, 30])
def test_the_same_as_scipys_exact_test(n: int) -> None:
    """Without ties and zeros, for many made-up sets of differences."""
    rng = np.random.default_rng(n)
    for lean in (0.0, 0.5, 1.5):
        for _ in range(20):
            values = rng.normal(lean, 1, n).tolist()
            wanted, statistic = scipys(values, "exact")
            found = signed_rank(values)
            assert found.p == pytest.approx(wanted, rel=1e-12)
            assert min(found.w_plus, found.w_minus) == statistic


def test_ties_and_zeros_the_same_as_every_sign_pattern_of_scipy() -> None:
    """Small whole numbers give many of both. SciPy's ``exact`` is only right without them."""
    rng = np.random.default_rng(7)
    differs = 0
    for _ in range(40):
        values = rng.integers(-3, 5, 10).astype(float)
        used = values[values != 0]
        if not len(used):
            continue
        found = signed_rank(values.tolist())
        assert found.p == pytest.approx(scipys(used, EVERY_PATTERN)[0], rel=1e-12)
        assert (found.n_used, found.n_zero) == (len(used), 10 - len(used))
        differs += not np.isclose(found.p, scipys(used, "exact")[0])
    assert differs > 5, "these fixtures are the reason why SciPy's exact mode is not used"


def test_ties_counted_out_pattern_by_pattern() -> None:
    """A count that shares nothing with the program: all 64 ways to set 6 signs."""
    values = [0.5, 0.5, -0.5, 1.0, 2.0, 2.0]
    ranks = [2.0, 2.0, 2.0, 4.0, 5.5, 5.5]
    seen = 2.0  # W-, the smaller side: only the third difference is negative
    sums = [sum(r for r, up in zip(ranks, signs, strict=True) if up)
            for signs in itertools.product([False, True], repeat=6)]  # fmt: skip
    assert signed_rank(values).p == 2 * sum(total <= seen for total in sums) / 64


def test_nothing_to_test_is_p_1_with_a_note() -> None:
    """The baseline against itself must not stop a report."""
    zero, empty = signed_rank([0.0] * 10), signed_rank([])
    assert (zero.p, zero.n_zero, zero.note) == (1.0, 10, "10 of 10 pairs are equal")
    assert (empty.p, empty.smallest_p, empty.note) == (1.0, 1.0, NO_PAIRS)


def test_an_equal_pair_makes_p_larger_and_not_what_the_seeds_could_show() -> None:
    """Nine differences are left: 2 / 512. Ten seeds could have given 2 / 1024."""
    found = signed_rank([0.0, *range(1, 10)])
    assert (found.p, found.smallest_p) == (2 / 512, 2 / 1024)
    assert found.note == "1 of 10 pairs are equal"
    assert signed_rank([0.0] * 10).smallest_p == 2 / 1024
