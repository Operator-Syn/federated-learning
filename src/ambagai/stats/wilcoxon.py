"""The Wilcoxon signed-rank test on paired differences, exact and two-sided (Ch3 3.5.5).

Rank the differences by size, without their signs. Add up the ranks of the positive ones (W+) and of
the negative ones (W-). If the approach made no difference, every difference could as well have the
other sign, so all 2 x 2 x ... x 2 ways to set the signs are equally likely. The p value is the
share of them that are at least as one-sided as what was seen, counted for both directions::

    p = 2 x (number of sign patterns with W+ at most min(W+, W-)) / 2^n

With 10 differences that all point the same way, min(W+, W-) = 0. One pattern of 1,024 gives that,
so p = 2 x 1 / 1024 = 0.00195. No 10 seeds can give a smaller one.

- **Equal sizes** share the mean of their ranks, and the patterns are counted with those ranks. The
  result is exact with ties too, where ``scipy.stats.wilcoxon(method="exact")`` is not.
- **A difference of 0** has no sign and is left out before ranking, Wilcoxon's own rule and SciPy's
  default (``ASSUMPTION``). It makes n smaller, so p is larger when many pairs are equal.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

NO_PAIRS = "there is no pair to test"


@dataclass(frozen=True)
class SignedRank:
    """The outcome of one test.

    Attributes:
        p: the exact two-sided p value; 1 when there is nothing to test.
        n_used: how many differences are not 0.
        n_zero: how many are.
        w_plus: the ranks of the positive differences, added up.
        w_minus: the ranks of the negative ones.
        smallest_p: the smallest p that this many pairs could give. Equal pairs count here: before
            the runs nobody knew that they would be equal.
        note: how many pairs are equal, or that there is none to test; empty otherwise.
    """

    p: float
    n_used: int
    n_zero: int
    w_plus: float
    w_minus: float
    smallest_p: float
    note: str = ""


def smallest_p(n: int) -> float:
    """Return the p of n differences that all have the same sign: 2 / 2^n, and 1 without any."""
    return min(1.0, 2 / 2**n)


def _note(n_pairs: int, n_zero: int) -> str:
    """Say what is odd about the pairs of a test: none at all, or some that are equal."""
    if not n_pairs:
        return NO_PAIRS
    return f"{n_zero} of {n_pairs} pairs are equal" if n_zero else ""


def _count_patterns(steps: Sequence[int]) -> list[int]:
    """Count for every possible sum how many sign patterns give it.

    Each rank is either in the sum (its difference is positive) or not. So the ranks are added one
    by one: the patterns with a sum of 7 after rank 3 are those with 7 before it and those with 4.

    Args:
        steps: the ranks, as whole numbers.

    Returns:
        At position w, the number of patterns whose sum is w. Whole numbers, so nothing is rounded.
    """
    counts = [1] + [0] * sum(steps)
    for step in steps:
        shifted = [0] * step + counts[: len(counts) - step]
        counts = [without + with_it for without, with_it in zip(counts, shifted, strict=True)]
    return counts


def signed_rank(differences: Sequence[float]) -> SignedRank:
    """Test whether the differences lean to one side.

    For 1, 2, 3 and -4 the ranks are 1 to 4, W+ = 1 + 2 + 3 = 6 and W- = 4. Of the 16 patterns, 7
    have a sum of 4 or less, so p = 2 x 7 / 16 = 0.875.

    Args:
        differences: one per seed, from :func:`ambagai.stats.pairs.pair_by_seed`, which gives equal
            differences the same value to the last digit.

    Returns:
        The outcome.
    """
    values = np.asarray(differences, dtype=float)
    used = values[values != 0]
    n_zero = len(values) - len(used)
    smallest, note = smallest_p(len(values)), _note(len(values), n_zero)
    if not len(used):
        return SignedRank(1.0, 0, n_zero, 0.0, 0.0, smallest, note)
    # Shared ranks end in .5, so twice the ranks are whole numbers and can be counted exactly.
    doubled = np.rint(2 * stats.rankdata(np.abs(used))).astype(int)
    plus, minus = int(doubled[used > 0].sum()), int(doubled[used < 0].sum())
    as_extreme = sum(_count_patterns(doubled.tolist())[: min(plus, minus) + 1])
    return SignedRank(
        p=min(1.0, 2 * as_extreme / 2 ** len(used)),
        n_used=len(used),
        n_zero=n_zero,
        w_plus=plus / 2,
        w_minus=minus / 2,
        smallest_p=smallest,
        note=note,
    )
