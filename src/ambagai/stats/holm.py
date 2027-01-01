"""The Holm correction for several tests at once (Ch3 3.5.5).

Out of 20 tests of approaches that do not differ at all, one is below 0.05 by luck on average.
Holm's correction makes the p values of one family of tests larger, so that the chance of even one
such mistake in the family stays at 0.05::

    sort the m p values: p(1) <= p(2) <= ... <= p(m)
    corrected p(i) = largest of min(1, (m - j + 1) x p(j)) for j = 1 to i

Multiply the smallest by m, the next one by m - 1, and so on. A corrected value is never below the
one before it and never above 1. With 0.01, 0.03 and 0.04 that gives 3 x 0.01 = 0.03, then
2 x 0.03 = 0.06, then 1 x 0.04 = 0.04, which is raised to 0.06.
"""

from __future__ import annotations

from collections.abc import Sequence


def adjust(p_values: Sequence[float]) -> list[float]:
    """Correct the p values of one family.

    Args:
        p_values: every p value of the family, in any order.

    Returns:
        The corrected values, in the order they came.

    Raises:
        ValueError: when one is not from 0 to 1. NaN counts as wrong too: leaving a test out would
            make the family smaller and every other result look better.
    """
    if not all(0 <= p <= 1 for p in p_values):
        raise ValueError(f"a p value is from 0 to 1, got {list(p_values)}")
    corrected, so_far = [0.0] * len(p_values), 0.0
    by_size = sorted(range(len(p_values)), key=lambda place: p_values[place])
    for done, place in enumerate(by_size):
        # `done` smaller ones are behind us, so the factor falls from m to 1.
        so_far = max(so_far, min(1.0, (len(p_values) - done) * p_values[place]))
        corrected[place] = so_far
    return corrected
