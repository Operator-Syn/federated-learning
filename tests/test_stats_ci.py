"""The mean over seeds and its 95% interval (T-STAT-01)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from ambagai.stats.ci import mean_interval


def test_an_interval_by_hand() -> None:
    """0.6, 0.7, 0.8: sd 0.1, t for 2 degrees of freedom 4.3027, so 0.7 +- 0.2484."""
    found = mean_interval([0.6, 0.7, 0.8])
    assert (found.mean, found.n) == (pytest.approx(0.7), 3)
    assert found.low == pytest.approx(0.7 - 4.302653 * 0.1 / 3**0.5)
    assert found.high == pytest.approx(0.7 + 4.302653 * 0.1 / 3**0.5)


def test_the_same_as_scipy_for_ten_seeds() -> None:
    """The reference on other numbers."""
    values = np.random.default_rng(3).normal(0.7, 0.02, 10).tolist()
    low, high = stats.t.interval(0.95, 9, np.mean(values), stats.sem(values))
    found = mean_interval(values)
    assert (found.low, found.high) == (pytest.approx(low), pytest.approx(high))


def test_one_seed_has_no_interval_and_equal_seeds_have_no_width() -> None:
    """No spread was seen, which is not the same as a spread of 0."""
    assert mean_interval([0.7]).low is None and mean_interval([0.7]).high is None
    same = mean_interval([0.7, 0.7])
    assert same.low == same.high == pytest.approx(0.7)


@pytest.mark.parametrize("values", [[], [0.7, float("nan")], [0.7, None]])
def test_every_seed_must_have_a_number(values: list) -> None:
    """A mean over fewer seeds would look like any other."""
    with pytest.raises(ValueError, match="a number from every seed"):
        mean_interval(values)


def test_the_bootstrap_is_close_to_scipys_and_repeats() -> None:
    """Both draw at random, so the ends agree to a part of the interval's width."""
    values = np.random.default_rng(3).normal(0.7, 0.02, 10)
    found = mean_interval(values.tolist(), "bootstrap_95")
    wanted = stats.bootstrap(
        (values,), np.mean, n_resamples=10_000, method="percentile", rng=np.random.default_rng(1)
    ).confidence_interval
    assert found.low == pytest.approx(wanted.low, abs=0.001)
    assert found.high == pytest.approx(wanted.high, abs=0.001)
    assert found.mean == pytest.approx(values.mean())
    assert found == mean_interval(values.tolist(), "bootstrap_95")


def test_the_bootstrap_knows_one_seed_and_equal_seeds() -> None:
    """The same rules as for Student's t."""
    assert mean_interval([0.7], "bootstrap_95").low is None
    same = mean_interval([0.7, 0.7, 0.7], "bootstrap_95")
    assert (same.low, same.high) == (pytest.approx(0.7), pytest.approx(0.7))
