"""Station scores summed up over the lowest stations and the tiers (Ch3 3.5.2)."""

from __future__ import annotations

import numpy as np
import pytest

from ambagai.metrics.station_scores import (
    flagged_by_tier,
    lowest_mean,
    lowest_stations,
    recall_by_tier,
)
from ambagai.metrics.tier_means import tier_gap, tier_means

TIERS = ["high", "low", "medium", "low", "high"]


def test_tier_means_leave_out_stations_without_a_score() -> None:
    """high: (0.9 + 0.7) / 2 = 0.8; low: only 0.6 counts; the gap is 0.2."""
    means = tier_means([0.9, None, 0.5, 0.6, 0.7], TIERS)
    assert means == {"high": pytest.approx(0.8), "medium": 0.5, "low": 0.6}
    assert tier_gap(means) == pytest.approx(0.2)


def test_a_low_tier_that_is_ahead_gives_a_negative_gap() -> None:
    """The sign says who is ahead, so it is kept."""
    assert tier_gap({"high": 0.75, "medium": 0.7, "low": 0.80}) == pytest.approx(-0.05)


def test_a_tier_without_any_score_has_no_mean_and_no_gap() -> None:
    """Every low station lacks test rows here."""
    means = tier_means([0.9, None, 0.5, None, 0.7], TIERS)
    assert means["low"] is None and tier_gap(means) is None


@pytest.mark.parametrize(("n", "wanted"), [(47, 5), (50, 5), (30, 3), (10, 1), (3, 1)])
def test_a_tenth_of_the_stations_is_rounded_up(n: int, wanted: int) -> None:
    """4.7 becomes 5, 5.0 and 3.0 stay, and there is always one."""
    assert lowest_stations([1 - i / 100 for i in range(n)], 0.10) == list(range(n))[::-1][:wanted]


def test_only_stations_with_a_score_are_counted_and_rounding_adds_none() -> None:
    """10% of 10 scores is 1, not 2 of 11 stations; 0.07 x 100 comes out a hair above 7."""
    assert lowest_stations([None, *[0.5 + i / 100 for i in range(10)]], 0.10) == [1]
    assert 0.07 * 100 > 7
    assert len(lowest_stations([0.5] * 100, 0.07)) == 7


def test_the_mean_of_the_lowest() -> None:
    """Eleven scores, so 2 stations: (0.2 + 0.3) / 2 = 0.25. The one without a score is no 0."""
    scores = [0.9, 0.3, None, 0.2, *[0.8] * 8]
    assert lowest_stations(scores, 0.10) == [3, 1]
    assert lowest_mean(scores, 0.10) == pytest.approx(0.25)
    assert lowest_mean([None, None], 0.10) is None


def test_flagged_stations_of_each_tier() -> None:
    """Stations 1 and 3 are low, 4 is high."""
    assert flagged_by_tier({1: ["surge"], 3: ["usual"], 4: ["surge"]}, TIERS) == {
        "high": 1,
        "medium": 0,
        "low": 2,
    }


def test_recall_of_a_tier_counts_every_month_the_same() -> None:
    """Low: surge found 1 of 2 and 5 of 8, so 6 of 10. No month of it is below usual."""
    counts = np.zeros((5, 3, 3), dtype=np.int64)
    counts[1, 2] = [0, 1, 1]
    counts[3, 2] = [1, 2, 5]
    counts[3, 1] = [0, 4, 0]
    counts[0, 0] = [3, 1, 0]
    recalls = recall_by_tier(counts, TIERS)
    assert recalls["low"] == [None, 1.0, 0.6]
    assert recalls["high"] == [0.75, None, None]
    assert recalls["medium"] == [None, None, None]
