"""tau and the time a run needs to reach it (Eq 3.19), on numbers worked out by hand."""

from __future__ import annotations

from itertools import accumulate

import numpy as np
import pytest

from ambagai.metrics.threshold import (
    NEVER,
    ThresholdError,
    ThresholdTime,
    pair_times,
    reference_threshold,
    share_reached,
    time_to_threshold,
)


def test_tau_is_a_fraction_of_the_mean() -> None:
    """Two seeds at 0.68 and 0.72 average 0.70, and 0.9 x 0.70 = 0.63."""
    assert reference_threshold([0.68, 0.72], 0.9) == pytest.approx(0.63)


@pytest.mark.parametrize("scores", [[], [0.7, 1.2], [0.7, float("nan")]])
def test_tau_needs_real_scores(scores: list[float]) -> None:
    """No run, a score above 1 and NaN each stop."""
    with pytest.raises(ThresholdError):
        reference_threshold(scores, 0.9)


def test_first_crossing_counts() -> None:
    """Round 2 is the first at or above 0.63, after 9 + 12 = 21; round 3 drops again."""
    found = time_to_threshold([0.40, 0.65, 0.60], [9, 12, 8], tau=0.63)
    assert found == ThresholdTime(round=2, time=21.0) and found.reached


def test_a_score_equal_to_tau_reaches_it() -> None:
    """Eq 3.19 asks for at or above, also in the first and in the last round."""
    assert time_to_threshold([0.63], [5], tau=0.63) == ThresholdTime(1, 5.0)
    assert time_to_threshold([0.1, 0.63], [5, 6], tau=0.63) == ThresholdTime(2, 11.0)


def test_a_run_that_never_reaches_tau_has_no_time() -> None:
    """Also a run without any round that was scored."""
    assert time_to_threshold([0.40, 0.62], [9, 12], tau=0.63) == NEVER
    assert time_to_threshold([None, float("nan")], [9, 12], tau=0.63) == NEVER
    assert not NEVER.reached


def test_rounds_without_a_score_still_take_time() -> None:
    """With a score every second round, the time of the rounds between counts too: 3 x 4 = 12."""
    scores = [None, 0.2, float("nan"), 0.7]
    assert time_to_threshold(scores, [3, 3, 3, 3], tau=0.63) == ThresholdTime(4, 12.0)


def test_the_time_is_the_run_logs_own_running_total() -> None:
    """The same additions in the same order, so not even the last digit differs."""
    durations = np.random.default_rng(0).uniform(1, 100, 150).tolist()
    scores = [0.0] * 149 + [1.0]
    assert time_to_threshold(scores, durations, 0.5).time == list(accumulate(durations))[-1]


def test_scores_and_durations_must_match() -> None:
    """A missing round would shift every time after it."""
    with pytest.raises(ThresholdError, match="2 scores for 3"):
        time_to_threshold([0.1, 0.2], [1, 2, 3], tau=0.5)


def test_share_of_runs_that_reached_tau() -> None:
    """Three of four runs: 0.75."""
    assert share_reached([ThresholdTime(1, 5.0)] * 3 + [NEVER]) == 0.75
    with pytest.raises(ThresholdError):
        share_reached([])


def test_pairs_with_a_run_that_never_got_there_are_dropped_and_counted() -> None:
    """Seeds 1 and 2 have a run without a time, so only seed 0 is left."""
    first = [ThresholdTime(3, 30.0), NEVER, ThresholdTime(5, 50.0)]
    second = [ThresholdTime(2, 20.0), ThresholdTime(4, 40.0), NEVER]
    pairs = pair_times(first, second)
    assert (pairs.first, pairs.second, pairs.dropped) == ([30.0], [20.0], 2)
    with pytest.raises(ThresholdError, match="cannot pair 3 runs with 2"):
        pair_times(first, second[:2])
