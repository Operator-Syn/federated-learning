"""The round durations of a run summed up (Eq 3.20)."""

from __future__ import annotations

from itertools import accumulate

import numpy as np
import pytest

from ambagai.metrics.duration import summarize_durations


def test_a_hand_made_run() -> None:
    """9, 12 and 12 with D = 12: total 33, mean 11, two of three rounds until the deadline."""
    lasted = summarize_durations([9, 12, 12], deadline=12)
    assert (lasted.mean, lasted.total) == (11, 33)
    assert lasted.share_at_deadline == pytest.approx(2 / 3)
    assert lasted.quartiles == [9, 10.5, 12, 12, 12]


def test_the_total_is_the_run_logs_own() -> None:
    """The same additions in the same order, so it equals the last cum_time exactly."""
    durations = np.random.default_rng(1).uniform(1, 100, 150).tolist()
    assert summarize_durations(durations, 100).total == list(accumulate(durations))[-1]


def test_a_run_without_rounds_has_no_duration() -> None:
    """0 divided by 0."""
    with pytest.raises(ValueError, match="without rounds"):
        summarize_durations([], 12)
