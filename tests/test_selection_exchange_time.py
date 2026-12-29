"""RBCS-F's estimate of the stations' times, Huang et al. (2021), Eq 16 to 19 (T-SEL-07)."""

from __future__ import annotations

import numpy as np
import pytest

from ambagai.selection.exchange_time import ExchangeTimes

SAME = np.array([1.0, 0.0, 1.0])


def test_nothing_is_known_at_the_start() -> None:
    """Everyone is expected to take 0, so a station that never answered looks fast."""
    estimate = ExchangeTimes(4, ridge=1.0, exploration=0.1).estimate(np.tile(SAME, (4, 1)))
    assert estimate.expected.tolist() == [0, 0, 0, 0]
    assert estimate.lowest.tolist() == [0, 0, 0, 0]


def test_the_hand_example() -> None:
    """Answers after 6 seconds: 6 x 2 / 3 = 4 after one and 6 x 6 / 7 = 5.14 after three.

    The width after one answer is 0.1 x root(2 / 3) = 0.082.
    """
    times = ExchangeTimes(2, ridge=1.0, exploration=0.1)
    contexts = np.tile(SAME, (2, 1))
    times.learn(1, SAME, 6.0)
    estimate = times.estimate(contexts)
    assert estimate.expected == pytest.approx([0, 4])
    assert estimate.lowest == pytest.approx([0, 4 - 0.1 * np.sqrt(2 / 3)])
    times.learn(1, SAME, 6.0)
    times.learn(1, SAME, 6.0)
    assert times.estimate(contexts).expected[1] == pytest.approx(36 / 7)


def test_it_is_a_ridge_regression_on_the_station_s_own_answers() -> None:
    """Against Eq 17 worked out from the full table of answers, with contexts that change."""
    rng = np.random.default_rng(0)
    times = ExchangeTimes(3, ridge=0.7, exploration=0.3)
    contexts, answers = rng.uniform(0, 2, size=(3, 20, 3)), rng.uniform(1, 9, size=(3, 20))
    for station in range(3):
        for context, answer in zip(contexts[station], answers[station], strict=True):
            times.learn(station, context, answer)
    now = rng.uniform(0, 2, size=(3, 3))
    estimate = times.estimate(now)
    for station in range(3):
        rows = contexts[station]
        inverse = np.linalg.inv(rows.T @ rows + 0.7 * np.eye(3))
        expected = now[station] @ inverse @ rows.T @ answers[station]
        width = 0.3 * np.sqrt(now[station] @ inverse @ now[station])
        assert estimate.expected[station] == pytest.approx(expected)
        assert estimate.lowest[station] == pytest.approx(max(expected - width, 0))


def test_the_estimate_finds_the_paper_s_coefficients() -> None:
    """Times made by Eq 14 from a client of class 3 in Table 1, without noise: 3 s, 1 s, 1 / eta."""
    rng = np.random.default_rng(1)
    truth = np.array([3.0, 1.0, 1 / np.log2(11)])
    times = ExchangeTimes(1, ridge=1.0, exploration=0.1)
    for _ in range(500):
        context = np.array([1 / rng.uniform(0.5, 2), rng.integers(2), 20 / rng.uniform(2, 4)])
        times.learn(0, context, float(context @ truth))
    probe = np.array([1.0, 1.0, 7.0])
    assert times.estimate(probe[np.newaxis]).expected[0] == pytest.approx(probe @ truth, rel=0.01)


def test_a_time_is_never_negative() -> None:
    """Eq 19 stops at 0, whatever the exploration."""
    times = ExchangeTimes(1, ridge=1.0, exploration=50.0)
    times.learn(0, SAME, 2.0)
    assert times.estimate(SAME[np.newaxis]).lowest[0] == 0
