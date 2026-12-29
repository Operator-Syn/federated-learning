"""RBCS-F's and E3CS's rules give the curves of their papers in the papers' own simulated settings.

The expected numbers are read off the figures, so the limits are wide. Nothing here comes from this
study's data.
"""

from __future__ import annotations

import numpy as np
import pytest

from ambagai.config.schema import RBCSFBanditConfig
from ambagai.selection.chances import allocate_chances, draw_stations, raise_weights
from ambagai.selection.exchange_time import ExchangeTimes
from ambagai.selection.queues import choose_stations, grow_queues


# --------------------------------------------------------- Huang et al. (2021), p. 9, the setup
def test_the_median_client_of_rbcs_f_needs_4_6_seconds() -> None:
    """The unit of time that this study gives RBCS-F.

    A free computing share between 0.5 and 2 makes training 0.92 times as long on average, and a
    bandwidth of 2 to 4 MHz makes 20 megabits take 6.93 seconds at one bit per hertz. A client that
    was not selected last, 8 in 10, starts cold for 1 second.
    """
    training = np.array([1, 2, 3, 4]) * np.log(2 / 0.5) / (2 - 0.5)
    upload = 20 * np.log(4 / 2) / (4 - 2) / np.log2(1 + np.array([1000, 100, 10, 1]))
    seconds = training + 0.8 + upload
    assert seconds == pytest.approx([2.4, 3.7, 5.6, 11.4], abs=0.05)
    paper = RBCSFBanditConfig().seconds_per_median
    assert paper == pytest.approx(float(np.median(np.repeat(seconds, 10))), abs=0.05)


# ------------------------------------------------------------- Huang et al. (2021), p. 9, Fig. 2
def total_queue(tradeoff: float, rounds: int) -> float:
    """Play RBCS-F with the 40 clients of Table 1 and the settings of Table 2.

    Four classes need 1 to 4 seconds to train at full speed and 1 second to start again after a
    round off, and have a signal-to-noise ratio of 1000, 100, 10 and 1. Each client is online in 8
    of 10 rounds.

    Args:
        tradeoff: V.
        rounds: how long to play.

    Returns:
        The sum of all queues, averaged over the last 100 rounds.
    """
    rng = np.random.default_rng(0)
    upload = 1 / np.log2(1 + np.repeat([1000, 100, 10, 1], 10))
    truth = np.column_stack([np.repeat([1, 2, 3, 4], 10), np.ones(40), upload])
    queues, rested, totals = np.zeros(40), np.ones(40), []
    learned = ExchangeTimes(40, ridge=1.0, exploration=0.1)
    for _ in range(rounds):
        computing, megahertz = rng.uniform(0.5, 2, size=40), rng.uniform(2, 4, size=40)
        contexts = np.column_stack([1 / computing, rested, 20 / megahertz])
        usual = (contexts * truth).sum(axis=1)
        times = usual + rng.uniform(-usual, usual)
        online = rng.permutation(np.flatnonzero(rng.random(40) < 0.8)).tolist()
        lowest = learned.estimate(contexts).lowest
        selected = choose_stations(online, lowest, queues, tradeoff, min(8, len(online)))
        for client in selected:
            learned.learn(client, contexts[client], times[client])
        queues = grow_queues(queues, selected, target_rate=0.15)
        rested = np.ones(40)
        rested[selected] = 0
        totals.append(queues.sum())
    return float(np.mean(totals[-100:]))


@pytest.mark.parametrize(("tradeoff", "in_figure"), [(5, 85), (10, 170), (20, 390)])
def test_the_queues_level_off_where_the_paper_s_do(tradeoff: float, in_figure: float) -> None:
    """The height at the right end of Fig. 2, after 500 rounds."""
    assert total_queue(tradeoff, rounds=500) == pytest.approx(in_figure, rel=0.25)


# ------------------------------------------------------- Huang et al. (2022), p. 11 and 12, Fig. 4
def success_ratio(part: float, rounds: int) -> float:
    """Play E3CS with 100 clients in four classes that succeed in 10, 30, 60 and 90% of rounds.

    Args:
        part: the fairness quota as a part of k / K.
        rounds: how long to play, with 20 clients each and a learning rate of 0.5.

    Returns:
        The share of all selected clients that succeeded.
    """
    rng = np.random.default_rng(0)
    success = np.repeat([0.1, 0.3, 0.6, 0.9], 25)
    minimum = part * 20 / 100
    log_weights, successes = np.zeros(100), 0
    for _ in range(rounds):
        chances = allocate_chances(log_weights, 20, minimum)
        selected = draw_stations(range(100), chances.values, 20, rng)
        succeeded = [client for client in selected if rng.random() < success[client]]
        step = (20 - 100 * minimum) * 0.5 / 100
        log_weights = raise_weights(log_weights, chances, succeeded, step)
        successes += len(succeeded)
    return successes / (rounds * 20)


@pytest.mark.parametrize(
    ("part", "in_figure"), [(0.0, 0.84), (0.5, 0.65), (0.8, 0.54), (1.0, 0.475)]
)
def test_the_share_of_successes_is_the_paper_s(part: float, in_figure: float) -> None:
    """The right end of Fig. 4 for E3CS-0, E3CS-0.5, E3CS-0.8 and the uniform draw."""
    assert success_ratio(part, rounds=2500) == pytest.approx(in_figure, abs=0.02)
