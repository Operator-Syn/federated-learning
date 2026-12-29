"""RBCS-F as a mechanism, without a floor (T-SEL-07)."""

from __future__ import annotations

import numpy as np
import pytest

from ambagai.config.schema import SelectionConfig
from ambagai.selection.base import SelectionError
from ambagai.selection.queues import choose_stations
from ambagai.selection.rbcs_f import RBCSF
from tests.adapted_runs import ROWS, STATIONS, context_of, play, random_online, started

TIMES = np.random.default_rng(5).lognormal(np.log(100), 0.6, size=STATIONS)


# ---------------------------------------------------------------------------- as in the paper
def test_every_round_is_the_paper_s_algorithm() -> None:
    """Algorithm 2 written out once more, with one ridge regression per station and round."""
    online = random_online(60)
    selector, rng = started("rbcs_f")
    played = play(selector, rng, online, TIMES)
    orders = started("rbcs_f")[1]
    queues, answers = np.zeros(STATIONS), np.zeros(STATIONS)
    for row, selected, state in zip(online, played.selected, played.states, strict=True):
        # c = (1, 0, 1) and p equal answers give 2 p / (1 + 2 p) of the time (Eq 17).
        width = 0.1 * np.sqrt(2 / (1 + 2 * answers))
        expected = TIMES / 100 * 4.6 * 2 * answers / (1 + 2 * answers)
        lowest = np.maximum(expected - width, 0)
        np.testing.assert_allclose(state["queue"], queues, atol=1e-9)
        np.testing.assert_allclose(state["time_expected"], expected, atol=1e-9)
        np.testing.assert_allclose(state["time_lowest"], lowest, atol=1e-9)
        checked_in = np.flatnonzero(row)
        order = orders.permutation(checked_in).tolist()
        assert selected == choose_stations(order, lowest, queues, 5.0, min(10, len(order)))
        served = np.isin(np.arange(STATIONS), selected)
        answers += served
        queues = np.maximum(queues + 0.75 * 10 / 47 - served, 0)


def test_only_stations_that_checked_in_are_selected() -> None:
    """Ten of them, or all of them when fewer than ten are online."""
    online = random_online(80, chance=0.3)
    played = play(*started("rbcs_f"), online, TIMES)
    for row, selected in zip(online, played.selected, strict=True):
        assert all(row[selected])
        assert len(selected) == min(10, int(row.sum()))


def test_every_station_reaches_the_target_rate_in_the_long_run() -> None:
    """Theorem 4 (p. 8): 0.75 x 10 / 47 = 0.160 of the rounds, with everyone online 70% of them."""
    online = random_online(1500)
    played = play(*started("rbcs_f"), online, TIMES)
    rates = np.bincount(np.concatenate(played.selected), minlength=STATIONS) / 1500
    assert rates.min() > 0.75 * 10 / 47 - 0.02


def test_a_smaller_v_is_fairer_and_a_larger_v_gives_shorter_rounds() -> None:
    """The trade-off of Fig. 2 and 3 (p. 9 and 10), over the study's 150 rounds."""
    online = random_online(150)
    fewest, durations = [], []
    for tradeoff in (5, 50):
        played = play(*started("rbcs_f", tradeoff=tradeoff), online, TIMES)
        fewest.append(np.bincount(np.concatenate(played.selected), minlength=STATIONS).min())
        durations.append(np.mean([TIMES[selected].max() for selected in played.selected]))
    assert fewest[0] > fewest[1]
    assert durations[0] > durations[1]


# ----------------------------------------------------------------------------------- this study
def test_the_unit_of_the_times_changes_nothing() -> None:
    """Only the ratio to the run's median counts: minutes and seconds give the same stations."""
    online = random_online(40)
    first = play(*started("rbcs_f"), online, TIMES)
    selector, rng = started("rbcs_f")
    selector.reset(context_of(median_time=6000.0))
    assert play(selector, rng, online, TIMES * 60).selected == first.selected


def test_the_updates_are_averaged_by_training_rows() -> None:
    """FedAvg: the weights add up to 1, and models of ones give a model of ones."""
    played = play(*started("rbcs_f"), random_online(5), TIMES)
    for selected, state, model in zip(played.selected, played.states, played.models, strict=True):
        total = ROWS[selected].sum()
        assert state["weights"] == pytest.approx({s: ROWS[s] / total for s in selected})
        assert model.tolist() == [1, 1, 1]


def test_a_station_that_does_not_answer_counts_as_served_and_teaches_nothing() -> None:
    """The queue follows the selection (Eq 6). There is no time to learn from."""
    selector, _ = started("rbcs_f")
    selector.observe(1, [0, 1], [1], {1: 100.0})
    memory = selector.state_to_save()
    assert memory["queues"][[0, 1, 2]] == pytest.approx([0, 0, 0.75 * 10 / 47])
    assert memory["time_sums"][0].tolist() == [0, 0, 0]
    assert memory["time_sums"][1].tolist() == [4.6, 0, 4.6]


def test_a_rejected_update_gets_no_weight() -> None:
    """It answered, so its time is learned, but it is not in the average (#70)."""
    played = play(*started("rbcs_f"), random_online(30), TIMES, broken=[3, 4])
    assert any({3, 4} & set(selected) for selected in played.selected)
    assert not any({3, 4} & set(state["weights"]) for state in played.states)


# ------------------------------------------------------------------------------- going on, reset
def test_a_stopped_run_goes_on_as_if_nothing_happened() -> None:
    """Twenty rounds, then a new mechanism with the saved state for twenty more."""
    online = random_online(40)
    whole = play(*started("rbcs_f"), online, TIMES)
    first, rng = started("rbcs_f")
    play(first, rng, online[:20], TIMES)
    second, _ = started("rbcs_f")
    second.restore(first.state_to_save())
    rest = play(second, rng, online[20:], TIMES, first=21)
    assert rest.selected == whole.selected[20:]


def test_a_saved_state_does_not_change_afterwards() -> None:
    """It is a copy, so the next rounds leave it alone."""
    selector, rng = started("rbcs_f")
    saved = selector.state_to_save()
    play(selector, rng, random_online(3), TIMES)
    assert not saved["queues"].any()
    assert not saved["time_sums"].any()


def test_a_run_has_to_be_started_with_a_resolved_config() -> None:
    """Every message says what to do."""
    with pytest.raises(SelectionError, match="reset"):
        RBCSF(SelectionConfig()).state_to_save()
    with pytest.raises(SelectionError, match="target_rate is not set"):
        RBCSF(SelectionConfig()).reset(context_of())
