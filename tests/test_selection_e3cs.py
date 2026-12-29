"""E3CS as a mechanism, without a floor and with places taken by one (T-SEL-08, T-SEL-09)."""

from __future__ import annotations

import numpy as np
import pytest

from ambagai.config.schema import SelectionConfig
from ambagai.selection.base import SelectionError
from ambagai.selection.chances import allocate_chances
from ambagai.selection.e3cs import E3CS, shares_of_all_rows
from tests.adapted_runs import (
    ROWS,
    STATIONS,
    context_of,
    play,
    random_online,
    started,
    state_of,
)

EVERYONE = list(range(STATIONS))
TIMES = np.ones(STATIONS)
NO_COUNTS = np.zeros(STATIONS, dtype=int)


# ---------------------------------------------------------------------------- as in the paper
def test_every_round_is_the_paper_s_algorithm() -> None:
    """Algorithm 1 written out once more with plain weights, drawn from the same stream."""
    online = random_online(80)
    played = play(*started("e3cs"), online, TIMES)
    rng, weights, sigma = started("e3cs")[1], np.ones(STATIONS), 0.5 * 10 / 47
    for row, selected, state in zip(online, played.selected, played.states, strict=True):
        chances = allocate_chances(np.log(weights), 10, sigma)
        np.testing.assert_allclose(state["probability"], chances.values, rtol=1e-9)
        np.testing.assert_allclose(state["score"], np.log(weights), atol=1e-9)
        p = chances.values / chances.values.sum()
        assert selected == sorted(rng.choice(STATIONS, size=10, replace=False, p=p).tolist())
        success = np.isin(EVERYONE, selected) & row & ~chances.overflowed
        weights *= np.exp((10 - 47 * sigma) * 0.5 / 47 * success / chances.values)


def test_it_draws_from_every_station_online_or_not() -> None:
    """E3CS does not know who is online, so some of its picks do not answer."""
    selector, rng = started("e3cs")
    assert not selector.sees_availability
    online = random_online(50, chance=0.5)
    played = play(selector, rng, online, TIMES)
    offline = [
        s for row, picks in zip(online, played.selected, strict=True) for s in picks if not row[s]
    ]
    assert all(len(picks) == 10 for picks in played.selected)
    assert offline


def test_every_station_keeps_its_minimum_chance_and_reliable_ones_gain() -> None:
    """Stations online in 9 of 10 rounds are selected more than those online in 3 of 10."""
    chance = np.where(np.arange(STATIONS) < 24, 0.9, 0.3)
    played = play(*started("e3cs"), random_online(600, chance), TIMES)
    assert min(state["probability"].min() for state in played.states) >= 0.5 * 10 / 47 - 1e-12
    rates = np.bincount(np.concatenate(played.selected), minlength=STATIONS) / 600
    assert rates[:24].mean() > 1.5 * rates[24:].mean()
    assert rates.min() > 0.08


def test_the_minimum_follows_k() -> None:
    """Half an equal share: 0.053 at K = 5 and 0.160 at K = 15."""
    for k in (5, 15):
        selector, rng = started("e3cs", K=k)
        played = play(selector, rng, random_online(300), TIMES, k=k)
        lowest = min(state["probability"].min() for state in played.states)
        assert lowest >= 0.5 * k / 47 - 1e-12
        assert all(len(picks) == k for picks in played.selected)


def test_without_a_minimum_a_long_run_stays_usable() -> None:
    """E3CS-0 with stations that never answer: weights that a plain number could not hold."""
    chance = np.where(np.arange(STATIONS) < 10, 1.0, 0.0)
    played = play(*started("e3cs", min_prob=0.0), random_online(1500, chance), TIMES)
    last = played.states[-1]
    assert np.isfinite(last["score"]).all()
    assert last["probability"].sum() == pytest.approx(10)


# --------------------------------------------------------------------------------- the averaging
def test_the_current_model_stands_in_for_every_other_station() -> None:
    """Rows of 100, 300 and 600; the first two return: 0.1 and 0.3, and 0.6 stays as it was."""
    assert shares_of_all_rows(np.array([100, 300, 600]), [1, 0]) == {0: 0.1, 1: 0.3}
    assert shares_of_all_rows(np.array([0, 0]), [1]) == {1: 0}


def test_the_model_moves_by_the_share_of_the_returned_rows() -> None:
    """From 0 towards models of 1, the first round moves it by the sum of the weights."""
    played = play(*started("e3cs"), random_online(1), TIMES)
    weights = played.states[0]["weights"]
    assert weights == pytest.approx({s: ROWS[s] / ROWS.sum() for s in weights})
    assert played.models[0] == pytest.approx(np.full(3, sum(weights.values())))
    assert sum(weights.values()) < 0.25


def test_nobody_returned_keeps_the_model() -> None:
    """w(t + 1) = w(t), bit for bit, and no weight moves."""
    selector, _ = started("e3cs")
    model = [np.array([0.1, -3.0, 7.0], dtype=np.float32)]
    after = selector.aggregate(model, {}, [1, 2], [])
    assert after[0].tobytes() == model[0].tobytes()


def test_a_failed_or_rejected_station_gets_no_weight() -> None:
    """Neither in the averaging weights (#70) nor in E3CS's own weights."""
    online = random_online(40)
    online[:, 5] = False
    played = play(*started("e3cs"), online, TIMES, broken=[3])
    chosen = np.concatenate(played.selected)
    assert {3, 5} <= set(chosen.tolist())
    assert not any({3, 5} & set(state["weights"]) for state in played.states)
    assert played.states[-1]["score"][[3, 5]].tolist() == [0, 0]


# --------------------------------------------------------------------------- places of the floor
def test_places_left_by_a_floor_are_drawn_by_the_same_rule() -> None:
    """Seven floor picks leave 3 places and 40 stations: a minimum of 0.5 x 3 / 40 = 0.0375."""
    selector, rng = started("e3cs")
    picks, others = EVERYONE[:7], EVERYONE[7:]
    drawn = selector.select(1, others, EVERYONE, 3, NO_COUNTS, rng)
    chances = state_of(selector)["probability"]
    assert len(drawn) == 3
    assert set(drawn) <= set(others)
    assert chances[picks].tolist() == [1] * 7
    assert chances[others] == pytest.approx(np.full(40, 3 / 40))
    assert chances.sum() == pytest.approx(10)


def test_a_floor_pick_keeps_its_weight_and_a_drawn_station_gains() -> None:
    """The step is (3 - 40 x 0.0375) x 0.5 / 40 = 0.01875. Divided by 3 / 40 it is 0.25."""
    selector, rng = started("e3cs")
    drawn = selector.select(1, EVERYONE[7:], EVERYONE, 3, NO_COUNTS, rng)
    selected = sorted([*EVERYONE[:7], *drawn])
    updates = {station: [np.ones(3, dtype=np.float32)] for station in selected}
    selector.aggregate([np.zeros(3, dtype=np.float32)], updates, selected, selected)
    selector.observe(1, selected, selected, dict.fromkeys(selected, 1.0))
    raised = selector.state_to_save()["log_weights"]
    assert raised[drawn] == pytest.approx([0.25] * 3)
    assert raised.sum() == pytest.approx(0.75)


def test_a_round_filled_by_the_floor_changes_nothing() -> None:
    """E3CS is asked for 0 stations: no draw, no random number and no new weight."""
    selector, rng = started("e3cs")
    before, floor = rng.bit_generator.state, EVERYONE[:10]
    assert selector.select(1, EVERYONE[10:], EVERYONE, 0, NO_COUNTS, rng) == []
    updates = {station: [np.ones(3, dtype=np.float32)] for station in floor}
    selector.aggregate([np.zeros(3, dtype=np.float32)], updates, floor, floor)
    selector.observe(1, floor, floor, dict.fromkeys(floor, 1.0))
    state = state_of(selector)
    assert state["probability"].tolist() == [1] * 10 + [0] * 37
    assert sorted(state["weights"]) == floor
    assert not selector.state_to_save()["log_weights"].any()
    assert rng.bit_generator.state == before


# ------------------------------------------------------------------------------- going on, reset
def test_a_stopped_run_goes_on_as_if_nothing_happened() -> None:
    """Twenty rounds, then a new mechanism with the saved weights for twenty more."""
    online = random_online(40)
    whole = play(*started("e3cs"), online, TIMES)
    first, rng = started("e3cs")
    play(first, rng, online[:20], TIMES)
    second, _ = started("e3cs")
    second.restore(first.state_to_save())
    assert play(second, rng, online[20:], TIMES, first=21).selected == whole.selected[20:]


def test_a_run_has_to_be_started_with_a_resolved_config() -> None:
    """Every message says what to do."""
    with pytest.raises(SelectionError, match="reset"):
        E3CS(SelectionConfig()).state_to_save()
    with pytest.raises(SelectionError, match="min_prob is not set"):
        E3CS(SelectionConfig()).reset(context_of())
    with pytest.raises(SelectionError, match="call select"):
        started("e3cs")[0].observe(1, [], [], {})
