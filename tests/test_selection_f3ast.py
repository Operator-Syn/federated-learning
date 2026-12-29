"""F3AST against hand examples of every equation, Eq 3.7 to 3.14 (T-SEL-04)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ambagai.config.schema import ResolvedConfig, SelectionConfig
from ambagai.engine.seeds import derive_streams
from ambagai.logging.events import EVENT_DATA, EVENT_NAME
from ambagai.selection.base import RunContext, SelectionError
from ambagai.selection.f3ast import (
    F3AST,
    change_weights,
    data_shares,
    highest_scores,
    selection_scores,
    selection_variance,
    updated_rates,
)
from tests.selection_only import play_selections


def resolved(k: int = 10, t: int = 150) -> SelectionConfig:
    """The ``selection`` section of a run without a floor, with r0 and beta worked out."""
    return ResolvedConfig.model_validate(
        {"fl": {"K": k, "T": t}, "selection": {"mechanism": "f3ast", "floor": {"rho": 0.0}}}
    ).selection


def three_stations(beta: float = 0.5, r0: float = 0.5) -> F3AST:
    """A mechanism for hand examples, before ``reset``."""
    config = SelectionConfig.model_validate({"f3ast": {"beta": beta, "r0": r0}})
    return F3AST(config)


def context(rows: list[int], k: int, t: int = 2) -> RunContext:
    """A run context with a few stations."""
    return RunContext(np.array(rows), k, t, derive_streams(0), median_time=12.0)


# --------------------------------------------------------------------------------- the equations
def test_data_shares_by_hand() -> None:
    """Eq 3.7: 100, 300 and 600 rows of 1,000."""
    assert data_shares(np.array([100, 300, 600])).tolist() == [0.1, 0.3, 0.6]


def test_data_shares_need_a_training_row() -> None:
    """Dividing by 0 would make every rate and weight a NaN."""
    with pytest.raises(SelectionError, match="at least one training row"):
        data_shares(np.array([0, 0]))


def test_selection_variance_by_hand() -> None:
    """Eq 3.8: 0.0625 / 0.5 + 0.5625 / 0.5 = 1.25; a station selected more often lowers it."""
    shares = np.array([0.25, 0.75])
    assert selection_variance(shares, np.array([0.5, 0.5])) == 1.25
    assert selection_variance(shares, np.array([0.5, 0.75])) == pytest.approx(0.125 + 0.75)


def test_scores_by_hand() -> None:
    """Eq 3.9: 0.25 x 0.25 / (0.5 x 0.5) = 0.25 and 0.75 x 0.75 / (0.25 x 0.25) = 9."""
    scores = selection_scores(np.array([0.25, 0.75]), np.array([0.5, 0.25]))
    assert scores.tolist() == [0.25, 9.0]


def test_the_scores_are_how_fast_the_variance_falls() -> None:
    """Eq 4 of the paper: the score is minus the slope of H(r) in the station's rate."""
    rng = np.random.default_rng(0)
    shares, rates, step = data_shares(rng.integers(1, 500, 47)), rng.uniform(0.1, 0.9, 47), 1e-6
    for station in range(47):
        up, down = rates.copy(), rates.copy()
        up[station] += step
        down[station] -= step
        slope = (selection_variance(shares, up) - selection_variance(shares, down)) / (2 * step)
        assert -slope == pytest.approx(selection_scores(shares, rates)[station], rel=1e-4)


def test_the_highest_scores_come_first_and_ties_go_by_station() -> None:
    """Station 9 is not a candidate, and stations 1 and 3 have the same score."""
    scores = np.array([0.1, 5.0, 7.0, 5.0, 0.2, 0, 0, 0, 0, 99.0])
    assert highest_scores(scores, [4, 3, 2, 1, 0], 3) == [2, 1, 3]
    assert highest_scores(scores, [0, 4], 3) == [4, 0]
    assert highest_scores(scores, [0, 4], 0) == []


def test_updated_rates_by_hand() -> None:
    """Eq 3.10 with beta = 0.1: 0.9 x 0.2 + 0.1 = 0.28 when selected, 0.9 x 0.2 = 0.18 when not."""
    rates = np.array([0.2, 0.2])
    assert updated_rates(rates, [1], 0.1).tolist() == pytest.approx([0.18, 0.28])
    assert rates.tolist() == [0.2, 0.2]


def test_weights_by_hand() -> None:
    """Eq 3.11: 0.02 / 0.2 = 0.1 and 0.06 / 0.1 = 0.6, only for stations that returned."""
    weights = change_weights(np.array([0.02, 0.5, 0.06]), np.array([0.2, 0.2, 0.1]), [2, 0])
    assert weights == pytest.approx({0: 0.1, 2: 0.6})


def test_the_config_gives_the_starting_rate_and_the_step() -> None:
    """Eq 3.13 and 3.14 with K = 10 and T = 150: 10 / 47 = 0.2128 and 1 / 150 = 0.0067."""
    selector = F3AST(resolved())
    selector.reset(context([5] * 47, k=10, t=150))
    rates = selector.state_to_save()["rates"]
    assert set(rates.tolist()) == {10 / 47}
    selector.observe(1, [0], [0], {0: 4.0})
    assert selector.state_to_save()["rates"][:2].tolist() == pytest.approx(
        [149 / 150 * 10 / 47 + 1 / 150, 149 / 150 * 10 / 47]
    )


# ---------------------------------------------------------------------------------- whole rounds
def test_two_rounds_by_hand() -> None:
    """Rows 100, 300 and 600, K = 1, beta = 0.5 and every rate at 0.5.

    Round 1: station 2 is offline. The scores are 0.01 / 0.25 = 0.04 and 0.09 / 0.25 = 0.36, so
    station 1 is selected. Its weight is 0.3 / 0.5 = 0.6 and its change is 11 - 1 = 10, which gives
    1 + 0.6 x 10 = 7. The rates become 0.25, 0.75 and 0.25.

    Round 2: all are online and score 0.01 / 0.0625 = 0.16, 0.09 / 0.5625 = 0.16 and
    0.36 / 0.0625 = 5.76. Station 2 is selected with the weight 0.6 / 0.25 = 2.4, and its change of
    -1 gives 7 - 2.4 = 4.6.
    """
    selector = three_stations()
    ctx = context([100, 300, 600], k=1)
    selector.reset(ctx)
    counts, rng = np.zeros(3, dtype=int), ctx.streams.mechanism_select

    assert selector.select(1, [0, 1], [0, 1], 1, counts, rng) == [1]
    model = selector.aggregate([np.array([1.0])], {1: [np.array([11.0])]}, [1], [1])
    assert model[0].tolist() == pytest.approx([7.0])
    selector.observe(1, [1], [1], {1: 4.0})
    state = selector.state_for_log()
    assert state.get("weights") == pytest.approx({1: 0.6})
    assert np.asarray(state.get("rate")).tolist() == [0.5, 0.5, 0.5]
    scores = np.asarray(state.get("score")).tolist()
    assert scores[:2] == pytest.approx([0.04, 0.36]) and math.isnan(scores[2])
    assert state.get("h_r") == pytest.approx((0.01 + 0.09 + 0.36) / 0.5)

    assert selector.select(2, [0, 1, 2], [0, 1, 2], 1, counts, rng) == [2]
    model = selector.aggregate(model, {2: [np.array([6.0])]}, [2], [2])
    assert model[0].tolist() == pytest.approx([4.6])
    selector.observe(2, [2], [2], {2: 4.0})
    state = selector.state_for_log()
    assert np.asarray(state.get("rate")).tolist() == [0.25, 0.75, 0.25]
    assert np.asarray(state.get("score")).tolist() == pytest.approx([0.16, 0.16, 5.76])


def test_the_rate_counts_a_station_that_was_selected_and_did_not_return() -> None:
    """Ch3 3.4.4 and Eq 5 of the paper count selections, so both selected stations move up."""
    selector = three_stations()
    selector.reset(context([1, 1, 1], k=2))
    selector.observe(1, [0, 1], [0], {0: 4.0})
    assert selector.state_to_save()["rates"].tolist() == [0.75, 0.75, 0.25]


def test_a_round_without_an_answer_keeps_the_model_and_reports_no_weight() -> None:
    """The weights of the round before must not be reported again."""
    selector = three_stations()
    ctx = context([1, 1, 1], k=1)
    selector.reset(ctx)
    counts, rng, model = np.zeros(3, dtype=int), ctx.streams.mechanism_select, [np.array([3.0])]
    selector.select(1, [0], [0], 1, counts, rng)
    selector.aggregate(model, {0: [np.array([4.0])]}, [0], [0])
    assert selector.select(2, [], [], 1, counts, rng) == []
    assert selector.aggregate(model, {}, [], [])[0].tolist() == [3.0]
    assert selector.state_for_log().get("weights") == {}


def test_without_places_left_the_round_is_still_scored() -> None:
    """The floor can take all K places; the record then shows this round's scores."""
    selector = three_stations()
    ctx = context([1, 2, 3], k=2)
    selector.reset(ctx)
    chosen = selector.select(
        1, [2], [0, 1, 2], 0, np.zeros(3, dtype=int), ctx.streams.mechanism_select
    )
    assert chosen == []
    assert np.isfinite(np.asarray(selector.state_for_log().get("score"))).all()


# ------------------------------------------------------------------------------------ the start log
def test_the_start_message_says_how_large_a_weight_can_get(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Three rounds, r0 = 0.5 and a step of 0.5: 0.5 x 0.5 x 0.5 = 0.125 is the lowest rate.

    The rate moves after round 1 and after round 2, so round 3 is the last to use it. The larger
    station has a share of 0.75, and 0.75 / 0.125 = 6 is the largest weight.
    """
    mechanism = three_stations(beta=0.5, r0=0.5)
    with caplog.at_level("INFO", logger="ambagai.selection.f3ast"):
        mechanism.reset(context([100, 300], k=1, t=3))
    [record] = caplog.records
    data = getattr(record, EVENT_DATA)
    assert getattr(record, EVENT_NAME) == "f3ast_started"
    assert (data["start_rate"], data["beta"]) == (0.5, 0.5)
    assert data["lowest_possible_rate"] == 0.125 and data["largest_possible_weight"] == 6.0
    assert data["data_shares"].tolist() == [0.25, 0.75]
    assert "starts every rate at 0.5000 and moves it by 0.5 of the way" in record.getMessage()
    assert "never selected would be at 0.1250 in round 3" in record.getMessage()


def test_a_run_of_one_round_has_the_starting_rate_as_its_lowest(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The step is then 1, but round 1 uses the starting rate and no other round follows."""
    mechanism = three_stations(beta=1.0, r0=0.5)
    with caplog.at_level("INFO", logger="ambagai.selection.f3ast"):
        mechanism.reset(context([100, 300], k=1, t=1))
    data = getattr(caplog.records[0], EVENT_DATA)
    assert data["lowest_possible_rate"] == 0.5 and data["largest_possible_weight"] == 1.5


def test_the_lowest_rate_of_the_log_is_the_one_a_forgotten_station_reaches() -> None:
    """Station 1 is never online in 150 rounds, and ends at the rate the start message names."""
    online = np.array([[True, False]] * 150)
    config = resolved(k=1)
    states = play_selections(F3AST(config), online, np.array([10, 30]), 1).states
    start, beta = config.f3ast.r0, config.f3ast.beta
    assert isinstance(start, float) and isinstance(beta, float)
    last = states[-1].get("rate", np.zeros(2))[1]
    assert last == pytest.approx(start * (1 - beta) ** 149)


# ------------------------------------------------------------------------------------- long runs
def made_up_world(seed: int, stations: int = 47, rounds: int = 150) -> tuple[np.ndarray, ...]:
    """Row counts and an availability matrix with chances from 0.3 to 1."""
    rng = np.random.default_rng(seed)
    chances = rng.uniform(0.3, 1.0, stations)
    return rng.integers(20, 300, stations), rng.random((rounds, stations)) < chances


def test_it_only_selects_stations_that_checked_in_and_always_k_of_them() -> None:
    """The round loop's own check runs in every round; here it is looked at once more."""
    rows, online = made_up_world(1)
    online[7] = False
    online[8, 5:] = False
    played = play_selections(F3AST(resolved()), online, rows, k=10)
    for selected, row in zip(played.selected, online, strict=True):
        assert row[selected].all() and len(selected) == min(10, row.sum())
    assert played.selected[7] == []


def test_it_draws_no_random_number() -> None:
    """Every stream is where it started, so a run with F3AST has no luck of its own."""
    rows, online = made_up_world(2)
    played = play_selections(F3AST(resolved()), online, rows, k=10, seed=5)
    assert played.streams.states() == derive_streams(5).states()


def test_a_new_run_forgets_the_one_before() -> None:
    """Playing twice with one object gives the same selections."""
    rows, online = made_up_world(3)
    selector = F3AST(resolved())
    first = play_selections(selector, online, rows, k=10)
    assert play_selections(selector, online, rows, k=10).selected == first.selected


def test_no_weight_can_run_away_within_t_rounds() -> None:
    """A station that is never selected keeps (1 - 1 / 150) of its rate per round.

    After 149 rounds that is 0.9933^149 = 0.369 of 10 / 47, so p / r is at most 2.71 times what it
    was in round 1, whoever is offline for how long.
    """
    rows, online = made_up_world(4)
    online[:-1, 0] = False
    online[-1, 0] = True
    played = play_selections(F3AST(resolved()), online, rows, k=10)
    rates = np.array([state.get("rate") for state in played.states])
    lowest = 10 / 47 * (149 / 150) ** 149
    assert rates.min() == pytest.approx(lowest)
    assert rates[-1, 0] == pytest.approx(lowest)
    assert lowest * 47 / 10 == pytest.approx(1 / 2.71, abs=1e-3)


# ---------------------------------------------------------------------------------- bad settings
def test_an_unresolved_config_is_refused() -> None:
    """r0 and beta follow from K and T, which this section does not know."""
    with pytest.raises(SelectionError, match="use a resolved config"):
        F3AST(SelectionConfig())


def test_a_weight_limit_is_refused_and_not_ignored() -> None:
    """Eq 3.11 has none, and a run that ignored it would have the wrong name."""
    config = SelectionConfig.model_validate({"f3ast": {"beta": 0.1, "r0": 0.2, "weight_clip": 3.0}})
    with pytest.raises(SelectionError, match="weight_clip is not built"):
        F3AST(config)
