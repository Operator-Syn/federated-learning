"""The recount of the participation floor, by hand and against the floor itself (T-EXP-06)."""

from __future__ import annotations

import numpy as np
import pytest

from ambagai.config.schema import FloorConfig, ResolvedConfig
from ambagai.metrics.floor_audit import FloorRound, audit_floor, count_violations, count_waits
from ambagai.selection.f3ast import F3AST
from ambagai.selection.floor import ParticipationFloor
from tests.selection_only import play_selections


def last_round(
    before: list[list[int]], online: list[int], selected: list[int], places: int, rho: float = 0.5
) -> FloorRound:
    """Audit a run of five stations and return its last round."""
    everyone = [[0, 1, 2, 3, 4]] * len(before)
    return audit_floor([*everyone, online], [*before, selected], rho, places, 5)[-1]


# ------------------------------------------------------------------------------------- by hand
def test_a_round_by_hand() -> None:
    """Round 5 with rho = 0.5: 2.5 selections are due, and the counts are 4, 3, 1, 0 and 0.

    Stations 2, 3 and 4 are behind and station 4 is offline. There are three places. Station 2 is
    selected and station 3 is not, so station 3 was left out. Station 4 is short of 2.5.
    """
    before = [[0, 1], [0, 1], [0, 1], [0, 2]]
    found = last_round(before, online=[0, 1, 2, 3], selected=[0, 1, 2], places=3)
    assert (found.number, found.behind, found.taken, found.waiting) == (5, (2, 3), (2,), (3,))
    assert found.left_out == (3,) and found.passed_over == ()
    assert not found.over_full and not found.order_matters
    assert found.deficit == 2.5
    assert count_violations([found]) == 1


def test_with_too_few_places_only_the_order_can_be_wrong() -> None:
    """Counts 0, 1, 1 and 2 with one place: station 0 has to get it."""
    before = [[1, 2], [3], [3], []]
    right = last_round(before, online=[0, 1, 2, 3], selected=[0], places=1)
    wrong = last_round(before, online=[0, 1, 2, 3], selected=[2], places=1)
    assert right.over_full and right.order_matters
    assert right.waiting == (1, 2, 3) and right.left_out == right.passed_over == ()
    assert wrong.passed_over == (0,) and wrong.left_out == ()
    assert [count_violations([one]) for one in (right, wrong)] == [0, 1]
    # Someone waited in both, which is no mistake by itself.
    assert count_waits([right, wrong]) == 2


def test_a_place_that_goes_to_a_station_with_enough_selections_passes_all_waiting_ones_over() -> (
    None
):
    """Station 0 has 4 selections, 2.5 are due, and three stations with fewer wait for it."""
    found = last_round([[0]] * 4, online=[0, 1, 2, 3], selected=[0, 1], places=2)
    assert found.over_full and found.taken == (1,)
    assert found.passed_over == (2, 3)


def test_equally_far_behind_every_choice_is_right() -> None:
    found = audit_floor([[0, 1, 2]], [[2]], 0.1, 1, 3)[0]
    assert found.over_full and not found.order_matters and found.passed_over == ()


@pytest.mark.parametrize(("t", "selections", "is_behind"), [(100, 7, False), (101, 7, True)])
def test_a_station_exactly_on_the_floor_is_not_behind(
    t: int, selections: int, is_behind: bool
) -> None:
    """0.07 x 100 is 7.000000000000001 in rounded decimals, and 7 selections are enough."""
    before = [[0]] * selections + [[]] * (t - 1 - selections)
    found = audit_floor([[0]] * t, [*before, [0]], 0.07, 1, 1)[-1]
    assert found.behind == ((0,) if is_behind else ())


# ------------------------------------------------------------------------- against the floor itself
@pytest.mark.parametrize(("rho", "k"), [(0.05, 5), (0.10, 10), (0.15, 5), (0.20, 15)])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_floor_and_its_audit_agree(rho: float, k: int, seed: int) -> None:
    """The two are written apart from each other, and give the same F(t), picks and deficit."""
    rng = np.random.default_rng(seed)
    online = rng.random((150, 47)) < np.repeat([0.9, 0.6, 0.15], [16, 16, 15])
    config = ResolvedConfig.model_validate({"fl": {"K": k}, "selection": {"mechanism": "f3ast"}})
    floor = ParticipationFloor(F3AST(config.selection), FloorConfig(rho=rho))
    played = play_selections(floor, online, np.arange(10, 57), k, seed)
    lists = [np.flatnonzero(row).tolist() for row in online]
    audited = audit_floor(lists, played.selected, rho, k, 47)
    assert count_violations(audited) == 0
    for state, found in zip(played.states, audited, strict=True):
        assert state.get("floor_set_size") == len(found.behind)
        assert sorted(state.get("floor_picks", [])) == list(found.taken)
        assert state.get("floor_deficit") == pytest.approx(found.deficit)
