"""The participation floor: its rule, its three guarantees and rho = 0 (T-SEL-05, T-SEL-06)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from itertools import pairwise

import numpy as np
import pytest
from numpy.typing import NDArray

from ambagai.config.schema import FloorConfig, ResolvedConfig, SelectionConfig
from ambagai.engine.seeds import derive_streams
from ambagai.selection.base import RunContext, SelectionError
from ambagai.selection.f3ast import F3AST
from ambagai.selection.floor import (
    ParticipationFloor,
    largest_deficit,
    selections_due,
    stations_behind,
)
from tests.floor_sim_reference import reference_availability, reference_run
from tests.selection_only import Played, play_selections
from tests.stand_in_selector import StandInSelector

STATIONS, ROUNDS = 47, 150


def selection(k: int = 10, rounds: int = ROUNDS, **floor: object) -> SelectionConfig:
    """The ``selection`` section of an F3AST run."""
    return ResolvedConfig.model_validate(
        {"fl": {"K": k, "T": rounds}, "selection": {"mechanism": "f3ast", "floor": floor}}
    ).selection


def f3ast_with_floor(k: int = 10, rounds: int = ROUNDS, **floor: object) -> ParticipationFloor:
    """F3AST inside a floor."""
    config = selection(k, rounds, **floor)
    return ParticipationFloor(F3AST(config), config.floor)


def rows_of(seed: int) -> NDArray[np.int64]:
    """Made-up training rows of 47 stations, no two alike in most cases."""
    return np.random.default_rng(seed).integers(20, 300, STATIONS)


def tier_chances() -> NDArray[np.float64]:
    """The chances of scenario S2: 16 stations at 0.878, 15 at 0.791 and 16 at 0.469."""
    return np.repeat([0.878, 0.791, 0.469], [16, 15, 16])


def drawn(chances: NDArray[np.float64], seed: int) -> NDArray[np.bool_]:
    """An availability matrix with independent rounds."""
    return np.random.default_rng(seed).random((ROUNDS, STATIONS)) < chances


# -------------------------------------------------------------------------------------- the rule
def test_a_station_with_exactly_the_selections_due_is_not_behind() -> None:
    """0.07 x 100 is 7.000000000000001 on a computer, and 7 selections are still enough."""
    assert 0.07 * 100 > 7
    assert stations_behind([0, 1], np.array([7, 6]), selections_due(0.07, 100)) == [1]


@pytest.mark.parametrize("rho", [0.05, 0.10, 0.15, 0.20])
def test_the_selections_due_are_exact_in_every_round(rho: float) -> None:
    """Against whole numbers only: rho = 0.15 is 15 / 100, so 100 x due = 15 x t."""
    hundredths = round(rho * 100)
    assert all(100 * selections_due(rho, t) == hundredths * t for t in range(1, 301))


def test_only_stations_the_floor_may_take_are_behind() -> None:
    """Station 2 has no selection either and is not offered."""
    assert stations_behind([3, 0], np.array([1, 9, 0, 0]), Fraction(2)) == [3, 0]


def test_the_deficit_by_hand() -> None:
    """4 due and the counts 5, 3 and 1: the last station is 3 short. Nobody behind gives 0."""
    assert largest_deficit(np.array([5, 3, 1]), Fraction(4)) == 3.0
    assert largest_deficit(np.array([5, 4]), Fraction(4)) == 0.0
    assert largest_deficit(np.array([1]), Fraction(5, 2)) == 1.5


# ----------------------------------------------------------------------------- one round by hand
def first_state(floor: ParticipationFloor, rows: list[int], k: int) -> RunContext:
    """Start a run with a few stations."""
    ctx = RunContext(np.array(rows), k, 150, derive_streams(0), median_time=12.0)
    floor.reset(ctx)
    return ctx


def test_a_round_by_hand() -> None:
    """Round 40 with rho = 0.10: 4 selections are due and K = 3.

    Stations 0 (3 selections) and 2 (1) are behind and online, station 4 (0) is behind and offline.
    The floor takes 2 and then 0. One place is left, and F3AST gives it to station 3, which has the
    most rows of the stations 1 and 3 that remain. The largest deficit is that of station 4.
    """
    floor = f3ast_with_floor(rho=0.10)
    ctx = first_state(floor, [10, 20, 30, 40, 50], k=3)
    counts = np.array([3, 9, 1, 4, 0])
    chosen = floor.select(
        40, [0, 1, 2, 3], [0, 1, 2, 3], 3, counts, ctx.streams.mechanism_select
    )  # fmt: skip
    assert chosen == [2, 0, 3]
    state = floor.state_for_log()
    assert state.get("floor_set_size") == 2
    assert state.get("floor_picks") == [2, 0]
    assert state.get("floor_deficit") == 4.0


def test_with_more_than_k_behind_the_furthest_behind_get_the_places() -> None:
    """Four behind for two places: the counts 0 and 1 win over 2 and 3, and F3AST gets none."""
    floor = f3ast_with_floor(rho=0.10)
    ctx = first_state(floor, [10] * 5, k=2)
    counts = np.array([3, 0, 2, 1, 9])
    everyone = [0, 1, 2, 3, 4]
    chosen = floor.select(40, everyone, everyone, 2, counts, ctx.streams.mechanism_select)
    assert chosen == [1, 3]
    assert floor.state_for_log().get("floor_set_size") == 4


@pytest.mark.parametrize(("k", "waiting"), [(1, 1), (2, None), (3, None)])
def test_the_log_names_a_round_with_more_stations_behind_than_places(
    k: int, waiting: int | None, caplog: pytest.LogCaptureFixture
) -> None:
    """Two of three stations are behind in round 40. With 2 places or more nobody has to wait."""
    floor = f3ast_with_floor(rho=0.10)
    ctx = first_state(floor, [10, 20, 30], k=k)
    everyone = [0, 1, 2]
    with caplog.at_level("INFO", logger="ambagai.selection.floor"):
        floor.select(
            40, everyone, everyone, k, np.array([1, 9, 2]), ctx.streams.mechanism_select
        )  # fmt: skip
    said = (
        []
        if waiting is None
        else [
            f"round 40: 2 checked-in stations are behind the floor and "
            f"only {k} can be selected, so {waiting} wait"
        ]
    )
    assert [record.getMessage() for record in caplog.records] == said


def test_equal_counts_are_drawn_at_random_from_the_floors_own_stream() -> None:
    """In round 1 all 47 are behind with 0 selections. Each gets a place in about 10 of 47 draws."""
    counts = np.zeros(STATIONS, dtype=int)
    floor, everyone = f3ast_with_floor(rho=0.10), list(range(STATIONS))
    ctx = RunContext(rows_of(0), 10, ROUNDS, derive_streams(1), median_time=12.0)
    floor.reset(ctx)
    taken = np.zeros(STATIONS)
    for _ in range(2000):
        taken[floor.select(1, everyone, everyone, 10, counts, ctx.streams.mechanism_select)] += 1
    # 2000 x 10 / 47 = 426 on average, with a spread of 18: five spreads are 92.
    assert taken.sum() == 20_000 and np.abs(taken - 426).max() < 92
    states, start = ctx.streams.states(), derive_streams(1).states()
    assert [name for name in states if states[name] != start[name]] == ["floor_ties"]


def test_the_order_of_stations_can_break_ties() -> None:
    """``selection.floor.tie_break: station_index`` draws nothing."""
    floor = f3ast_with_floor(rho=0.10, tie_break="station_index")
    played = play_selections(floor, np.ones((1, STATIONS), dtype=bool), rows_of(0), k=10)
    assert played.selected == [list(range(10))]
    assert played.streams.states() == derive_streams(0).states()


def test_the_floor_takes_checked_in_stations_also_from_a_blind_mechanism() -> None:
    """E3CS is offered all 47 stations. An offline station that is behind is never a floor pick."""

    class Blind(StandInSelector):
        """The stand-in without a look at who is online."""

        sees_availability = False

    online = np.zeros((1, 6), dtype=bool)
    online[0, [1, 4]] = True
    for candidates, picks in (("checked_in", [1, 4]), ("all", [0, 1, 2])):
        config = FloorConfig(rho=0.10, candidates=candidates, tie_break="station_index")  # type: ignore[arg-type]
        floor = ParticipationFloor(Blind(SelectionConfig()), config)
        assert floor.sees_availability is False
        played = play_selections(floor, online, np.ones(6, dtype=int), k=3)
        assert played.picks == [picks]
        assert len(played.selected[0]) == 3


def test_a_floor_needs_a_run() -> None:
    """Selecting before ``reset`` says what is missing."""
    with pytest.raises(SelectionError, match="call reset"):
        f3ast_with_floor(rho=0.10).select(
            1, [0], [0], 1, np.zeros(1, dtype=int), np.random.default_rng(0)
        )


# ------------------------------------------------------------------- what the mechanism is given
class Listener(StandInSelector):
    """A mechanism that writes down what it is told."""

    def __init__(self, config: SelectionConfig) -> None:
        """Start with empty notes."""
        super().__init__(config)
        self.asked: list[tuple[int, list[int], int]] = []
        self.heard: list[tuple[int, list[int], dict[int, float]]] = []

    def select(
        self,
        t: int,
        candidates: list[int],
        checked_in: list[int],
        k: int,
        counts: np.ndarray,
        rng: np.random.Generator,
    ) -> list[int]:
        """Note the round, the candidates and the places."""
        self.asked.append((t, candidates, k))
        return super().select(t, candidates, checked_in, k, counts, rng)

    def observe(
        self,
        t: int,
        selected: Sequence[int],
        returned: Sequence[int],
        times: Mapping[int, float],
    ) -> None:
        """Note the round, the selection and the times."""
        self.heard.append((t, list(selected), dict(times)))
        super().observe(t, selected, returned, times)


def test_the_mechanism_is_asked_in_every_round_also_when_no_place_is_left() -> None:
    """Round 1 puts all six behind: the floor fills both places and the mechanism gets k = 0.

    By round 3 all six were taken once, and one selection is enough for 0.10 x t until round 10.
    From round 4 on the mechanism fills both places from all six.
    """
    inner = Listener(SelectionConfig())
    floor = ParticipationFloor(inner, FloorConfig(rho=0.10))
    played = play_selections(floor, np.ones((5, 6), dtype=bool), np.ones(6, dtype=int), k=2)
    assert [t for t, _, _ in inner.asked] == [1, 2, 3, 4, 5]
    assert [k for _, _, k in inner.asked] == [0, 0, 0, 2, 2]
    for (_, candidates, _), picks in zip(inner.asked, played.picks, strict=True):
        assert candidates == [station for station in range(6) if station not in picks]
    assert inner.heard == [
        (t, selected, dict.fromkeys(selected, 4.0)) for t, selected in enumerate(played.selected, 1)
    ]


# --------------------------------------------------------------------------------------- rho = 0
@pytest.mark.parametrize("make", [F3AST, StandInSelector], ids=["f3ast", "draws_numbers"])
def test_a_floor_of_0_is_the_published_mechanism_with_the_same_random_draws(make: type) -> None:
    """Ch3 3.4.2: same stations in the same order, same report, every stream at the same place."""
    config, online = selection(rho=0.0), drawn(tier_chances(), 3)
    plain = play_selections(make(config), online, rows_of(3), k=10)
    wrapped = play_selections(
        ParticipationFloor(make(config), config.floor), online, rows_of(3), 10
    )
    assert wrapped.selected == plain.selected
    assert wrapped.streams.states() == plain.streams.states()
    assert not any(wrapped.picks)
    for with_floor, without in zip(wrapped.states, plain.states, strict=True):
        for name, value in without.items():
            np.testing.assert_equal(with_floor.get(name), value)


# -------------------------------------------------------------------------- the three guarantees
def counts_before_each_round(played: Played) -> NDArray[np.int64]:
    """c(s, t) of every round and station, counted again from the selections."""
    chosen = np.zeros((len(played.selected), STATIONS), dtype=np.int64)
    for number, selected in enumerate(played.selected):
        chosen[number, selected] = 1
    return np.cumsum(chosen, axis=0) - chosen


@pytest.mark.parametrize("rho", [0.05, 0.10, 0.15, 0.20])
@pytest.mark.parametrize("seed", range(3))
def test_guarantee_a_a_station_behind_is_selected_when_it_checks_in(rho: float, seed: int) -> None:
    """In every round with at most K behind, all of them are selected.

    With more than K behind the places all go to stations behind, and none that was left out had
    fewer selections than one that was taken. Counted here in hundredths, so nothing is rounded.
    """
    online = drawn(tier_chances(), seed)
    played = play_selections(f3ast_with_floor(rho=rho), online, rows_of(seed), k=10, seed=seed)
    counts, few = counts_before_each_round(played), 0
    for t, (selected, row, count) in enumerate(
        zip(played.selected, online, counts, strict=True), start=1
    ):
        behind = {int(s) for s in np.flatnonzero(row & (100 * count < round(100 * rho) * t))}
        if len(behind) <= 10:
            few += 1
            assert behind <= set(selected)
        else:
            assert set(selected) <= behind
            left_out = behind - set(selected)
            assert max(count[selected]) <= min(count[list(left_out)])
    assert few > ROUNDS / 3


@pytest.mark.parametrize("seed", range(5))
def test_guarantee_b_a_station_that_is_always_online_ends_at_or_above_the_floor(seed: int) -> None:
    """Station 0 has one training row, so F3AST alone would leave it out for the whole run."""
    rows, chances = rows_of(seed), tier_chances()
    rows[0], chances[0] = 1, 1.0
    online = drawn(chances, seed)
    without = play_selections(F3AST(selection(rho=0.0)), online, rows, k=10)
    assert without.counts[0] == 0
    played = play_selections(f3ast_with_floor(rho=0.10), online, rows, k=10, seed=seed)
    assert played.counts[0] >= 15


def test_guarantee_c_a_station_online_too_rarely_misses_the_floor_and_the_run_goes_on() -> None:
    """Online in 10 of 150 rounds, 15 selections would be needed.

    From round 11 on at most K stations are behind, so it is taken every time it checks in. All
    rounds select 10 stations and the others are not held up.
    """
    online = np.ones((ROUNDS, STATIONS), dtype=bool)
    online[:, 5] = False
    online[14::14, 5] = True
    assert online[:, 5].sum() == 10
    played = play_selections(f3ast_with_floor(rho=0.10), online, rows_of(1), k=10)
    assert played.counts[5] == 10
    assert all(len(selected) == 10 for selected in played.selected)
    assert np.delete(played.counts, 5).min() >= 15


# ------------------------------------------------------------------------- against the reference
@pytest.mark.parametrize(("k", "rho"), [(10, 0.05), (10, 0.10), (10, 0.20), (5, 0.10), (15, 0.15)])
@pytest.mark.parametrize("chances", ["S0", "S2"])
def test_the_simulation_behind_chapter_3_gives_the_same_run(
    k: int, rho: float, chances: str
) -> None:
    """Same selections per station, same final rates, same share of places filled by the floor."""
    online_chance = np.ones(STATIONS) if chances == "S0" else tier_chances()
    rows = np.random.default_rng(k).permutation(np.arange(40, 40 + 5 * STATIONS, 5))
    expected = reference_run(rows.tolist(), online_chance.tolist(), k, rho, ROUNDS, seed=k)
    online = reference_availability(online_chance.tolist(), ROUNDS, seed=k)
    floor = f3ast_with_floor(k, rho=rho, tie_break="station_index")
    played = play_selections(floor, online, rows, k)
    assert (played.counts / ROUNDS).tolist() == expected["share"]
    assert floor.state_to_save()["rates"].tolist() == pytest.approx(expected["r"], rel=1e-9)
    filled = sum(map(len, played.picks)) / (k * ROUNDS)
    assert filled == pytest.approx(expected["fl"])
    sizes = [state.get("floor_set_size", 0) for state in played.states]
    assert sum(size > k for size in sizes) == expected["over"]


# ----------------------------------------------------------------------------------- in the logs
def test_the_report_says_what_the_floor_did() -> None:
    """The picks are in S(t), at most K, and the deficit falls once everyone had a turn."""
    online = np.ones((40, STATIONS), dtype=bool)
    played = play_selections(f3ast_with_floor(rho=0.10), online, rows_of(2), k=10)
    for state, selected in zip(played.states, played.selected, strict=True):
        picks, size = state.get("floor_picks", []), state.get("floor_set_size", 0)
        assert list(picks) == selected[: len(picks)] and len(picks) == min(size, 10)
        assert {"weights", "rate", "score", "h_r"} <= set(state)
    # 47 stations at 10 per round: 47, 37, 27, 17 and 7 are behind, then nobody until round 11.
    assert [state.get("floor_set_size") for state in played.states][:10] == [
        47, 37, 27, 17, 7, 0, 0, 0, 0, 0,
    ]  # fmt: skip
    deficits = [state.get("floor_deficit", 0.0) for state in played.states]
    assert deficits[:6] == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5, 0.0])
    assert all(later <= 1 for _, later in pairwise(deficits))
