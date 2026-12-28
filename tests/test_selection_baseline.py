"""The baseline: uniform draws, blind to availability, averaged by FedAvg (T-SEL-02)."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest
from scipy import stats

from ambagai.config.schema import SelectionConfig
from ambagai.engine.seeds import derive_streams
from ambagai.selection.base import RunContext, SelectionError
from ambagai.selection.baseline import BaselineFedAvg, draw_uniform

STATIONS = 47
EVERYONE = list(range(STATIONS))
NO_COUNTS = np.zeros(STATIONS, dtype=int)


def started_baseline(seed: int = 0) -> tuple[BaselineFedAvg, np.random.Generator]:
    """A baseline ready for round 1, and its random stream."""
    streams = derive_streams(seed)
    selector = BaselineFedAvg(SelectionConfig())
    selector.reset(RunContext(np.arange(100, 147), K=10, T=150, streams=streams, median_time=12.0))
    return selector, streams.baseline_select


# -------------------------------------------------------------------------------- uniform draw
@pytest.mark.parametrize("k", [1, 5, 10, 15, 47])
def test_a_draw_gives_k_different_stations_in_order(k: int) -> None:
    """Every size in the study's grid, one station, and all of them."""
    rng = derive_streams(1).baseline_select
    for _ in range(200):
        drawn = draw_uniform(STATIONS, k, rng)
        assert len(set(drawn)) == k
        assert drawn == sorted(drawn)
        assert 0 <= drawn[0] and drawn[-1] < STATIONS


@pytest.mark.parametrize("k", [0, 48, -1])
def test_an_impossible_draw_is_refused(k: int) -> None:
    """The message names both numbers."""
    with pytest.raises(SelectionError, match=f"{k} different stations out of 47"):
        draw_uniform(STATIONS, k, derive_streams(0).baseline_select)


def test_every_station_is_drawn_equally_often() -> None:
    """Chi-square over 20,000 draws of 10 out of 47, 20,000 x 10 / 47 = 4,255 expected each.

    Without replacement the counts vary less than the usual chi-square assumes, by the factor
    (47 - 10) / (47 - 1), so the statistic is divided by it first.
    """
    rng = derive_streams(2).baseline_select
    drawn = np.array([draw_uniform(STATIONS, 10, rng) for _ in range(20_000)])
    observed = np.bincount(drawn.ravel(), minlength=STATIONS)
    expected = drawn.size / STATIONS
    statistic = ((observed - expected) ** 2 / expected).sum() * (STATIONS - 1) / (STATIONS - 10)
    assert stats.chi2.sf(statistic, STATIONS - 1) > 0.001


def test_every_set_of_stations_is_equally_likely() -> None:
    """With 2 out of 6 there are 15 pairs. 15,000 draws give each about 1,000 (chi-square)."""
    rng = derive_streams(3).baseline_select
    drawn = [tuple(draw_uniform(6, 2, rng)) for _ in range(15_000)]
    observed = [drawn.count(pair) for pair in combinations(range(6), 2)]
    assert sum(observed) == 15_000
    assert stats.chisquare(observed).pvalue > 0.001


# --------------------------------------------------------------------------------- blindness
def test_the_draw_ignores_who_is_online_and_who_was_selected_before() -> None:
    """The same stream gives the same picks whatever V(t), the counts and the round are."""
    (first, rng_first), (second, rng_second) = started_baseline(4), started_baseline(4)
    lopsided = np.arange(STATIONS) * 3
    for t in range(1, 51):
        blind = first.select(t, EVERYONE, [], 10, NO_COUNTS, rng_first)
        other = second.select(t + 7, EVERYONE, [0, 1, 2], 10, lopsided, rng_second)
        assert blind == other
        second.observe(t, other, other, dict.fromkeys(other, 4.0))


def test_the_baseline_can_select_a_station_that_is_offline() -> None:
    """With nobody online it still picks K stations; those slots are wasted (Ch3 3.4.1)."""
    selector, rng = started_baseline()
    assert len(selector.select(1, EVERYONE, [], 10, NO_COUNTS, rng)) == 10


@pytest.mark.parametrize("candidates", [EVERYONE[:-1], EVERYONE + [46], EVERYONE[:-1] + [47], []])
def test_a_shortened_station_list_is_refused(candidates: list[int]) -> None:
    """A list of online stations would quietly make the baseline see availability."""
    selector, rng = started_baseline()
    with pytest.raises(SelectionError, match="all 47 stations"):
        selector.select(1, candidates, EVERYONE, 10, NO_COUNTS, rng)


def test_the_same_seed_repeats_the_whole_sequence_and_another_seed_does_not() -> None:
    """150 rounds from seed 5 twice, and from seed 6."""

    def sequence(seed: int) -> list[list[int]]:
        selector, rng = started_baseline(seed)
        return [selector.select(t, EVERYONE, [], 10, NO_COUNTS, rng) for t in range(1, 151)]

    assert sequence(5) == sequence(5)
    assert sequence(5) != sequence(6)


def test_k_47_selects_every_station() -> None:
    """The CP3 case: with K = 47 nobody is left out."""
    selector, rng = started_baseline()
    assert selector.select(1, EVERYONE, EVERYONE, 47, NO_COUNTS, rng) == EVERYONE


# ------------------------------------------------------------------------------ whole mechanism
def test_a_round_is_averaged_and_its_weights_are_reported() -> None:
    """Stations 0 and 46 have 100 and 146 rows, so the weights are 100 / 246 and 146 / 246."""
    selector, _ = started_baseline()
    updates = {0: [np.array([0.0], np.float32)], 46: [np.array([246.0], np.float32)]}
    model = selector.aggregate([np.array([9.0], np.float32)], updates, [0, 5, 46], [0, 46])
    assert model[0].tolist() == pytest.approx([146.0])
    assert selector.state_for_log() == {"weights": {0: 100 / 246, 46: 146 / 246}}


def test_the_reported_weights_belong_to_the_last_round_only() -> None:
    """An empty round after a normal one reports no weight, and a new run starts clean."""
    selector, _ = started_baseline()
    model = [np.array([1.0], np.float32)]
    selector.aggregate(model, {3: model}, [3], [3])
    assert selector.state_for_log() == {"weights": {3: 1.0}}
    selector.aggregate(model, {}, [3], [])
    assert selector.state_for_log() == {"weights": {}}
    selector.aggregate(model, {3: model}, [3], [3])
    selector.reset(
        RunContext(np.array([1, 1]), K=1, T=1, streams=derive_streams(0), median_time=12.0)
    )
    assert selector.state_for_log() == {"weights": {}}


@pytest.mark.parametrize("returned", [[], [3, 4], [4]])
def test_a_model_from_a_station_that_did_not_return_is_refused(returned: list[int]) -> None:
    """Otherwise a mix-up with nobody returned would look like a normal empty round."""
    selector, _ = started_baseline()
    model = [np.array([1.0], np.float32)]
    with pytest.raises(SelectionError, match="sent a model"):
        selector.aggregate(model, {3: model}, [3, 4], returned)


def test_the_baseline_learns_nothing_that_a_saved_point_needs() -> None:
    """Its choices depend on the random stream alone, which the round loop saves."""
    selector, _ = started_baseline()
    assert selector.state_to_save() == {}
    selector.restore({})
    assert len(selector.select(5, EVERYONE, [], 10, NO_COUNTS, np.random.default_rng(0))) == 10


def test_a_round_before_reset_is_refused() -> None:
    """The message names the missing call."""
    selector = BaselineFedAvg(SelectionConfig())
    with pytest.raises(SelectionError, match="reset"):
        selector.select(1, EVERYONE, [], 10, NO_COUNTS, derive_streams(0).baseline_select)
