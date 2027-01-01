"""E3CS's chances, draw and weight update against Huang et al. (2022), Eq 15 to 23 (T-SEL-08)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import root_scalar

from ambagai.selection.chances import Chances, allocate_chances, draw_stations, raise_weights


def chances_by_search(weights: np.ndarray, k: int, minimum: float) -> np.ndarray:
    """Eq 17, and Eq 18 with the cap found by a plain search instead of the paper's cases."""
    shared = k - weights.size * minimum

    def allocate(cap: float) -> np.ndarray:
        """The chances when no weight counts for more than the cap."""
        capped = np.minimum(weights, cap)
        return minimum + shared * capped / capped.sum()

    if allocate(np.inf).max() <= 1:
        return allocate(np.inf)
    lowest, highest = np.log(weights.min()), np.log(weights.max())
    found = root_scalar(lambda cap: allocate(np.exp(cap)).max() - 1, bracket=(lowest, highest))
    return allocate(np.exp(found.root))


# ------------------------------------------------------------------------------------ the chances
def test_the_hand_example() -> None:
    """Weights 1, 1, 1, 2, two places, minimum 0.25: 0.25 + 1 / 5 = 0.45 and 0.25 + 2 / 5 = 0.65."""
    chances = allocate_chances(np.log([1.0, 1.0, 1.0, 2.0]), k=2, minimum=0.25)
    assert chances.values == pytest.approx([0.45, 0.45, 0.45, 0.65])
    assert not chances.overflowed.any()


def test_a_chance_above_one_is_cut_and_the_rest_goes_to_the_others() -> None:
    """Weights 1, 1, 8 and two places would give 1.6. It becomes 1, and the others get 0.5 each."""
    chances = allocate_chances(np.log([1.0, 1.0, 8.0]), k=2, minimum=0.0)
    assert chances.values == pytest.approx([0.5, 0.5, 1.0])
    assert chances.overflowed.tolist() == [False, False, True]


@pytest.mark.parametrize("part", [0.0, 0.5, 0.8, 1.0])
def test_random_weights_match_a_plain_search_for_the_cap(part: float) -> None:
    """The paper's quotas, 47 stations, weights from nearly equal to very uneven."""
    rng = np.random.default_rng(0)
    for spread in np.repeat([0.1, 1.0, 3.0, 8.0], 25):
        k = int(rng.choice([1, 5, 10, 15, 46]))
        minimum = part * k / 47
        log_weights = rng.normal(0, spread, size=47)
        chances = allocate_chances(log_weights, k, minimum)
        expected = chances_by_search(np.exp(log_weights - log_weights.max()), k, minimum)
        np.testing.assert_allclose(chances.values, expected, atol=1e-6)
        assert chances.values.sum() == pytest.approx(k)
        assert chances.values.min() >= minimum - 1e-12
        assert chances.values.max() <= 1


def test_equal_weights_and_a_full_quota_both_give_equal_chances() -> None:
    """The first round, and sigma = k / K, where E3CS is a uniform draw (p. 7)."""
    first = allocate_chances(np.zeros(47), k=10, minimum=5 / 47)
    full = allocate_chances(np.arange(47.0), k=10, minimum=10 / 47)
    assert first.values == pytest.approx(np.full(47, 10 / 47))
    assert full.values == pytest.approx(np.full(47, 10 / 47))


def test_as_many_places_as_stations_gives_everyone_a_chance_of_one() -> None:
    """K = 47 leaves nothing to choose."""
    chances = allocate_chances(np.arange(47.0), k=47, minimum=0.0)
    assert chances.values == pytest.approx(np.ones(47))


def test_only_the_ratios_of_the_weights_count() -> None:
    """Weights of e^5000 cannot be written as a number and still give the same chances."""
    log_weights = np.random.default_rng(1).normal(size=47)
    small = allocate_chances(log_weights, k=10, minimum=0.05)
    large = allocate_chances(log_weights + 5000, k=10, minimum=0.05)
    np.testing.assert_allclose(small.values, large.values, rtol=1e-9)


def test_extreme_ratios_still_give_usable_chances() -> None:
    """Three stations far ahead of 44 others take a chance of 1; seven places are left to share."""
    log_weights = np.zeros(47)
    log_weights[:3] = 9000
    chances = allocate_chances(log_weights, k=10, minimum=0.0)
    assert chances.values[:3] == pytest.approx([1, 1, 1])
    assert chances.values[3:] == pytest.approx(np.full(44, 7 / 44))


# --------------------------------------------------------------------------------------- the draw
def test_a_draw_gives_k_different_stations_in_order() -> None:
    """Drawn from a list of stations that has gaps."""
    rng = np.random.default_rng(2)
    stations = [3, 8, 11, 20, 46]
    for _ in range(200):
        drawn = draw_stations(stations, np.array([0.1, 0.9, 1.0, 0.5, 0.5]), 3, rng)
        assert drawn == sorted(set(drawn))
        assert len(drawn) == 3
        assert set(drawn) <= set(stations)


def test_the_draw_goes_one_station_after_another() -> None:
    """Chances 0.5, 0.3 and 0.2, two draws. The pair (0, 1) can come in two orders:
    0.5 x 0.3 / 0.5 + 0.3 x 0.5 / 0.7 = 0.300 + 0.214 = 0.514.
    """
    rng = np.random.default_rng(3)
    chances = np.array([0.5, 0.3, 0.2])
    drawn = [tuple(draw_stations([0, 1, 2], chances, 2, rng)) for _ in range(20_000)]
    assert drawn.count((0, 1)) / 20_000 == pytest.approx(0.3 + 0.15 / 0.7, abs=0.015)


# ------------------------------------------------------------------------------------ the weights
def test_only_a_success_raises_a_weight_and_a_small_chance_raises_it_more() -> None:
    """A step of 0.05 and chances 0.5 and 0.1 give 0.05 / 0.5 = 0.1 and 0.05 / 0.1 = 0.5."""
    chances = Chances(np.array([0.5, 0.1, 0.4]), np.zeros(3, dtype=bool))
    before = np.array([1.0, 1.0, 1.0])
    after = raise_weights(before, chances, succeeded=[0, 1], step=0.05)
    assert after == pytest.approx([1.1, 1.5, 1.0])
    assert before.tolist() == [1.0, 1.0, 1.0]


def test_a_station_whose_chance_was_cut_keeps_its_weight() -> None:
    """The second line of Eq 16."""
    chances = Chances(np.array([1.0, 0.5]), np.array([True, False]))
    assert raise_weights(np.zeros(2), chances, [0, 1], step=0.1) == pytest.approx([0.0, 0.2])
