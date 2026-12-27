"""Scenarios S0 to S4 over 10,000 rounds, and S3 outages against Eq 3.5 (T-AV-03 to T-AV-05).

A rate measured over n independent rounds has standard error sqrt(p x (1 - p) / n). With p = 0.7
and n = 10,000 that is sqrt(0.21 / 10,000) = 0.0046, and the tests allow four of them. The seeds
are fixed, so a test that passes once always passes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from ambagai.availability.markov import expected_outage_length, transition_probabilities
from ambagai.availability.scenarios import build_scenario
from ambagai.config.schema import ResolvedConfig
from ambagai.engine.seeds import derive_streams

ROUNDS = 10_000
TIERS = ["high"] * 16 + ["medium"] * 15 + ["low"] * 16
TIER_SLICES = {"high": slice(0, 16), "medium": slice(16, 31), "low": slice(31, 47)}
S2_CHANCES = {"high": 0.878, "medium": 0.791, "low": 0.469}
LOW_TIER_SWEEP = [0.1, 0.3, 0.5, 0.7]

# scenario name and settings -> the chance per tier that Table 3.2 states
INDEPENDENT = [
    ({"scenario": "S0"}, {"high": 1.0, "medium": 1.0, "low": 1.0}),
    ({"scenario": "S1"}, {"high": 0.7, "medium": 0.7, "low": 0.7}),
    ({"scenario": "S2"}, S2_CHANCES),
    *[({"scenario": "S4", "S4_low_tier_p": p}, S2_CHANCES | {"low": p}) for p in LOW_TIER_SWEEP],
]


def config_with(**availability: object) -> ResolvedConfig:
    """The default config with other ``availability`` settings."""
    return ResolvedConfig.model_validate({"availability": availability})


def simulate(seed: int = 0, rounds: int = ROUNDS, **availability: Any) -> NDArray[np.bool_]:
    """Draw one scenario's matrix for the 47 made-up stations."""
    model = build_scenario(config_with(**availability), TIERS)
    return model.generate(rounds, derive_streams(seed).availability)


def outage_lengths(online: NDArray[np.bool_]) -> NDArray[np.int64]:
    """Lengths of all finished runs of offline rounds, over all stations.

    A station's column is padded with an online round before the first one. An outage starts
    where online turns to offline and ends where offline turns to online. One still running at
    the last round has no known length and is left out.
    """
    lengths: list[int] = []
    for column in online.T:
        steps = np.diff(np.concatenate(([True], column)).astype(np.int8))
        starts, ends = np.flatnonzero(steps == -1), np.flatnonzero(steps == 1)
        lengths.extend(ends - starts[: len(ends)])
    return np.array(lengths, dtype=np.int64)


@pytest.mark.parametrize(("settings", "chances"), INDEPENDENT)
def test_independent_scenarios_have_the_table_3_2_rates(
    settings: dict[str, Any], chances: dict[str, float]
) -> None:
    """Every station's online share over 10,000 rounds is within 4 standard errors of its p."""
    online = simulate(**settings)
    assert online.shape == (ROUNDS, 47) and online.dtype == np.bool_
    assigned = np.array([chances[tier] for tier in TIERS])
    allowed = 4 * np.sqrt(assigned * (1 - assigned) / ROUNDS)
    assert (np.abs(online.mean(axis=0) - assigned) <= allowed).all()
    model = build_scenario(config_with(**settings), TIERS)
    assert model.assigned_probability().tolist() == assigned.tolist()


def test_s0_is_all_ones() -> None:
    """Full availability means every station in every round, not almost every one."""
    assert simulate(scenario="S0").all()


def test_independent_draws_do_not_follow_the_round_before_or_another_station() -> None:
    """In S2 neither the previous round nor the neighbouring station says anything.

    The correlation of 10,000 independent pairs has standard error 1 / sqrt(10,000) = 0.01.
    """
    online = simulate(scenario="S2").astype(float)
    for station in range(47):
        assert abs(np.corrcoef(online[:-1, station], online[1:, station])[0, 1]) < 0.045
    between = np.corrcoef(online.T) - np.eye(47)
    assert np.abs(between).max() < 0.045


def test_s3_keeps_the_s2_averages() -> None:
    """Over 10,000 rounds and 10 seeds each tier's online share is within 0.01 of its S2 chance."""
    runs = np.concatenate([simulate(seed, scenario="S3") for seed in range(10)])
    for tier, stations in TIER_SLICES.items():
        assert abs(runs[:, stations].mean() - S2_CHANCES[tier]) < 0.01, tier


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("tier", ["high", "medium", "low"])
def test_s3_outages_last_as_long_as_eq_3_5_says(tier: str, seed: int) -> None:
    """The mean outage over 10,000 rounds is within 10 percent of L, in every tier (CP2)."""
    lengths = outage_lengths(simulate(seed, scenario="S3")[:, TIER_SLICES[tier]])
    expected = 1 / (0.1 * S2_CHANCES[tier])
    assert abs(lengths.mean() - expected) < 0.1 * expected


def test_s3_moves_between_states_with_the_eq_3_5_chances() -> None:
    """Measured low-tier transitions match 0.1 x 0.469 = 0.0469 and 0.1 x 0.531 = 0.0531."""
    online = simulate(scenario="S3")[:, TIER_SLICES["low"]]
    before, after = online[:-1], online[1:]
    assert abs(after[~before].mean() - 0.0469) < 0.004
    assert abs((~after[before]).mean() - 0.0531) < 0.004


def test_s3_first_round_uses_the_tier_chance() -> None:
    """Over 2,000 seeds a low-tier station starts online 0.469 of the time.

    16 stations x 2,000 seeds = 32,000 draws, so the standard error is 0.0028.
    """
    first = [
        simulate(seed, rounds=1, scenario="S3")[0, TIER_SLICES["low"]].mean()
        for seed in range(2_000)
    ]
    assert abs(np.mean(first) - 0.469) < 4 * 0.0028


def test_stickiness_zero_gives_the_independent_s2_matrix() -> None:
    """With lambda = 0 both transition chances reduce to pi, so S3 is S2, draw for draw."""
    for seed in range(5):
        s3 = simulate(seed, scenario="S3", S3_stickiness=0.0)
        assert np.array_equal(s3, simulate(seed, scenario="S2"))


def test_eq_3_5_by_hand() -> None:
    """pi = 0.5 and lambda = 0.8: 0.2 x 0.5 = 0.1 both ways, and L = 1 / 0.1 = 10 rounds.

    The low tier gives 1 / 0.0469 = 21.3 rounds, the "about 21" of Ch3 3.4.10.
    """
    back, off = transition_probabilities(np.array([0.5]), 0.8)
    assert back == pytest.approx([0.1]) and off == pytest.approx([0.1])
    assert expected_outage_length(np.array([0.5]), 0.8) == pytest.approx([10])
    assert expected_outage_length(np.array([0.469]), 0.9) == pytest.approx([21.32], abs=0.01)


def test_a_station_that_never_comes_back_has_an_endless_outage() -> None:
    """pi = 0 gives no chance of coming back: L is infinite, with no division warning."""
    with np.errstate(all="raise"):
        assert expected_outage_length(np.array([0.0]), 0.9).tolist() == [np.inf]


@pytest.mark.parametrize("scenario", ["S0", "S1", "S2", "S3"])
def test_a_longer_run_starts_with_the_same_rounds(scenario: str) -> None:
    """Raising T from 150 to 200 (Ch3 3.4.10) keeps the first 150 rounds as they were."""
    short, long = (simulate(3, rounds, scenario=scenario) for rounds in (150, 200))
    assert np.array_equal(short, long[:150])


def test_s4_says_which_setting_is_missing() -> None:
    """S4 without its sweep value stops with the key to set and the values to choose from."""
    with pytest.raises(ValueError, match=r"S4_low_tier_p.*\[0.1, 0.3, 0.5, 0.7\]"):
        build_scenario(config_with(scenario="S4"), TIERS)
