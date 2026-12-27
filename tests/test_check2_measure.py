"""The arithmetic of validation check 2 on matrices small enough to count by hand (T-EXP-05)."""

from __future__ import annotations

import numpy as np
import pytest

from ambagai.config.schema import ResolvedConfig, ValidationConfig
from ambagai.experiments.check2.assigned import (
    Assigned,
    UnknownScenarioError,
    assigned_availability,
    parse_condition,
)
from ambagai.experiments.check2.events import outside_its_limit
from ambagai.experiments.check2.measure import (
    expected_outage,
    finished_outages,
    follows_original_rule,
    is_accepted,
    measure,
    measure_spread,
    rounds_per_independent_round,
    rounds_to_draw,
    standard_errors,
)
from ambagai.experiments.check2.rules import spread_rule, station_rule, tier_rule

LIMITS = ValidationConfig()


def assigned(*chances: float, stickiness: float = 0.0, tier: str = "low") -> Assigned:
    """What a condition should give some stations of one tier."""
    return Assigned((tier,) * len(chances), np.array(chances), stickiness)


def column(*online: int) -> np.ndarray:
    """One station's rounds, 1 for online."""
    return np.array(online, dtype=np.bool_)[:, None]


# --------------------------------------------------------------------------------- what to expect
@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("S0", [1.0, 1.0, 1.0]),
        ("S1", [0.7, 0.7, 0.7]),
        ("S2", [0.878, 0.791, 0.469]),
        ("S3", [0.878, 0.791, 0.469]),
        ("S4@0.1", [0.878, 0.791, 0.1]),
        ("S4@0.7", [0.878, 0.791, 0.7]),
    ],
)
def test_the_chances_are_those_of_table_3_2(label: str, expected: list[float]) -> None:
    found = assigned_availability(
        ResolvedConfig(), parse_condition(label), ("high", "medium", "low")
    )
    assert found.chances.tolist() == expected
    assert found.stickiness == (0.9 if label == "S3" else 0.0)


def test_a_scenario_nobody_described_stops_the_check() -> None:
    """A new scenario must not pass because nothing is known about it."""
    with pytest.raises(UnknownScenarioError, match="S9"):
        assigned_availability(ResolvedConfig(), parse_condition("S9"), ("low",))


# ------------------------------------------------------------------------------------- the rounds
def test_nineteen_sticky_rounds_count_as_one() -> None:
    assert rounds_per_independent_round(0.9) == pytest.approx(19)
    assert rounds_to_draw(10_000, 0.9) == 190_000
    assert rounds_to_draw(10_000, 0.0) == 10_000


def test_the_limit_is_the_same_with_and_without_long_outages() -> None:
    """That is the point of drawing more rounds. For p = 0.5: root of 0.25 / 10,000 = 0.005."""
    independent = standard_errors(assigned(0.5), 10_000)
    sticky = standard_errors(assigned(0.5, stickiness=0.9), 190_000)
    assert independent == pytest.approx([0.005])
    assert sticky == pytest.approx([0.005])


# ------------------------------------------------------------------------------------ the outages
@pytest.mark.parametrize(
    ("rounds", "outages", "length"),
    [
        ((0, 0, 1, 0, 1, 0), 2, 3),  # the last outage is still running
        ((1, 1, 1), 0, 0),
        ((0, 0, 0), 0, 0),  # never came back, so no length is known
        ((0, 1), 1, 1),
        ((1, 0, 0), 0, 0),
        ((1, 0, 1, 1), 1, 1),
    ],
)
def test_only_finished_outages_count(rounds: tuple[int, ...], outages: int, length: int) -> None:
    count, total = finished_outages(column(*rounds))
    assert (count.tolist(), total.tolist()) == ([outages], [length])


def test_the_expected_outage_is_equation_3_5() -> None:
    assert expected_outage(0.469, 0.9) == pytest.approx(21.32, abs=0.01)
    assert expected_outage(0.5, 0.0) == 2
    assert np.isnan(expected_outage(1.0, 0.0)) and np.isnan(expected_outage(0.0, 0.0))


# ------------------------------------------------------------------------------------- the limits
def test_a_station_that_is_always_online_may_not_miss_one_round() -> None:
    """Its limit is 0, as in S0."""
    online = np.ones((10_000, 2), dtype=np.bool_)
    assert is_accepted(measure("S0", online, assigned(1.0, 1.0), LIMITS))
    online[5, 1] = False
    broken = measure("S0", online, assigned(1.0, 1.0), LIMITS)
    assert broken.stations["inside"].tolist() == [True, False]
    assert not is_accepted(broken) and not follows_original_rule(broken)


def test_a_station_that_is_never_online_is_judged_too() -> None:
    """The config allows a chance of 0. There is no finished outage then, and none is expected."""
    online = np.zeros((10_000, 1), dtype=np.bool_)
    assert is_accepted(measure("S4", online, assigned(0.0), LIMITS))


def test_outages_that_never_end_are_rejected() -> None:
    """A station that should come back half of the time, and does not, has no outage to measure."""
    online = np.zeros((10_000, 1), dtype=np.bool_)
    row = measure("S2", online, assigned(0.5), LIMITS).tiers.iloc[0]
    assert np.isnan(row["mean_outage"]) and not row["outage_inside"]


def test_the_gap_of_a_station_is_compared_with_its_own_limit() -> None:
    """Over 10,000 rounds with p = 0.5 the limit is 3.9 x 0.005 = 0.0195."""
    rng = np.random.default_rng(0)
    for off_by, inside in ((195, True), (196, False)):
        online = np.zeros((10_000, 1), dtype=np.bool_)
        online[rng.permutation(10_000)[: 5_000 + off_by]] = True
        row = measure("S4@0.5", online, assigned(0.5), LIMITS).stations.iloc[0]
        assert row["limit"] == pytest.approx(0.0195)
        assert row["gap"] == pytest.approx(off_by / 10_000)
        assert bool(row["inside"]) is inside


def test_the_original_rule_uses_the_99_percent_interval() -> None:
    """For p = 0.5 and 10,000 rounds: 2.576 x 0.005 = 0.0129 on either side."""
    online = np.zeros((10_000, 1), dtype=np.bool_)
    online[np.random.default_rng(0).permutation(10_000)[:5_150]] = True
    row = measure("S4@0.5", online, assigned(0.5), LIMITS).stations.iloc[0]
    assert (row["interval_low"], row["interval_high"]) == pytest.approx((0.4871, 0.5129), abs=2e-4)
    assert row["inside"] and not row["inside_interval"]


def exact_shares(*online_rounds: int, rounds: int = 10_000) -> np.ndarray:
    """A matrix in which each station is online in exactly the given number of rounds."""
    rng = np.random.default_rng(0)
    order = rng.random((rounds, len(online_rounds))).argsort(axis=0).argsort(axis=0)
    return order < np.array(online_rounds)


def test_a_tier_can_be_off_while_all_of_its_stations_are_inside() -> None:
    """16 stations 0.012 too high: each within 3.9 x 0.005 = 0.0195, the tier not within 0.01."""
    found = measure("S2", exact_shares(*[5_120] * 16), assigned(*[0.5] * 16), LIMITS)
    assert found.stations["inside"].all() and found.tiers["outage_inside"].all()
    assert found.tiers["gap"].tolist() == pytest.approx([0.012])
    assert not is_accepted(found)
    assert station_rule([found], 3.9).passed and not tier_rule([found], 0.01).passed


def test_one_station_off_is_enough_to_fail() -> None:
    """One of 16 is 0.03 too high, so its tier is only 0.03 / 16 = 0.002 off."""
    found = measure("S2", exact_shares(*[5_000] * 15, 5_300), assigned(*[0.5] * 16), LIMITS)
    assert found.stations["inside"].sum() == 15 and found.tiers["inside"].all()
    assert not is_accepted(found)
    assert not station_rule([found], 3.9).passed and tier_rule([found], 0.01).passed


# ------------------------------------------------------------------------------- stations together
def test_the_spread_of_independent_stations_worked_out_by_hand() -> None:
    """Two stations with p = 0.5: root of 0.25 + 0.25 = 0.707."""
    every_case = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 2_500, dtype=np.bool_)
    spread = measure_spread(every_case, assigned(0.5, 0.5), LIMITS)
    assert (spread.observed, spread.expected) == pytest.approx((0.5**0.5, 0.5**0.5))
    assert spread.inside


def test_stations_that_drop_off_together_are_noticed() -> None:
    """Both are online in half of the rounds, as they should be, but always in the same ones."""
    together = np.array([[0, 0], [1, 1]] * 5_000, dtype=np.bool_)
    found = measure("S4@0.5", together, assigned(0.5, 0.5), LIMITS)
    assert found.stations["inside"].all() and found.tiers["inside"].all()
    assert found.spread.observed == pytest.approx(1.0) and not found.spread.inside
    assert not is_accepted(found)
    rule = spread_rule([found], 0.05)
    assert not rule.passed and rule.found == "furthest +41.4% (S4@0.5)"  # 1 / 0.707 = 1.414


def test_the_log_names_the_spread_when_only_that_is_off() -> None:
    """One draw for two stations: each is online as often and as long as it should be."""
    shared = np.random.default_rng(0).random((10_000, 1)) < 0.5
    found = measure("S4@0.5", np.repeat(shared, 2, axis=1), assigned(0.5, 0.5), LIMITS)
    assert outside_its_limit(found, same_chances=True) == ["the spread of the number online"]


def test_the_log_names_everything_that_is_off() -> None:
    """Two stations that never come back, where the simulator promises other chances too."""
    never = np.zeros((10_000, 2), dtype=np.bool_)
    found = measure("S2", never, assigned(0.5, 0.5), LIMITS)
    assert outside_its_limit(found, same_chances=False) == [
        "other chances than Table 3.2",
        "2 of 2 stations",
        "the average of the tiers low",
        "the outages of the tiers low",
        "the spread of the number online",
    ]
    fine = measure("S0", ~never, assigned(1.0, 1.0), LIMITS)
    assert outside_its_limit(fine, same_chances=True) == []


def test_stations_that_take_turns_are_noticed_too() -> None:
    """One online while the other is offline: exactly one per round, so no spread at all."""
    turns = np.array([[0, 1], [1, 0]] * 5_000, dtype=np.bool_)
    assert not measure_spread(turns, assigned(0.5, 0.5), LIMITS).inside


def test_without_any_chance_there_is_no_spread_to_judge() -> None:
    always = measure("S0", np.ones((1_000, 2), dtype=np.bool_), assigned(1.0, 1.0), LIMITS)
    assert always.spread.inside and spread_rule([always], 0.05).passed
