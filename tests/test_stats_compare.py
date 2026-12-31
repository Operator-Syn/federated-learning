"""Paired comparisons from values by seed to the outperform verdict (T-STAT-04 and 06)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import get_args

import pytest
from statsmodels.stats.multitest import multipletests

from ambagai.config.loader import load_config
from ambagai.config.schema import StatsConfig, TestedMetric
from ambagai.stats.compare import (
    CANNOT_DECIDE,
    HIGHER,
    LOWER,
    NO_DIFFERENCE,
    NOT_TESTED,
    compare_pairs,
)
from ambagai.stats.measures import MEASURES, NoReaderError
from ambagai.stats.outperform import outperform
from ambagai.stats.pairs import Comparison, PairError, pair_by_seed

SEEDS = list(range(10))
SCENARIOS = load_config("exp3").exp3.scenarios
FIVE = ["overall_test_ba", "min_u", "low_tier_mean_ba", "time_to_tau", "mean_round_duration"]


def comparison(scenario: str, metric: str, differences: Sequence[float | None]) -> Comparison:
    """Two sides with these differences between them; None is a run without a value."""
    second = {seed: 0.5 + 0.01 * seed for seed in SEEDS}
    first = {
        seed: None if gap is None else second[seed] + gap
        for seed, gap in zip(SEEDS, differences, strict=True)
    }
    return Comparison(scenario, metric, first, second)


UP = [0.010 + 0.001 * seed for seed in SEEDS]
DOWN = [-gap for gap in UP]
MIXED = [gap * (-1) ** seed for seed, gap in enumerate(UP)]


def exp3(metrics: Sequence[str], min_u: Sequence[float], accuracy: Sequence[float]) -> list:
    """Every scenario of Experiment 3; all measures but accuracy differ like ``min_u``."""
    return [
        comparison(scenario, metric, accuracy if metric == "overall_test_ba" else min_u)
        for scenario in SCENARIOS
        for metric in metrics
    ]


# ------------------------------------------------------------------------------------- the pairs
def test_values_are_paired_by_seed_and_not_by_place() -> None:
    """The sides list their seeds in another order."""
    pair = Comparison("S2", "min_u", {0: 0.12, 1: 0.10}, {1: 0.05, 0: 0.04})
    assert pair_by_seed(pair, [0, 1]).differences == pytest.approx([0.08, 0.05])


def test_equal_differences_are_equal_to_the_last_digit() -> None:
    """0.12 - 0.04 and 0.10 - 0.02 differ in the 17th digit, and so would their ranks."""
    assert 0.12 - 0.04 != 0.10 - 0.02
    pair = Comparison("S2", "min_u", {0: 0.12, 1: 0.10}, {0: 0.04, 1: 0.02})
    assert len(set(pair_by_seed(pair, [0, 1]).differences)) == 1
    # The noise of a time is larger, because the numbers are.
    long = Comparison("S2", "mean_round_duration", {0: 100000.3, 1: 3.3}, {0: 100000.1, 1: 3.1})
    assert len(set(pair_by_seed(long, [0, 1]).differences)) == 1


@pytest.mark.parametrize(
    ("first", "message"),
    [
        ({0: 0.1}, r"S2, min_u: .* first side lacks seeds \[1\]"),
        ({0: 0.1, 2: 0.1}, r"lacks seeds \[1\] and has seeds \[2\] that are not planned"),
        ({0: 0.1, 1: None}, r"seeds \[1\] have no number"),
        ({0: 0.1, 1: float("nan")}, r"seeds \[1\] have no number"),
    ],
)
def test_runs_that_are_no_pairs_stop(first: dict[int, float | None], message: str) -> None:
    with pytest.raises(PairError, match=message):
        pair_by_seed(Comparison("S2", "min_u", first, {0: 0.1, 1: 0.1}), [0, 1])


def test_the_settings_and_the_measures_have_the_same_names() -> None:
    assert set(get_args(TestedMetric)) == set(MEASURES)
    with pytest.raises(NoReaderError, match="tau.json"):
        MEASURES["time_to_tau"].read({})


# ------------------------------------------------------------------------------- one experiment
def test_experiment_3_is_one_family_of_16() -> None:
    """Two measures in eight scenarios. All ten seeds agree everywhere: 16 x 2 / 1024."""
    results = compare_pairs("exp3", exp3(["overall_test_ba", "min_u"], UP, DOWN), SEEDS,
                            StatsConfig())  # fmt: skip
    assert {(one.family, one.family_size) for one in results} == {("exp3", 16)}
    assert {one.p for one in results} == {2 / 1024}
    assert {one.p_corrected for one in results} == {16 * 2 / 1024}
    assert [one.outcome for one in results] == [LOWER, HIGHER] * 8


def test_one_family_per_measure_is_less_strict() -> None:
    """Two families of eight: 8 x 2 / 1024."""
    settings = StatsConfig(holm_family="per_metric")
    results = compare_pairs("exp3", exp3(["overall_test_ba", "min_u"], UP, DOWN), SEEDS, settings)
    assert {one.family_size for one in results} == {8}
    assert {one.p_corrected for one in results} == {8 * 2 / 1024}


def test_five_measures_in_eight_scenarios_can_show_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """40 x 2 / 1024 = 0.078. The plan's first list, and why it is not the default."""
    settings = StatsConfig.model_validate({"tested": {"exp3": FIVE}})
    with caplog.at_level(logging.INFO):
        results = compare_pairs("exp3", exp3(FIVE, UP, UP), SEEDS, settings)
    assert {one.outcome for one in results} == {CANNOT_DECIDE}
    assert {one.smallest_corrected for one in results} == {40 * 2 / 1024}
    [warning] = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert "none of them could be" in warning.message
    assert all("cannot decide" in r.message for r in caplog.records if ", p " in r.message)
    verdict = outperform("S2", results)
    assert not verdict.outperforms and not verdict.decidable


def test_the_defaults_can_all_be_significant() -> None:
    """Experiments 1 and 3 with their own lists and scenarios, and all ten seeds in agreement."""
    settings = load_config().stats
    for experiment, labels in (("exp1", SCENARIOS[1:]), ("exp3", SCENARIOS)):
        every = [comparison(s, m, UP) for s in labels for m in settings.tested[experiment]]
        results = compare_pairs(experiment, every, SEEDS, settings)
        assert {one.outcome for one in results} == {HIGHER}, experiment
        assert results[0].family_size == len(labels) * len(settings.tested[experiment]) <= 25
    assert settings.tested["exp2"] == []


def test_the_corrected_values_are_those_of_statsmodels() -> None:
    """A family with clear, weak and no differences."""
    gaps = [UP, DOWN, MIXED, [-UP[0], *UP[1:]], [*UP[:7], *DOWN[7:]], [0.0, *UP[1:]], MIXED, UP]
    every = [
        comparison(scenario, metric, gap)
        for scenario, gap in zip(SCENARIOS, gaps, strict=True)
        for metric in ("overall_test_ba", "min_u")
    ]
    results = compare_pairs("exp3", every, SEEDS, StatsConfig())
    wanted = multipletests([one.p for one in results], method="holm")[1]
    assert [one.p_corrected for one in results] == pytest.approx(wanted.tolist())


def test_a_measure_outside_the_settings_has_an_interval_and_no_p() -> None:
    """It does not make the family larger either."""
    every = exp3(["overall_test_ba", "min_u", "mean_round_duration"], UP, MIXED)
    results = compare_pairs("exp3", every, SEEDS, StatsConfig())
    duration = results[2]
    assert (duration.outcome, duration.p, duration.family) == (NOT_TESTED, None, None)
    assert duration.difference is not None and duration.difference.mean == pytest.approx(0.0145)
    assert results[0].family_size == 16


def test_a_run_that_never_reached_tau_drops_its_pair() -> None:
    """Eight pairs are left; with none left, p is 1 and the test still counts in the family."""
    settings = StatsConfig.model_validate({"tested": {"exp3": ["time_to_tau"]}})
    never = [None, None, *UP[2:]]
    some, nothing = compare_pairs("exp3", [comparison("S2", "time_to_tau", never),
                                           comparison("S4@0.1", "time_to_tau", [None] * 10)],
                                  SEEDS, settings)  # fmt: skip
    assert (some.n_pairs, some.dropped_seeds, some.p) == (8, [0, 1], 2 / 2**8)
    assert (some.p_corrected, some.family_size) == (2 * 2 / 2**8, 2)
    assert (nothing.n_pairs, nothing.difference, nothing.p) == (0, None, 1.0)
    assert (some.outcome, nothing.outcome) == (HIGHER, CANNOT_DECIDE)


def test_a_forgotten_or_repeated_comparison_stops() -> None:
    """Both would change the correction of all the others."""
    every = exp3(["overall_test_ba", "min_u"], UP, UP)
    with pytest.raises(PairError, match=r"S0: stats.tested asks for overall_test_ba"):
        compare_pairs("exp3", every[1:], SEEDS, StatsConfig())
    with pytest.raises(PairError, match=r"more than once: S0, overall_test_ba"):
        compare_pairs("exp3", [*every, every[0]], SEEDS, StatsConfig())
    with pytest.raises(PairError, match="no line for exp4"):
        compare_pairs("exp4", every, SEEDS, StatsConfig())


# ----------------------------------------------------------------------------------- the verdict
@pytest.mark.parametrize(
    ("min_u", "accuracy", "wanted"),
    [
        (UP, UP, (True, True, True)),
        (UP, MIXED, (True, True, True)),
        (UP, DOWN, (True, False, False)),
        (MIXED, UP, (False, True, False)),
        (DOWN, MIXED, (False, True, False)),
        (DOWN, DOWN, (False, False, False)),
    ],
)
def test_the_rule_of_research_question_5(
    min_u: list[float],
    accuracy: list[float],
    wanted: tuple[bool, bool, bool],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Participation significantly higher and accuracy not significantly lower, both at once."""
    settings = StatsConfig()
    results = compare_pairs(
        "exp3", exp3(["overall_test_ba", "min_u"], min_u, accuracy), SEEDS, settings
    )
    with caplog.at_level(logging.INFO):
        found = outperform("S3", results)
    assert (found.min_u_higher, found.ba_not_lower, found.outperforms) == wanted
    assert found.decidable and found.scenario == "S3"
    assert ("does not outperform" in caplog.messages[-1]) == (not wanted[2])
    # Both halves in words, because a reader of the log goes by them.
    said = caplog.messages[-1].partition(": lowest participation rate ")[2]
    assert said == (
        f"{'' if wanted[0] else 'not '}significantly higher, balanced accuracy "
        f"{'not ' if wanted[1] else ''}significantly lower"
    )


def test_the_log_gives_the_answer_that_the_table_gives(caplog: pytest.LogCaptureFixture) -> None:
    """Two seeds can never decide, so the log must not say that the mechanism lost."""
    wanted = exp3(["overall_test_ba", "min_u"], MIXED, UP)
    two = [
        Comparison(one.scenario, one.metric, {s: one.first[s] for s in (0, 1)},
                   {s: one.second[s] for s in (0, 1)})
        for one in wanted
    ]  # fmt: skip
    with caplog.at_level(logging.INFO):
        assert not outperform("S3", compare_pairs("exp3", two, [0, 1], StatsConfig())).decidable
    assert "S3: cannot decide whether" in caplog.messages[-1]
    assert "does not outperform" not in caplog.messages[-1]


def test_cannot_decide_is_not_no_difference() -> None:
    """Ten mixed seeds could have shown a difference and did not. Two seeds never can."""
    metrics = ["overall_test_ba", "min_u"]
    ten = compare_pairs("exp3", exp3(metrics, MIXED, MIXED), SEEDS, StatsConfig())
    assert {one.outcome for one in ten} == {NO_DIFFERENCE}
    two = [
        Comparison(one.scenario, one.metric, {s: one.first[s] for s in (0, 1)},
                   {s: one.second[s] for s in (0, 1)})
        for one in exp3(metrics, UP, UP)
    ]  # fmt: skip
    assert {one.outcome for one in compare_pairs("exp3", two, [0, 1], StatsConfig())} == {
        CANNOT_DECIDE
    }


@pytest.mark.parametrize("n_equal", [7, 10])
@pytest.mark.parametrize("alike", ["min_u", "overall_test_ba"])
def test_mostly_equal_seeds_are_a_finding(
    alike: str, n_equal: int, caplog: pytest.LogCaptureFixture
) -> None:
    """Seven equal seeds leave three pairs. Ten seeds could have shown a difference, and did not."""
    gaps = {"min_u": UP, "overall_test_ba": UP} | {alike: [0.0] * n_equal + UP[n_equal:]}
    every = exp3(["overall_test_ba", "min_u"], gaps["min_u"], gaps["overall_test_ba"])
    with caplog.at_level(logging.INFO):
        results = compare_pairs("exp3", every, SEEDS, StatsConfig())
    found = [one for one in results if one.metric == alike]
    assert {(one.outcome, one.n_equal) for one in found} == {(NO_DIFFERENCE, n_equal)}
    assert {one.smallest_corrected for one in results} == {16 * 2 / 1024}
    assert f"{NO_DIFFERENCE} ({n_equal} of 10 pairs are equal)" in caplog.text
    verdict = outperform("S2", results)
    assert verdict.decidable
    # Accuracy that is the same is not lower. Participation that is the same is not higher.
    assert verdict.outperforms == (alike == "overall_test_ba")


def test_equal_pairs_do_not_rescue_too_few_seeds() -> None:
    """Two seeds could show nothing, equal or not, and the verdict stays open."""
    every = [
        Comparison(scenario, metric, {0: 0.5, 1: 0.5}, {0: 0.5, 1: 0.5})
        for scenario in SCENARIOS
        for metric in ("overall_test_ba", "min_u")
    ]
    results = compare_pairs("exp3", every, [0, 1], StatsConfig())
    assert {(one.outcome, one.n_equal) for one in results} == {(CANNOT_DECIDE, 2)}
    assert not outperform("S2", results).decidable


def test_missing_values_can_still_leave_a_test_undecided() -> None:
    """Three of ten seeds reached tau. A value that is not there says nothing, 2 / 8 at best."""
    settings = StatsConfig.model_validate({"tested": {"exp3": ["time_to_tau"]}})
    [found] = compare_pairs(
        "exp3", [comparison("S2", "time_to_tau", [None] * 7 + UP[7:])], SEEDS, settings
    )
    assert (found.outcome, found.n_pairs, found.n_equal) == (CANNOT_DECIDE, 3, 0)
    assert found.smallest_corrected == 2 / 8


def test_every_measure_reads_its_own_field() -> None:
    """Six different numbers, so a mix-up such as another tier shows."""
    run = {
        "overall_test_ba": 0.1, "overall_val_ba_final": 0.2, "min_u": 0.3,
        "tier_mean_ba": {"high": 0.4, "medium": 0.5, "low": 0.6}, "mean_round_duration": 7.0,
    }  # fmt: skip
    found = {name: one.read(run) for name, one in MEASURES.items() if name != "time_to_tau"}
    assert found == {
        "overall_test_ba": 0.1, "overall_val_ba": 0.2, "min_u": 0.3,
        "low_tier_mean_ba": 0.6, "mean_round_duration": 7.0,
    }  # fmt: skip


def test_the_rule_needs_both_measures_tested() -> None:
    settings = StatsConfig.model_validate({"tested": {"exp3": ["min_u"]}})
    results = compare_pairs("exp3", exp3(["overall_test_ba", "min_u"], UP, UP), SEEDS, settings)
    with pytest.raises(PairError, match="S2: the outperform rule needs a test of overall_test_ba"):
        outperform("S2", results)


def test_the_log_has_what_a_p_value_was_made_from(caplog: pytest.LogCaptureFixture) -> None:
    """The values of both sides, the differences, the ranks and the family."""
    with caplog.at_level(logging.INFO):
        compare_pairs("exp3", exp3(["overall_test_ba", "min_u"], UP, DOWN), SEEDS, StatsConfig())
    records = [r for r in caplog.records if r.__dict__["event_name"] == "pairs_compared"]
    assert len(records) == 16
    data = records[0].__dict__["event_data"]
    assert list(data["first"]) == SEEDS and len(data["differences"]) == 10
    assert (data["test"]["w_plus"], data["test"]["w_minus"]) == (0, 55)
    assert data["outcome"] == LOWER and data["family_size"] == 16
    assert "p 0.001953, corrected for 16 tests 0.03125: lower" in records[0].message
