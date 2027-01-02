"""Whether a finding and a verdict hold in every sensitivity run (T-STAT-05, Ch3 3.5.5)."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence

import pytest

from ambagai.config.loader import load_config
from ambagai.logging.events import EVENT_DATA
from ambagai.stats.ci import MeanInterval
from ambagai.stats.compare import PairedResult
from ambagai.stats.outperform import Verdict
from ambagai.stats.robustness import (
    Answer,
    Direction,
    Finding,
    SameVerdict,
    SetOfResults,
    direction_of,
    judge_robustness,
)

VARIANTS = list(load_config("exp3").sensitivity.variants)


def difference(mean: float, half: float | None = 0.001) -> MeanInterval:
    """A mean with an interval of this half width; None is a single seed."""
    if half is None:
        return MeanInterval(mean, None, None, 1)
    return MeanInterval(mean, mean - half, mean + half, 10)


def result(mean: float | None, half: float | None = 0.001, metric: str = "min_u") -> PairedResult:
    """A comparison in S2 with this mean difference; None is one without any pair."""
    found = None if mean is None else difference(mean, half)
    return PairedResult("S2", metric, 10, [], found)


def finding(main: float | None, *others: float | None) -> Finding:
    """A finding with these mean differences in the main run and in the first variants."""
    named = zip(VARIANTS, others, strict=False)
    return Finding("S2", "min_u", result(main), {name: result(mean) for name, mean in named})


def verdict(outperforms: bool, decidable: bool = True) -> Verdict:
    """A verdict on S2, decided by the lowest participation rate."""
    return Verdict("S2", outperforms, ba_not_lower=True, decidable=decidable)


# The lowest rate is higher here too, and the mechanism is less accurate.
LESS_ACCURATE = Verdict("S2", min_u_higher=True, ba_not_lower=False, decidable=True)


# ----------------------------------------------------------------------------------- the direction
@pytest.mark.parametrize(
    ("mean", "half", "direction"),
    [
        (0.05, 0.01, Direction.up),
        (-0.05, 0.01, Direction.down),
        (0.0, 0.01, Direction.flat),
        # However small, and however wide the interval: Ch3 has no limit for it.
        (1e-6, 0.5, Direction.up),
        # What is left when 0.1 + 0.2 - 0.3 is worked out by a computer.
        (0.1 + 0.2 - 0.3, 0.3, Direction.flat),
        (-1e-9, 90_000.0, Direction.flat),
        (0.05, None, Direction.up),
    ],
)
def test_the_direction_is_the_sign_of_the_mean(
    mean: float, half: float | None, direction: Direction
) -> None:
    assert direction_of(difference(mean, half)) is direction


def test_without_a_pair_there_is_no_direction() -> None:
    assert direction_of(None) is None


# -------------------------------------------------------------------------------------- a finding
@pytest.mark.parametrize("sign", [1, -1])
def test_the_same_sign_everywhere_is_robust(sign: int) -> None:
    """The example in the module: +0.05 in the main run, +0.04, +0.06 and +0.01 in the variants."""
    found = finding(0.05 * sign, 0.04 * sign, 0.06 * sign, 0.01 * sign)
    assert (found.robust, found.flips, found.lost, found.open) == (Answer.yes, [], [], [])


@pytest.mark.parametrize("sign", [1, -1])
def test_one_variant_the_other_way_is_enough_for_a_no(sign: int) -> None:
    found = finding(0.05 * sign, 0.04 * sign, -0.01 * sign, 0.06 * sign)
    assert (found.robust, found.flips) == (Answer.no, [VARIANTS[1]])


def test_a_direction_that_gets_lost_is_not_robust_and_no_flip() -> None:
    found = finding(0.05, 0.0, 0.04)
    assert (found.robust, found.flips, found.lost) == (Answer.no, [], [VARIANTS[0]])


def test_a_main_run_without_a_direction_has_nothing_that_could_hold() -> None:
    """Not robust because of equal zeros, and no flip because a variant shows a difference."""
    for others in ([0.0, 0.0], [0.04, -0.04], [0.0, None]):
        found = finding(0.0, *others)
        assert (found.robust, found.flips, found.lost) == (Answer.no_direction, [], [])


def test_a_missing_variant_keeps_a_finding_from_being_robust() -> None:
    found = finding(0.05, 0.04, None)
    assert (found.robust, found.open) == (Answer.cannot_tell, [VARIANTS[1]])


@pytest.mark.parametrize("other", [-0.04, 0.0])
def test_a_no_stands_whatever_a_missing_variant_will_show(other: float) -> None:
    found = finding(0.05, other, None)
    assert (found.robust, found.open) == (Answer.no, [VARIANTS[1]])


def test_without_the_main_run_nothing_can_be_told() -> None:
    """A flip needs something to flip from."""
    found = finding(None, 0.04, -0.04)
    assert (found.robust, found.flips, found.lost) == (Answer.cannot_tell, [], [])


@pytest.mark.parametrize(
    ("main", "other", "both"),
    [((0.05, 0.01), (-0.05, 0.01), True), ((0.05, 0.06), (-0.05, 0.01), False),
     ((0.05, 0.01), (-0.05, 0.06), False), ((0.05, None), (-0.05, 0.01), False),
     # An interval that ends at zero includes it.
     ((0.05, 0.05), (-0.05, 0.01), False), ((0.05, 0.01), (-0.05, 0.05), False),
     ((0.05, 0.01), (None, None), False)],
)  # fmt: skip
def test_both_intervals_have_to_leave_out_zero(
    main: tuple[float, float | None], other: tuple[float | None, float | None], both: bool
) -> None:
    found = Finding("S2", "min_u", result(*main), {"surge13": result(*other)})
    assert found.both_leave_out_zero("surge13") is both


# --------------------------------------------------------------------------------------- a verdict
@pytest.mark.parametrize(
    ("main", "other", "same", "changes", "is_open"),
    [
        (verdict(True), verdict(True), Answer.yes, False, False),
        (verdict(False), verdict(False), Answer.yes, False, False),
        (verdict(True), verdict(False), Answer.no, True, False),
        (verdict(False), verdict(True), Answer.no, True, False),
        # Both halves of the rule count: here only the accuracy is another one.
        (verdict(True), LESS_ACCURATE, Answer.no, True, False),
        (LESS_ACCURATE, verdict(True), Answer.no, True, False),
        (LESS_ACCURATE, verdict(False), Answer.yes, False, False),
        # "cannot decide" says nothing about the mechanism, so it is no other verdict.
        (verdict(True), verdict(False, decidable=False), Answer.cannot_tell, False, True),
        (verdict(False, decidable=False), verdict(True), Answer.cannot_tell, False, False),
        (verdict(True), None, Answer.cannot_tell, False, True),
        (None, verdict(True), Answer.cannot_tell, False, False),
    ],
)
def test_a_verdict_is_the_same_only_when_both_can_be_decided(
    main: Verdict | None, other: Verdict | None, same: Answer, changes: bool, is_open: bool
) -> None:
    found = SameVerdict("S2", main, {"surge13": other})
    assert (found.same, bool(found.changes), bool(found.open)) == (same, changes, is_open)


def test_another_verdict_stands_whatever_a_missing_variant_will_show() -> None:
    found = SameVerdict("S2", verdict(True), {"surge13": verdict(False), "surge20": None})
    assert (found.same, found.changes, found.open) == (Answer.no, ["surge13"], ["surge20"])


# --------------------------------------------------------------------------------- the whole table
def judge(
    variants: Mapping[str, SetOfResults], scenarios: Sequence[str] = ("S2", "S3")
) -> tuple[list[tuple[str, str, Answer]], list[Answer]]:
    """Hold two measures of S2 against some variants."""
    main = SetOfResults([result(0.05), result(-0.01, metric="time_to_tau")], {"S2": verdict(True)})
    found = judge_robustness(main, variants, scenarios, ["min_u", "time_to_tau"])
    return (
        [(one.scenario, one.metric, one.robust) for one in found.findings],
        [one.same for one in found.verdicts],
    )


def test_every_scenario_and_measure_has_an_answer() -> None:
    """S3, which no set of runs has, is listed as open and not left out."""
    same = SetOfResults([result(0.04), result(0.01, metric="time_to_tau")], {"S2": verdict(True)})
    findings, verdicts = judge({"surge13": same})
    assert findings == [
        ("S2", "min_u", Answer.yes),
        ("S2", "time_to_tau", Answer.no),
        ("S3", "min_u", Answer.cannot_tell),
        ("S3", "time_to_tau", Answer.cannot_tell),
    ]
    assert verdicts == [Answer.yes, Answer.cannot_tell]


def test_a_variant_without_numbers_leaves_everything_open() -> None:
    findings, verdicts = judge({"surge13": SetOfResults()}, ["S2"])
    assert {answer for _, _, answer in findings} == {Answer.cannot_tell}
    assert verdicts == [Answer.cannot_tell]


def test_one_pair_is_enough_for_a_direction() -> None:
    """ASSUMPTION: nine seeds that never reached tau are left out, and the tenth still counts."""
    alone = PairedResult("S2", "time_to_tau", 1, list(range(1, 10)), difference(0.05, None))
    found = Finding("S2", "time_to_tau", result(0.05, metric="time_to_tau"), {"surge13": alone})
    assert found.robust is Answer.yes


def test_a_changed_verdict_is_a_warning_in_the_log(caplog: pytest.LogCaptureFixture) -> None:
    other = SetOfResults(
        [result(0.05), result(-0.01, metric="time_to_tau")], {"S2": verdict(False)}
    )
    with caplog.at_level(logging.INFO, logger="ambagai"):
        judge({"surge13": other}, ["S2"])
    [warning] = [one for one in caplog.records if one.levelno == logging.WARNING]
    assert warning.getMessage() == "S2: same verdict everywhere: no (changes in surge13)"


def test_a_flip_is_a_warning_in_the_log(caplog: pytest.LogCaptureFixture) -> None:
    """The log has the numbers behind the answer, and names where it flips."""
    other = SetOfResults([result(-0.04), result(-0.02, metric="time_to_tau")], {})
    with caplog.at_level(logging.INFO, logger="ambagai"):
        judge({"surge13": other}, ["S2"])
    [warning] = [one for one in caplog.records if one.levelno == logging.WARNING]
    assert warning.getMessage() == "S2, min_u: robust: no (flips in surge13)"
    assert "1 of 2 findings are robust and 0 of 1 verdicts stay the same" in caplog.text


def test_the_log_names_every_flip_and_which_of_them_leave_out_zero(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Two flips, and the wide interval of the second one includes zero."""
    clear = SetOfResults([result(-0.04), result(-0.02, metric="time_to_tau")], {})
    wide = SetOfResults([result(-0.04, half=0.1), result(-0.02, metric="time_to_tau")], {})
    with caplog.at_level(logging.INFO, logger="ambagai"):
        judge({"surge13": clear, "surge20": wide}, ["S2"])
    [data] = [getattr(one, EVENT_DATA) for one in caplog.records if one.levelno == logging.WARNING]
    assert data["flips"] == ["surge13", "surge20"]
    assert data["flips_without_zero"] == ["surge13"]
