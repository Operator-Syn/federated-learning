"""Turn both comparisons of validation check 1 into pass rules, each with what was found."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ambagai.config.schema import N_CLIENTS, ValidationConfig
from ambagai.experiments.check1.compare import Comparison, SeedCurves
from ambagai.experiments.check1.effort import EQUAL_PASSES, EQUAL_STEPS
from ambagai.experiments.check1.exact import TOLERANCE, ExactCase
from ambagai.experiments.validation import Rule

IN_WORDS = {EQUAL_PASSES: "equal passes", EQUAL_STEPS: "equal steps"}


def exact_rule(case: ExactCase) -> Rule:
    """Judge the case in which nothing may differ.

    Args:
        case: its outcome.

    Returns:
        The rule.
    """
    return Rule(
        name="With one step per station, the averaged model is the pooled one",
        limit=f"apart by {100 * TOLERANCE:g}% of the way they moved",
        found=f"{100 * case.share:.5f}% after {case.rounds} rounds",
        passed=case.passed,
    )


def wrong_average_rule(wrong: Mapping[str, ExactCase]) -> Rule:
    """Judge whether the case above would notice a wrong average.

    Args:
        wrong: the case played with every wrong average, by mistake.

    Returns:
        The rule. Without any wrong average nothing was shown, so it does not pass.
    """
    missed = [mistake for mistake, case in wrong.items() if case.passed]
    return Rule(
        name="Averages that are wrong on purpose give another model",
        limit="all of them",
        found=f"accepted: {'; '.join(missed)}" if missed else f"all {len(wrong)} noticed",
        passed=bool(wrong) and not missed,
    )


def everyone_rule(seeds: Sequence[SeedCurves]) -> Rule:
    """Judge whether the federated runs really used every station in every round.

    Args:
        seeds: both trainings of every seed.

    Returns:
        The rule.
    """
    complete = sum(int((one.federated["n_averaged"] == N_CLIENTS).sum()) for one in seeds)
    rounds = sum(len(one.federated) for one in seeds)
    return Rule(
        name=f"All {N_CLIENTS} stations are averaged in every round",
        limit="every round",
        found=f"{complete:,} of {rounds:,} rounds",
        passed=complete == rounds,
    )


def is_close(comparison: Comparison, limits: ValidationConfig) -> bool:
    """Say whether the gap of a comparison is within the limit, on either side."""
    return abs(comparison.gap) <= limits.check1_ba_tolerance


def _gap_text(comparison: Comparison) -> str:
    """Write a gap with the way of comparing it belongs to."""
    return f"{comparison.gap:+.3f} with {IN_WORDS[comparison.name]}"


def gap_rule(comparisons: Mapping[str, Comparison], limits: ValidationConfig) -> Rule:
    """Judge the gap of the comparison that decides, and name the other one.

    Args:
        comparisons: both comparisons by name.
        limits: the ``validation`` section; ``check1_judged`` says which one decides.

    Returns:
        The rule.
    """
    judged = comparisons[limits.check1_judged]
    others = [_gap_text(one) for name, one in comparisons.items() if name != judged.name]
    return Rule(
        name="Federated and pooled validation balanced accuracy are close, on average over seeds",
        limit=f"{limits.check1_ba_tolerance:g}",
        found=f"{_gap_text(judged)}; for information: {', '.join(others)}",
        passed=is_close(judged, limits),
    )
