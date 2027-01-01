"""Validation check 4: does every mechanism behave as its paper says? (Ch3 3.5.5)

The simulator's own F3AST, RBCS-F and E3CS are played on made-up stations, once with the settings of
the paper and once with those of the study, and judged by the paper's equations and results. Then
broken versions of each are judged the same way. The participation floor is off, because the papers
do not have it; validation check 3 looks at the floor.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ambagai.config.schema import ResolvedConfig, ValidationConfig
from ambagai.experiments.check4.events import log_fault, log_mechanism
from ambagai.experiments.check4.faults import (
    E3CS_FAULTS,
    F3AST_FAULTS,
    RBCS_F_FAULTS,
    Fault,
    Rejection,
)
from ambagai.experiments.check4.judge_e3cs import judge_e3cs
from ambagai.experiments.check4.judge_f3ast import judge_f3ast
from ambagai.experiments.check4.judge_rbcs_f import judge_rbcs_f
from ambagai.experiments.check4.outcomes import Outcomes, play_case
from ambagai.experiments.check4.report import CHECK, Findings, Judged, write_files
from ambagai.experiments.check4.subjects import Case, e3cs_cases, f3ast_cases, rbcs_f_cases
from ambagai.experiments.validation import (
    CheckResult,
    Rule,
    log_check_end,
    log_check_start,
    trial_reasons,
    validation_folder,
)

Judge = Callable[[Outcomes, ValidationConfig], tuple[Rule, ...]]


@dataclass(frozen=True)
class Subject:
    """A mechanism with everything needed to judge it.

    Attributes:
        name: how the thesis writes it.
        cases: makes its cases from the config and the seed.
        judge: its rules.
        faults: the mistakes planted in it.
    """

    name: str
    cases: Callable[[ResolvedConfig, int], list[Case]]
    judge: Judge
    faults: tuple[Fault, ...]


SUBJECTS = (
    Subject("F3AST", f3ast_cases, judge_f3ast, F3AST_FAULTS),
    Subject("RBCS-F", rbcs_f_cases, judge_rbcs_f, RBCS_F_FAULTS),
    Subject("E3CS", e3cs_cases, judge_e3cs, E3CS_FAULTS),
)


def judge_fault(
    subject: Subject, fault: Fault, cases: list[Case], limits: ValidationConfig
) -> Rejection:
    """Play and judge a mechanism with a planted mistake.

    Args:
        subject: the mechanism.
        fault: the mistake.
        cases: its cases.
        limits: the limits.

    Returns:
        How it was judged.
    """
    outcomes = {case.key: play_case(case, fault.build(case)) for case in cases}
    rejection = Rejection(subject.name, fault, subject.judge(outcomes, limits))
    log_fault(rejection)
    return rejection


def judge_subject(subject: Subject, config: ResolvedConfig, seed: int) -> Judged:
    """Judge the simulator's own mechanism, and then every broken version of it.

    Args:
        subject: the mechanism.
        config: the check's config.
        seed: the seed.

    Returns:
        Everything found about it.
    """
    cases, limits = subject.cases(config, seed), config.validation
    outcomes = {case.key: play_case(case, case.build()) for case in cases}
    rules = subject.judge(outcomes, limits)
    log_mechanism(subject.name, outcomes, rules)
    rejections = tuple(judge_fault(subject, fault, cases, limits) for fault in subject.faults)
    return Judged(subject.name, outcomes, rules, rejections)


def faults_rule(judged: list[Judged]) -> Rule:
    """Judge whether every planted mistake was noticed.

    Args:
        judged: the mechanisms.

    Returns:
        The rule.
    """
    rejections = [rejection for one in judged for rejection in one.rejections]
    missed = [f"{r.mechanism} that {r.fault.mistake}" for r in rejections if not r.caught]
    return Rule(
        name="Mechanisms that are wrong on purpose are rejected",
        limit="all of them",
        found=f"accepted: {'; '.join(missed)}" if missed else f"all {len(rejections)} rejected",
        passed=not missed,
    )


def _named_rules(judged: list[Judged]) -> tuple[Rule, ...]:
    """List the rules of every mechanism, with its name in front of each."""
    return tuple(
        Rule(f"{one.name}: {rule.name}", rule.limit, rule.found, rule.passed)
        for one in judged
        for rule in one.rules
    )


def run_check4(config: ResolvedConfig, seed: int, root: Path) -> CheckResult:
    """Run validation check 4 and write its report, table and figure.

    Args:
        config: the resolved config; it gives the study's settings and the limits.
        seed: the seed of the made-up availability and of the draws.
        root: the repository root. No prepared data is needed.

    Returns:
        The outcome.
    """
    log_check_start(CHECK, config, {"seed": seed, "mechanisms": [one.name for one in SUBJECTS]})
    judged = [judge_subject(subject, config, seed) for subject in SUBJECTS]
    rules = (*_named_rules(judged), faults_rule(judged))
    trial = trial_reasons(CHECK, config, [seed], config.exp.seeds[:1])
    findings = Findings(config, seed, rules, judged, trial)
    files = write_files(validation_folder(root), findings)
    result = CheckResult(CHECK, rules, files)
    log_check_end(result)
    return result
