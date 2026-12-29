"""Validation check 3: finish the runs, work the floor out again and report (Ch3 3.5.5).

The runs are ordinary runs of the experiment ``validation_check3``, planned and finished by the same
code as every experiment (:mod:`ambagai.experiments.runner`), so a stopped check goes on where it
was. The verdict needs only what they wrote down (:mod:`.audit`). Then floors with a planted mistake
are judged the same way (:mod:`.wrong`).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ambagai.config.schema import ResolvedConfig
from ambagai.experiments.capacity import runs_at_once
from ambagai.experiments.check3.audit import Audit, audit, read_record
from ambagai.experiments.check3.events import log_run_audited, log_wrong_floor
from ambagai.experiments.check3.report import CHECK, Findings, write_files
from ambagai.experiments.check3.rules import record_rules, wrong_rule
from ambagai.experiments.check3.wrong import judge_right_floor, judge_wrong_floors
from ambagai.experiments.planner import Condition, Job
from ambagai.experiments.runner import finish_jobs, only_plan, prepare_data
from ambagai.experiments.validation import (
    CheckResult,
    log_check_end,
    log_check_start,
    trial_reasons,
    validation_folder,
)
from ambagai.logging.finished_run import FinishedRun, open_run
from ambagai.logging.run_folder import run_folder_path

EXPERIMENT = "validation_check3"


class NoFloorError(ValueError):
    """The config has no participation floor, so there is nothing to check."""


def _jobs(config: ResolvedConfig, seeds: Sequence[int], root: Path) -> list[Job]:
    """List the runs, one per seed."""
    name = f"{config.selection.mechanism}, floor {config.effective_rho:g}, "
    condition = Condition(f"{name}{config.availability.scenario}")
    return [
        Job(
            experiment=EXPERIMENT,
            condition=condition,
            config=config,
            seed=seed,
            folder=run_folder_path(root / config.log.dir, EXPERIMENT, config, seed),
        )
        for seed in seeds
    ]


def _finished_runs(jobs: Sequence[Job], root: Path, workers: int | None) -> list[FinishedRun]:
    """Get the missing runs done and open all of them.

    Args:
        jobs: the runs.
        root: the repository root.
        workers: how many at once; None takes what the computer allows.

    Returns:
        The finished runs, in the order of ``jobs``.
    """
    config = jobs[0].config
    with only_plan(root / config.log.dir / EXPERIMENT):
        finish_jobs(jobs, prepare_data(jobs, root), runs_at_once(workers, config.engine.name))
    return [open_run(job.folder) for job in jobs]


def _judge_planted(first: Audit) -> tuple[Audit, dict[str, Audit]]:
    """Judge the right floor and every wrong one on the rounds of the first seed, and log it."""
    right, wrong = judge_right_floor(first.record), judge_wrong_floors(first.record)
    for mistake, one in wrong.items():
        log_wrong_floor(mistake, one)
    return right, wrong


def run_check3(
    config: ResolvedConfig, seeds: Sequence[int], root: Path, workers: int | None = None
) -> CheckResult:
    """Run validation check 3 and write its report, table and figure.

    Args:
        config: the resolved config, with a mechanism and a floor.
        seeds: the seeds, at least one.
        root: the repository root.
        workers: how many runs at once; None takes what the cores and the free memory allow.

    Returns:
        The outcome.

    Raises:
        NoFloorError: when the config has no floor.
        PlanError: when the check cannot start or has to stop.
        PlanIncompleteError: when some runs failed twice.
        PreparedDataError: when ``data build`` has to run first.
    """
    if config.effective_rho == 0:
        raise NoFloorError(
            "validation check 3 needs a participation floor: choose a selection.mechanism other "
            "than the baseline and a selection.floor.rho above 0"
        )
    log_check_start(CHECK, config, {"seeds": list(seeds), "condition": config.condition_id()})
    runs = _finished_runs(_jobs(config, seeds, root), root, workers)
    audits = [audit(read_record(run)) for run in runs]
    for one in audits:
        log_run_audited(one)
    right, wrong = _judge_planted(audits[0])
    rules = (*record_rules(audits), wrong_rule(right, wrong))
    trial = trial_reasons(CHECK, config, seeds, config.exp.seeds)
    findings = Findings(config, runs, audits, right, wrong, rules, trial)
    result = CheckResult(CHECK, rules, write_files(validation_folder(root), findings))
    log_check_end(result)
    return result
