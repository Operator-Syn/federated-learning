"""Validation check 1: get both trainings of every seed done, compare them and report (Ch3 3.5.5).

The federated runs are ordinary runs of the experiment ``validation_check1``, planned and finished
by the same code as every experiment (:mod:`ambagai.experiments.runner`). The pooled trainings go
beside them. Both are used again when the check is started once more, so a stopped check goes on
where it was, and only the report is made anew.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from pathlib import Path

from ambagai.config.schema import ResolvedConfig
from ambagai.experiments.capacity import runs_at_once
from ambagai.experiments.check1.compare import SeedCurves, compare, read_seed
from ambagai.experiments.check1.effort import EQUAL_PASSES, EQUAL_STEPS
from ambagai.experiments.check1.events import (
    log_comparison,
    log_exact_case,
    log_overfitting,
    log_pooled_found,
    log_pooled_result,
)
from ambagai.experiments.check1.exact import run_exact_case
from ambagai.experiments.check1.overfitting import find_overfitting
from ambagai.experiments.check1.pooled import (
    PooledJob,
    is_done,
    pooled_folder,
    read_pooled,
    train_pooled,
)
from ambagai.experiments.check1.report import CHECK, Findings, write_files
from ambagai.experiments.check1.rules import (
    everyone_rule,
    exact_rule,
    gap_rule,
    wrong_average_rule,
)
from ambagai.experiments.planner import Condition, Job, PlanError
from ambagai.experiments.processes import work_side_by_side
from ambagai.experiments.runner import (
    RUN_LIMIT_SECONDS,
    TRIES,
    PlanIncompleteError,
    finish_jobs,
    prepare_data,
)
from ambagai.experiments.validation import (
    CheckResult,
    log_check_end,
    log_check_start,
    trial_reasons,
    validation_folder,
)
from ambagai.logging.file_lock import FileLock, LockTakenError
from ambagai.logging.finished_run import open_run
from ambagai.logging.outputs import quiet_screen
from ambagai.logging.provenance import PROVENANCE_FILE, data_manifests, manifest_hashes
from ambagai.logging.run_folder import run_folder_path

EXPERIMENT = "validation_check1"
LOCK_FILE = "check1.lock"


# ------------------------------------------------------------------------------ what has to be done
@contextmanager
def _only_check(folder: Path) -> Iterator[None]:
    """Keep a second check 1 out while this one trains.

    Args:
        folder: the experiment's folder, created when needed.

    Yields:
        Nothing; the lock is held inside the block.

    Raises:
        PlanError: when another check 1 is at work.
    """
    folder.mkdir(parents=True, exist_ok=True)
    try:
        lock = FileLock(folder / LOCK_FILE)
    except LockTakenError as error:
        raise PlanError(f"validation check 1 is already running in {folder}") from error
    try:
        yield
    finally:
        lock.release()


def _federated_jobs(config: ResolvedConfig, seeds: Sequence[int], root: Path) -> list[Job]:
    """List the federated runs, one per seed."""
    condition = Condition(f"all {config.fl.K} stations, {config.availability.scenario}")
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


def _pooled_jobs(jobs: Sequence[Job], data_roots: Sequence[Path]) -> list[PooledJob]:
    """List the pooled trainings, one beside each federated run."""
    return [
        PooledJob(job.config, job.seed, data_root, pooled_folder(job.folder))
        for job, data_root in zip(jobs, data_roots, strict=True)
    ]


# ----------------------------------------------------------------------------- the pooled trainings
def _missing(jobs: Sequence[PooledJob]) -> list[PooledJob]:
    """Keep the pooled trainings without a usable result."""
    hashes: Mapping[Path, dict[str, str]] = {
        root: manifest_hashes(data_manifests(root)) for root in {job.data_root for job in jobs}
    }
    return [job for job in jobs if not is_done(job, hashes[job.data_root])]


def finish_pooled(jobs: Sequence[PooledJob], workers: int) -> None:
    """Get every pooled training finished, with one more try for the ones that fail.

    Args:
        jobs: the trainings.
        workers: how many at once.

    Raises:
        PlanIncompleteError: when some failed twice.
    """
    for number in range(1, TRIES + 1):
        todo = _missing(jobs)
        log_pooled_found(len(jobs), len(todo), number)
        if not todo:
            return
        with closing(work_side_by_side(train_pooled, todo, workers, RUN_LIMIT_SECONDS)) as ends:
            for ended in ends:
                log_pooled_result(ended.task.seed, ended.problem, ended.seconds)
    left = [str(job.seed) for job in _missing(jobs)]
    if left:
        raise PlanIncompleteError(
            f"the pooled training of seed {', '.join(left)} failed twice; the finished ones are "
            "kept, and the same command tries the others again"
        )


# --------------------------------------------------------------------------------------- the check
def _commits(jobs: Sequence[Job]) -> list[str]:
    """Name every version of the code that made the runs, with a word when it had other changes."""
    records = [json.loads((job.folder / PROVENANCE_FILE).read_text("utf-8")) for job in jobs]
    records += [read_pooled(pooled_folder(job.folder)) for job in jobs]
    versions = {(one["git"]["commit"] or "", bool(one["git"]["dirty"])) for one in records}
    return [
        (commit[:12] or "unknown version") + (" with changes" if dirty else "")
        for commit, dirty in sorted(versions)
    ]


def _read_all(jobs: Sequence[Job]) -> list[SeedCurves]:
    """Read both trainings of every seed."""
    return [read_seed(job.folder, job.seed) for job in jobs]


def run_check1(
    config: ResolvedConfig, seeds: Sequence[int], root: Path, workers: int | None = None
) -> CheckResult:
    """Run validation check 1 and write its report, tables and figure.

    Args:
        config: the resolved config, with every station selected under S0.
        seeds: the seeds, at least one.
        root: the repository root.
        workers: how many trainings at once; None takes what the cores and the free memory allow.

    Returns:
        The outcome.

    Raises:
        PlanError: when the check cannot start or has to stop.
        PlanIncompleteError: when some trainings failed twice.
        PreparedDataError: when ``data build`` has to run first.
    """
    log_check_start(CHECK, config, {"seeds": list(seeds), "condition": config.condition_id()})
    at_once = runs_at_once(workers, config.engine.name)
    jobs = _federated_jobs(config, seeds, root)
    data_roots = prepare_data(jobs, root)
    # The quick case first: when it fails, the long trainings need not be looked at.
    with quiet_screen():
        exact, wrong = run_exact_case(config, seeds[0], data_roots[0])
    log_exact_case(exact, wrong)
    with _only_check(root / config.log.dir / EXPERIMENT):
        finish_pooled(_pooled_jobs(jobs, data_roots), at_once)
        finish_jobs(jobs, data_roots, at_once)
    curves = _read_all(jobs)
    comparisons = {name: compare(name, curves) for name in (EQUAL_PASSES, EQUAL_STEPS)}
    log_comparison(comparisons, curves[0].effort)
    rules = (
        exact_rule(exact),
        wrong_average_rule(wrong),
        everyone_rule(curves),
        gap_rule(comparisons, config.validation),
    )
    overfitting = find_overfitting(curves)
    log_overfitting(overfitting)
    findings = Findings(
        config,
        curves,
        comparisons,
        exact,
        wrong,
        rules,
        overfitting,
        _commits(jobs),
        [open_run(job.folder) for job in jobs],
        trial_reasons(CHECK, config, seeds, config.exp.seeds),
    )
    result = CheckResult(CHECK, rules, write_files(validation_folder(root), findings))
    log_check_end(result)
    return result
