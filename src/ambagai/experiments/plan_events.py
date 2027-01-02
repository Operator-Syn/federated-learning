"""What the log of an experiment tells: the plan, how every run ended, and what followed.

The rules for names, levels and values are in ``docs/plan/12-logging-outputs-reporting.md``. A run
has its own log in its own folder. This one holds what is above a single run.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from ambagai.experiments.catalog import Conclusion
from ambagai.experiments.planner import Condition, Job
from ambagai.experiments.run_state import read_provenance, read_summary
from ambagai.logging.events import log_event
from ambagai.logging.log_files import EVENTS_FILE
from ambagai.logging.read_events import read_events

_LOG = logging.getLogger(__name__)


def log_plan(
    name: str, conditions: Sequence[Condition], seeds: Sequence[int], jobs: Sequence[Job]
) -> None:
    """Log what is going to be run.

    Args:
        name: the experiment.
        conditions: what it tries.
        seeds: with which seeds.
        jobs: the runs that follow from both.
    """
    ids = {job.condition.label: job.config.condition_id() for job in jobs}
    log_event(
        _LOG,
        "plan_made",
        f"{name}: {len(conditions)} conditions x {len(seeds)} seeds = {len(jobs)} runs",
        experiment=name,
        engine=sorted({job.config.engine.name for job in jobs}),
        seeds=list(seeds),
        conditions=[
            {"label": one.label, "condition_id": ids[one.label], "settings": dict(one.settings)}
            for one in conditions
        ],
    )


def log_runs_found(states: Mapping[str, int], number: int) -> None:
    """Log how much of the plan is done already.

    Args:
        states: how many run folders are in which state.
        number: which look this is; from the second on, only failed runs are left.
    """
    told = ", ".join(f"{count} {state.replace('_', ' ')}" for state, count in states.items())
    log_event(
        _LOG, "runs_found", f"looked at the run folders: {told}", look=number, states=dict(states)
    )


def _warnings_of(folder: Path) -> list[str]:
    """Name the warnings in a finished run's log, each once."""
    names = [e["event"] for e in read_events(folder / EVENTS_FILE) if e.get("level") == "WARNING"]
    return sorted(set(names))


def log_run_finished(job: Job, seconds: float, done: int, total: int) -> None:
    """Log a run that worked.

    Args:
        job: the run.
        seconds: how long it took.
        done: how many runs are finished now.
        total: how many there are.
    """
    summary = read_summary(job.folder)
    score = summary["overall_val_ba_final"]
    log_event(
        _LOG,
        "run_finished",
        f"run {done} of {total}: {job.name}: validation balanced accuracy {score:.3f}",
        condition=job.condition.label,
        condition_id=job.config.condition_id(),
        seed=job.seed,
        overall_val_ba_final=score,
        final_model_hash=summary["final_model_hash"],
        failed_attempts=summary["n_failed_attempts"],
        warnings=_warnings_of(job.folder),
        clock={"seconds": round(seconds, 1), "done": done, "total": total},
    )


def log_run_failed(job: Job, problem: str, seconds: float) -> None:
    """Log a run that did not work.

    Args:
        job: the run.
        problem: why.
        seconds: how long it took.
    """
    log_event(
        _LOG,
        "run_failed",
        f"{job.name} failed: {problem}",
        level=logging.WARNING,
        condition=job.condition.label,
        condition_id=job.config.condition_id(),
        seed=job.seed,
        problem=problem,
        clock={"seconds": round(seconds, 1)},
    )


def log_runs_left(jobs: Sequence[Job]) -> None:
    """Log which runs are still missing after every try.

    Args:
        jobs: the runs.
    """
    log_event(
        _LOG,
        "runs_left",
        f"{len(jobs)} runs could not be finished",
        level=logging.WARNING,
        runs=[{"condition_id": job.config.condition_id(), "seed": job.seed} for job in jobs],
    )


def _count_values(records: Sequence[Mapping[str, object]], *keys: str) -> dict[str, int]:
    """Count the runs per value of some fields of ``provenance.json``.

    Args:
        records: one provenance record per run.
        *keys: the way to the field, for example ``"git", "commit"``.

    Returns:
        How many runs have each value.
    """
    counts: Counter[str] = Counter()
    for record in records:
        value: object = record
        for key in keys:
            value = value.get(key) if isinstance(value, Mapping) else None
        counts[str(value)] += 1
    return dict(counts)


def log_origins(folders: Sequence[Path]) -> None:
    """Log which code and which processors the runs come from, and warn when there are several.

    Runs that were made over some days can come from different versions of the code. Their settings
    are the same, but nothing else guarantees that their numbers may be compared.

    Args:
        folders: the finished run folders.
    """
    records = [read_provenance(folder) for folder in folders]
    commits = _count_values(records, "git", "commit")
    changed = _count_values(records, "git", "dirty").get("True", 0)
    processors = _count_values(records, "arithmetic", "processor")
    mixed = len(commits) > 1 or len(processors) > 1 or changed > 0
    log_event(
        _LOG,
        "runs_come_from",
        f"the runs come from {len(commits)} versions of the code and {len(processors)} kinds of "
        f"processor; {changed} ran with changes that are in no commit",
        level=logging.WARNING if mixed else logging.INFO,
        commits=commits,
        with_uncommitted_changes=changed,
        clock={"processors": processors},
    )


def log_checkout(code: Mapping[str, object]) -> None:
    """Warn before the first run when the runs could not be made again from a commit.

    The record of every run says so too, but then the hours are already spent.

    Args:
        code: the commit and whether files differ from it, as the record of a run has them.
    """
    if code["commit"] and not code["dirty"]:
        return
    why = (
        "files that a run uses are changed or new and in no commit; `git status` names them"
        if code["commit"]
        else "the code is not in a git checkout"
    )
    log_event(
        _LOG,
        "checkout_not_clean",
        f"new runs do not come from a clean checkout: {why}. `ambagai results verify` will not "
        "pass with them, so stop here when they are meant for the thesis",
        level=logging.WARNING,
        commit=code["commit"],
        dirty=code["dirty"],
    )


def log_conclusion(name: str, conclusion: Conclusion) -> None:
    """Log what an experiment found.

    Args:
        name: the experiment.
        conclusion: its conclusion.
    """
    log_event(
        _LOG,
        "experiment_concluded",
        f"{name}: {' '.join(conclusion.lines)}",
        experiment=name,
        settings_that_follow=dict(conclusion.freeze),
        evidence=conclusion.evidence,
        files=[path.name for path in conclusion.files],
    )
