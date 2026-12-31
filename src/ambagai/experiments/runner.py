"""Carry out an experiment: run what is missing, keep what is finished, then draw the conclusion.

``ambagai exp <name>`` can be stopped at any moment and started again. Each time it looks at every
run folder first, so a finished run is never done again and a damaged one never counts. Only
complete experiments get a conclusion. A second plan for the same experiment is refused while the
first one works; plans for other experiments can run beside it.

A run that fails is tried once more after all others had their turn, the same rule that holds for a
station inside a run (Yash, Dec 26: "retry once then skip then log"). What still fails is reported,
and the experiment stays open.
"""

from __future__ import annotations

import shutil
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from ambagai.config.loader import load_config
from ambagai.config.schema import ResolvedConfig
from ambagai.engine.launch import build_engine
from ambagai.experiments import plan_events as events
from ambagai.experiments.capacity import runs_at_once, workers_per_run
from ambagai.experiments.catalog import (
    Conclusion,
    Results,
    find_experiment,
    overrides_as_meant,
)
from ambagai.experiments.data_variants import (
    build_variant,
    data_roots,
    log_variant,
    one_job_per_variant,
)
from ambagai.experiments.freeze import freeze
from ambagai.experiments.planner import (
    Condition,
    Job,
    PlanError,
    as_overrides,
    experiment_folder,
    list_jobs,
)
from ambagai.experiments.processes import work_side_by_side
from ambagai.experiments.run_state import TO_REPEAT, RunState, RunVerdict, inspect_run, set_aside
from ambagai.logging.command_log import command_log
from ambagai.logging.file_lock import FileLock, LockTakenError
from ambagai.logging.provenance import data_manifests, manifest_hashes
from ambagai.reporting.trial import changed_by_hand

# ASSUMPTION: far longer than any run of the study takes. It only ends a run that hangs.
RUN_LIMIT_SECONDS = 2 * 60 * 60.0
# Every run would fail on a full disk, and a log without its last lines explains nothing.
MIN_FREE_BYTES = 300 * 1024 * 1024
# So many failures without one success between them have a common cause.
MAX_FAILURES_IN_A_ROW = 5
TRIES = 2
RESULTS_FOLDER = "results"


class PlanIncompleteError(PlanError):
    """Some runs could not be finished. The others are kept; the message names the ones missing."""


@dataclass(frozen=True)
class Checked:
    """A run with where its data is and what its folder holds.

    Attributes:
        job: the run.
        data_root: the root it reads its prepared data from.
        verdict: the state of its folder.
    """

    job: Job
    data_root: Path
    verdict: RunVerdict


# ----------------------------------------------------------------------------- before anything runs
@contextmanager
def only_plan(folder: Path) -> Iterator[None]:
    """Keep a second plan for the same experiment out.

    Args:
        folder: the experiment's folder.

    Yields:
        Nothing; the lock is held inside the block.

    Raises:
        PlanError: when another plan is at work.
    """
    folder.mkdir(parents=True, exist_ok=True)
    try:
        lock = FileLock(folder / "plan.lock")
    except LockTakenError as error:
        raise PlanError(f"another plan is already running this experiment in {folder}") from error
    try:
        yield
    finally:
        lock.release()


def check_space(folder: Path) -> None:
    """Stop when the disk is nearly full.

    Args:
        folder: the experiment's folder.

    Raises:
        PlanError: with how much is left.
    """
    free = shutil.disk_usage(folder).free
    if free < MIN_FREE_BYTES:
        raise PlanError(
            f"only {free / 1024**2:.0f} MB are free where the runs go; make room and start the "
            "same command again, it goes on where it stopped"
        )


def prepare_data(jobs: Sequence[Job], root: Path) -> list[Path]:
    """Build every variant of the prepared data that is missing.

    Args:
        jobs: the runs.
        root: the repository root.

    Returns:
        The root of the prepared data of each run, in the order of ``jobs``.

    Raises:
        PlanError: when a variant cannot be built.
    """
    needed = one_job_per_variant(jobs, root)
    # The repository's own data is checked by each run. Only a variant's folder is built here.
    elsewhere = [
        job.config
        for job, place in zip(needed.values(), data_roots([*needed.values()], root), strict=True)
        if place != root
    ]
    # In a process of its own, so that the build's log stays apart from the plan's.
    build = partial(build_variant, root=root)
    with closing(work_side_by_side(build, elsewhere, workers=1, limit=RUN_LIMIT_SECONDS)) as built:
        for ended in built:
            if ended.problem:
                raise PlanError(f"the prepared data could not be built: {ended.problem}")
    for name, job in needed.items():
        place = data_roots([job], root)[0]
        log_variant(name, place, root, manifest_hashes(data_manifests(place)))
    return data_roots(jobs, root)


# ------------------------------------------------------------------------------ looking at the runs
def check_jobs(jobs: Sequence[Job], roots: Sequence[Path]) -> list[Checked]:
    """Look at the folder of every run.

    Args:
        jobs: the runs.
        roots: the root of the prepared data of each.

    Returns:
        What was found, in the same order.

    Raises:
        PlanError: when finished runs read other data than there is now. Moving them away is left
            to a person, because it can also be the data that is wrong.
    """
    hashes = {root: manifest_hashes(data_manifests(root)) for root in dict.fromkeys(roots)}
    checked = [
        Checked(job, root, inspect_run(job, hashes[root]))
        for job, root in zip(jobs, roots, strict=True)
    ]
    other = [one.job for one in checked if one.verdict.state is RunState.other_data]
    if other:
        raise PlanError(
            f"{len(other)} finished runs used another build of the prepared data, for example "
            f"{other[0].folder}; their numbers must not be mixed with new ones. Put the same "
            "workbooks back, or move those folders away and start again"
        )
    return checked


def _unfinished(checked: Sequence[Checked]) -> list[Checked]:
    """Keep the runs that have to run, and move what cannot be used out of their way.

    Args:
        checked: every run.

    Returns:
        The ones without a usable result.
    """
    for one in checked:
        if one.verdict.state in TO_REPEAT:
            set_aside(one.job, one.verdict)
    return [one for one in checked if one.verdict.state is not RunState.finished]


# --------------------------------------------------------------------------------- running the rest
def run_one(checked: Checked, engine_workers: int) -> None:
    """Do one run. Called in a process of its own.

    Args:
        checked: the run.
        engine_workers: how many processes an engine that trains stations in parallel may use.
    """
    config = checked.job.config
    # Not part of the condition: it changes the speed and none of the results.
    engine = config.engine.model_copy(update={"workers": config.engine.workers or engine_workers})
    config = config.model_copy(update={"engine": engine})
    build_engine(config, checked.data_root).run(config, checked.job.seed, checked.job.folder)


def run_all(todo: Sequence[Checked], workers: int, done: int, total: int) -> None:
    """Run some runs side by side and log how each one ended.

    Args:
        todo: the runs.
        workers: how many at once.
        done: how many of the plan are finished already, for the progress line.
        total: how many the plan has.

    Raises:
        PlanError: when the disk is nearly full or many runs in a row failed.
    """
    folder, failures = todo[0].job.folder.parents[1], 0
    folder.mkdir(parents=True, exist_ok=True)
    check_space(folder)
    work = partial(run_one, engine_workers=workers_per_run(workers))
    with closing(work_side_by_side(work, todo, workers, RUN_LIMIT_SECONDS)) as results:
        for ended in results:
            job = ended.task.job
            if ended.problem is None:
                done, failures = done + 1, 0
                events.log_run_finished(job, ended.seconds, done, total)
            else:
                failures += 1
                events.log_run_failed(job, ended.problem, ended.seconds)
            if failures >= MAX_FAILURES_IN_A_ROW:
                raise PlanError(f"{failures} runs in a row failed; the last one: {ended.problem}")
            check_space(folder)


def finish_jobs(jobs: Sequence[Job], roots: Sequence[Path], workers: int) -> None:
    """Get every run finished, with one more try for the ones that fail.

    Args:
        jobs: the runs.
        roots: the root of the prepared data of each.
        workers: how many at once.

    Raises:
        PlanError: when the plan has to stop.
        PlanIncompleteError: when some runs failed twice.
    """
    for number in range(1, TRIES + 1):
        checked = check_jobs(jobs, roots)
        todo = _unfinished(checked)
        events.log_runs_found(Counter(one.verdict.state.value for one in checked), number)
        if not todo:
            return
        run_all(todo, workers, len(jobs) - len(todo), len(jobs))
    left = [one for one in check_jobs(jobs, roots) if one.verdict.state is not RunState.finished]
    if left:
        events.log_runs_left([one.job for one in left])
        raise PlanIncompleteError(
            f"{len(left)} of {len(jobs)} runs are not finished: "
            f"{'; '.join(one.job.name for one in left[:5])}{' ...' if len(left) > 5 else ''}. "
            "The finished ones are kept; the same command tries the others again"
        )


# -------------------------------------------------------------------------------- the whole command
def _with_earlier_choices(
    name: str, config: ResolvedConfig, root: Path, overrides: Sequence[str]
) -> tuple[Mapping[str, object], list[str]]:
    """Fill the settings that an earlier experiment decides.

    Args:
        name: the experiment.
        config: its config with the user's settings.
        root: the repository root.
        overrides: ``--set`` values of the user.

    Returns:
        What was filled, and the ``--set`` values with it.
    """
    found = find_experiment(name).settings_from_before(config, root)
    return found, [*overrides, *as_overrides(found)]


def plan_jobs(name: str, root: Path, overrides: Sequence[str]) -> list[Job]:
    """List every run that an experiment has planned, without running anything.

    Args:
        name: the experiment.
        root: the repository root.
        overrides: ``--set`` values of the user.

    Returns:
        The runs.
    """
    overrides = overrides_as_meant(name, overrides)
    experiment, asked = find_experiment(name), load_config(name, overrides=overrides)
    _, overrides = _with_earlier_choices(name, asked, root, overrides)
    config = load_config(name, overrides=overrides)
    conditions = experiment.all_conditions(config)
    return list_jobs(name, conditions, experiment.seeds(config), root, overrides)


def _run_stages(
    name: str, root: Path, overrides: Sequence[str], workers: int
) -> tuple[list[Job], list[Path]]:
    """Run an experiment's first conditions, then whatever it asks for after seeing them.

    Args:
        name: the experiment.
        root: the repository root.
        overrides: ``--set`` values, with those that an earlier experiment decided.
        workers: how many runs at once.

    Returns:
        Every run, all finished, and the root of the prepared data of each.
    """
    config, experiment = load_config(name, overrides=overrides), find_experiment(name)
    seeds, jobs, roots = experiment.seeds(config), [], []
    conditions: list[Condition] = experiment.conditions(config)
    while conditions:
        more = list_jobs(name, conditions, seeds, root, overrides)
        events.log_plan(name, conditions, seeds, more)
        places = prepare_data(more, root)
        experiment.check_data(list(dict.fromkeys(places)))
        finish_jobs(more, places, workers)
        jobs, roots = [*jobs, *more], [*roots, *places]
        conditions = experiment.follow_up(config, jobs)
    return jobs, roots


def why_trial(name: str, overrides: Sequence[str]) -> list[str]:
    """Say why the numbers of a plan are not results of the study.

    Args:
        name: the experiment.
        overrides: ``--set`` values of the user.

    Returns:
        One reason per setting that differs from the experiment's own; empty when none does. Other
        seeds than the experiment's own are a reason, also when they only add to them.
    """
    used = load_config(name, overrides=overrides_as_meant(name, overrides))
    return [*changed_by_hand(load_config(name), used), *find_experiment(name).why_trial(used)]


def _results_folder(name: str, root: Path, reasons: Sequence[str]) -> Path:
    """Name the folder for an experiment's results; a trial never replaces the real ones."""
    folder = root / RESULTS_FOLDER / name
    return folder / "trial" if reasons else folder


def _freeze_choice(name: str, conclusion: Conclusion, root: Path) -> None:
    """Write what an experiment chose into the base config and the decision log.

    Args:
        name: the experiment.
        conclusion: what it found.
        root: the repository root.

    Raises:
        PlanError: when it chose nothing, or the files cannot be changed.
    """
    if not conclusion.freeze:
        raise PlanError(f"{name} chose no settings to freeze: {'; '.join(conclusion.lines)}")
    title = find_experiment(name).decision_title
    freeze(title, conclusion.freeze, conclusion.evidence, root)


def run_experiment(
    name: str,
    root: Path,
    overrides: Sequence[str] = (),
    workers: int | None = None,
    freeze_choice: bool = False,
) -> tuple[Conclusion, Path]:
    """Run an experiment to its end and write its tables.

    Args:
        name: the experiment.
        root: the repository root.
        overrides: ``--set`` values of the user.
        workers: how many runs at once; None takes what the cores and the free memory allow.
        freeze_choice: also write the chosen settings into ``configs/base.yaml`` and
            ``docs/decisions.md``.

    Returns:
        The conclusion, and the folder with the plan's log.

    Raises:
        PlanError: when the plan cannot start or has to stop.
        PlanIncompleteError: when some runs failed twice; no conclusion is drawn then.
    """
    options = {"set": list(overrides), "workers": workers, "freeze": freeze_choice}
    overrides = overrides_as_meant(name, overrides)
    config = load_config(name, overrides=overrides)
    folder = experiment_folder(config, name, root)
    reasons = why_trial(name, overrides)
    if freeze_choice and reasons:
        raise PlanError(f"the settings of a trial cannot be frozen: {'; '.join(reasons)}")
    with only_plan(folder), command_log(folder, f"exp-{name}", config, options) as log:
        side_by_side = runs_at_once(workers, config.engine.name)
        from_before, settled = _with_earlier_choices(name, config, root, overrides)
        jobs, roots = _run_stages(name, root, settled, side_by_side)
        events.log_origins([job.folder for job in jobs])
        place = _results_folder(name, root, reasons)
        results = Results(config, jobs, roots, place, reasons, from_before)
        conclusion = find_experiment(name).conclude(results)
        events.log_conclusion(name, conclusion)
        if freeze_choice:
            _freeze_choice(name, conclusion, root)
    return conclusion, log
