"""Make every result of the study again from the finished runs (M7, T-M7-01).

``ambagai results all`` is this module. It trains nothing. The experiments come in the order of the
study, because each one leaves something for the next::

    Experiment 1  ->  results/tau.json          ->  the time to tau in Experiment 3
    Experiment 2  ->  results/exp2_choice.json  ->  the mechanism, K and floor of Experiment 3

What an experiment hands on is written by its own ``conclude``, the same code that ``ambagai exp``
ends with, and its tables and figures by its report. So there is one way to a number, whichever
command asked for it.

The sensitivity runs (M8) come after them, because they repeat Experiment 3 with the same choice and
most of them with the same tau. They take longer than the three together, so Experiments 1 to 3 can
be finished and checked before any of them exists. Once one variant has a run, all are asked for.

An experiment whose runs are missing or unusable never stops the others. It is named, with what
that leaves open.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path

from ambagai.config.loader import load_config
from ambagai.experiments.catalog import Results, find_experiment
from ambagai.experiments.completeness import Completeness, check_completeness
from ambagai.experiments.completeness_events import log_completeness
from ambagai.experiments.completeness_text import summary_line
from ambagai.experiments.planner import PlanError, experiment_folder
from ambagai.experiments.sensitivity import sensitivity_experiments
from ambagai.logging.finished_run import FinishedRunError, run_folders, unfinished_runs
from ambagai.reporting.catalog import write_report
from ambagai.reporting.checked import UncheckedRunsError, input_of, require_sound
from ambagai.reporting.run_groups import GroupError
from ambagai.reporting.trial import TRIAL_FOLDER
from ambagai.stats.pairs import PairError
from ambagai.study import events
from ambagai.training.prepared import PreparedDataError

# Each one may read what those before it have left.
STUDY = ("exp1", "exp2", "exp3")
# The runs are there, and no table made from them would mean anything.
_UNUSABLE = (UncheckedRunsError, FinishedRunError, GroupError, PairError, PreparedDataError)


class State(StrEnum):
    """How far the results of an experiment are."""

    # Every planned run is there, with the experiment's own settings.
    complete = "complete"
    # Every run that was asked for is there, and the settings are not the experiment's own.
    small = "small version"
    # Some runs are missing, so what there is was written as a trial.
    unfinished = "not finished"
    # Nothing to make it from, or an earlier experiment has not decided yet.
    waiting = "not made"
    unusable = "unusable"


@dataclass(frozen=True)
class Remade:
    """What became of one experiment.

    Attributes:
        name: the experiment.
        state: how far it is.
        files: what was written, to look at.
        why: why it is not complete; empty when it is.
        result: what the completeness check found; None when the plan could not be made.
    """

    name: str
    state: State
    files: list[Path] = field(default_factory=list)
    why: str = ""
    result: Completeness | None = None

    @property
    def is_whole(self) -> bool:
        """Whether every run that was asked for is behind the files."""
        return self.state in (State.complete, State.small)

    @property
    def leaves_open(self) -> str:
        """What the study cannot say without it; empty when it is complete."""
        return "" if self.state is State.complete else find_experiment(self.name).leaves_open


def _state_of(result: Completeness) -> State:
    """Say how far an experiment is, from its completeness check."""
    if not result.finished:
        return State.waiting
    if not result.passed:
        return State.unfinished
    return State.small if result.why_small else State.complete


def _hand_on(result: Completeness, results: Path) -> list[Path]:
    """Write what later experiments read, from a set of runs that is whole.

    Args:
        result: what the completeness check found.
        results: the folder for all results.

    Returns:
        The files; none for an experiment that hands nothing on, or for a trial that gives nothing.
    """
    name = result.settled.name
    experiment = find_experiment(name)
    if not experiment.hands_on or not result.passed:
        return []
    own = results / name
    concluded = experiment.conclude(
        Results(
            config=result.settled.config,
            jobs=[one.job for one in result.checked],
            data_roots=[one.data_root for one in result.checked],
            folder=own / TRIAL_FOLDER if result.why_small else own,
            why_trial=result.why_small,
            from_before=result.settled.from_before,
        )
    )
    return concluded.files


def _remake(
    name: str, root: Path, results: Path, overrides: Sequence[str], config: Path | None
) -> Remade:
    """Make the results of one experiment again.

    Args:
        name: the experiment.
        root: the repository root, where the runs are.
        results: the folder for all results.
        overrides: the ``--set`` values that were used for the runs.
        config: an extra YAML file that was used for the runs.

    Returns:
        What became of it.

    Raises:
        PlanError: when an earlier experiment has not decided a setting yet.
        ValueError: one of ``_UNUSABLE``, when the runs cannot be analysed.
    """
    result = check_completeness(name, root, overrides, config)
    log_completeness(result)
    state = _state_of(result)
    why = "" if state is State.complete else summary_line(result)
    # First, because a folder with nothing but damaged runs is not an empty one.
    require_sound(result)
    if state is State.waiting:
        return Remade(name, state, why=why, result=result)
    handed = _hand_on(result, results)
    data = replace(input_of(result, config, overrides), results=results)
    try:
        written = write_report(name, results / name, data)
    except (GroupError, PairError) as error:
        # So many runs are missing that no table can be filled. That is no fault of the others.
        if state is not State.unfinished or result.open_end:
            raise
        return Remade(name, State.waiting, why=f"{why}; {error}", result=result)
    return Remade(name, state, [*handed, *written], why, result)


def is_started(experiment: str, runs_root: Path) -> bool:
    """Say whether an experiment has a run, finished or not.

    Args:
        experiment: its name.
        runs_root: the folder of all experiments' runs.

    Returns:
        False for a folder that holds only logs, such as after a look at the plan.
    """
    folder = runs_root / experiment
    return bool(run_folders(folder) or unfinished_runs(folder))


def study_experiments(
    root: Path, overrides: Sequence[str] = (), config: Path | None = None
) -> list[str]:
    """List the experiments whose results belong to the study as far as it is.

    Args:
        root: the repository root, where the runs are.
        overrides: the ``--set`` values that were used for the runs.
        config: an extra YAML file that was used for them.

    Returns:
        Experiments 1 to 3, and every sensitivity variant as soon as one of them has a run.
    """
    runs_root = experiment_folder(load_config(None, config, overrides), "", root)
    variants = sensitivity_experiments()
    started = any(is_started(name, runs_root) for name in variants)
    return [*STUDY, *(variants if started else [])]


def remake_study(
    root: Path, results: Path, overrides: Sequence[str] = (), config: Path | None = None
) -> list[Remade]:
    """Make the results of the study again, one experiment after the other.

    Args:
        root: the repository root, where the runs are.
        results: the folder for all results, ``results/`` or another one to compare with it.
        overrides: the ``--set`` values that were used for the runs of all of them.
        config: an extra YAML file that was used for them.

    Returns:
        What became of each, in the order of the study: Experiments 1 to 3, and the sensitivity
        variants once one of them has a run.

    Raises:
        ConfigError: when a setting is not valid.
    """
    remade = []
    for name in study_experiments(root, overrides, config):
        try:
            one = _remake(name, root, results, overrides, config)
        except PlanError as error:
            one = Remade(name, State.waiting, why=str(error))
        except _UNUSABLE as error:
            one = Remade(name, State.unusable, why=str(error))
        events.log_remade(one)
        remade.append(one)
    return remade
