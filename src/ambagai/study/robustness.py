"""The last step of ``results all`` and ``results verify``: the robustness tables (M8, CP8).

They put Experiment 3 beside all seven sensitivity variants, so they come after all of them. Which
runs count was settled when each experiment was made again; here their comparisons are only put side
by side. A variant that is missing or cannot be used becomes a column that says so.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from ambagai.config.loader import load_config
from ambagai.experiments.planner import Job
from ambagai.experiments.sensitivity import experiment_of, is_sensitivity
from ambagai.reporting.checked import input_of
from ambagai.reporting.exp3_compared import compare_runs
from ambagai.reporting.exp3_tables import EXPERIMENT
from ambagai.reporting.robustness import (
    FOLDER,
    as_run_set,
    held_to_one_change,
    write_robustness,
)
from ambagai.reporting.robustness_tables import MAIN, Progress, RunSet
from ambagai.study import events
from ambagai.study.remake import Remade, State


@dataclass(frozen=True)
class RobustnessMade:
    """What became of the robustness tables.

    Attributes:
        files: what was written, to look at; none when no set of runs could be read.
        sets: the columns, Experiment 3 first.
        jobs: for every column that has numbers the finished runs behind it.
    """

    files: list[Path]
    sets: list[RunSet]
    jobs: Mapping[str, Sequence[Job]]

    @property
    def open(self) -> list[RunSet]:
        """The columns without numbers."""
        return [one for one in self.sets if one.progress is not Progress.compared]

    @property
    def is_whole(self) -> bool:
        """Whether every column has its numbers."""
        return not self.open

    @property
    def is_unusable(self) -> bool:
        """Whether the runs of a column are there and cannot be used."""
        return any(one.progress is Progress.unusable for one in self.sets)


def _column(
    name: str, one: Remade, results: Path, overrides: Sequence[str], config: Path | None
) -> RunSet:
    """Make the column of one experiment.

    Args:
        name: its heading.
        one: what became of the experiment.
        results: the folder for all results, which tau is in.
        overrides: the ``--set`` values that were used for the runs.
        config: an extra YAML file that was used for them.

    Returns:
        The column, with the reason in place of numbers where there are none.
    """
    if one.state is State.unusable:
        return RunSet(name, Progress.unusable, why_open=one.why)
    if one.result is None or one.state is State.waiting:
        return RunSet(name, Progress.unfinished, why_open=one.why)
    data = replace(input_of(one.result, config, overrides), results=results)
    return as_run_set(name, compare_runs(data, one.name))


def make_robustness(
    remade: Sequence[Remade],
    results: Path,
    overrides: Sequence[str] = (),
    config: Path | None = None,
) -> RobustnessMade | None:
    """Write the robustness tables from experiments that were made again just now.

    Args:
        remade: what became of every experiment of the study.
        results: the folder for all results, with the tau of Experiment 1.
        overrides: the ``--set`` values that were used for the runs.
        config: an extra YAML file that was used for them.

    Returns:
        What became of the tables; None while no sensitivity run is there.
    """
    by_name = {one.name: one for one in remade}
    if not any(is_sensitivity(name) for name in by_name):
        return None
    variants = load_config(None, config, overrides).sensitivity.variants
    main = _column(MAIN, by_name[EXPERIMENT], results, overrides, config)
    columns = [
        held_to_one_change(
            main, _column(name, by_name[experiment_of(name)], results, overrides, config), change
        )
        for name, change in variants.items()
    ]
    sets = [main, *columns]
    names = {MAIN: EXPERIMENT} | {name: experiment_of(name) for name in variants}
    made = RobustnessMade(
        files=write_robustness(results / FOLDER, main, columns),
        sets=sets,
        jobs={
            one.name: result.finished
            for one in sets
            if one.progress is Progress.compared and (result := by_name[names[one.name]].result)
        },
    )
    events.log_robustness_made(made)
    return made
