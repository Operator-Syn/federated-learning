"""The report of Experiment 2: T-exp2, T-exp2-best and the figure F-4 (RQ4).

It reads finished runs only and trains nothing. The winner is worked out again here with the module
the experiment itself uses (:mod:`ambagai.experiments.exp2.choice`), so the tables and
``results/exp2_choice.json`` cannot name different ones. It works before all runs are there, too:
the tables then hold what is finished, are marked as a trial, and name no winner.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from ambagai.config.schema import ResolvedConfig
from ambagai.experiments.exp2.choice import GridState, follow_edge, is_feasible
from ambagai.experiments.exp2.grid import Cell, cell_of, planned_cells
from ambagai.experiments.exp2.outcome import read_outcomes
from ambagai.experiments.exp2.run import require_kept_floors
from ambagai.experiments.planner import PlanError
from ambagai.logging.finished_run import FinishedRun
from ambagai.reporting.catalog import Report, ReportInput, Settings
from ambagai.reporting.exp2_tables import GridResults, best_rows, grid_rows
from ambagai.reporting.figures import thesis_style, write_figure
from ambagai.reporting.grid_figure import GridPoint, draw_grids
from ambagai.reporting.interval_cells import Row, for_csv, for_reader
from ambagai.reporting.run_groups import GroupError, RunGroup, group_runs, pick_runs
from ambagai.reporting.sources import warn_of_sources
from ambagai.reporting.tables import remove_table, write_table
from ambagai.reporting.trial import TRIAL_FOLDER, reasons_for_trial

_BEST = "T-exp2-best"
_ABOUT_MEANS = (
    "The validation BA is the balanced accuracy of the final model on the validation months, as "
    "the mean over the seeds with its 95% interval (Student's t). u is the share of rounds in "
    "which a station's update was part of the average, and the lowest u is the one of any station "
    "in any seed. No test score takes part in the choice, so none is shown."
)
_ABOUT_FLOOR = (
    "The floor gives places to online stations that were selected in less than its share of the "
    "rounds. The last two numbers say how large a share of all places went to them, and in how "
    "many of the {T} rounds at least one of them was not selected all the same. The second "
    "happens only when more stations are behind than there are places."
)
_ABOUT_LUCK = (
    "The chosen configuration has the highest mean of many, so a part of its lead is luck. The "
    "last column is a difference seed by seed with its 95% interval. It is no test, and "
    "Experiment 2 makes none."
)
_NO_WINNER_YET = (
    "No configuration is chosen here, because runs are missing. The choice compares all of them."
)
_NOTHING_FEASIBLE = "No configuration is feasible, so none is chosen."


# ------------------------------------------------------------------- which configurations there are
def grid_conditions(config: ResolvedConfig) -> dict[str, Settings]:
    """List the configurations of the planned grid.

    Args:
        config: the experiment's config.

    Returns:
        For each configuration's name the settings that make it.
    """
    return {cell.label: cell.settings for cell in planned_cells(config.exp2)}


def _grid_state(config: ResolvedConfig, groups: Mapping[Cell, RunGroup]) -> GridState | None:
    """Apply the rule to the configurations that have all their seeds.

    Args:
        config: the experiment's config.
        groups: the runs of each configuration.

    Returns:
        The choice so far and what is still to run past the edge; None while a planned
        configuration is not finished, because the rule compares all of them.
    """
    planned = planned_cells(config.exp2)
    done = {cell: group.runs for cell, group in groups.items() if not group.missing_seeds}
    if not set(planned) <= set(done):
        return None
    return follow_edge(read_outcomes(done), planned, config.exp2)


def conditions_past_the_edge(
    config: ResolvedConfig,
    conditions: Mapping[str, ResolvedConfig],
    runs: Sequence[FinishedRun],
) -> dict[str, Settings]:
    """List the configurations that belong to the experiment because of what the grid showed.

    Args:
        config: the experiment's config.
        conditions: the config of every configuration known so far.
        runs: every finished run.

    Returns:
        The settings of each further one; empty while the planned grid is not finished.
    """
    seeds = config.exp.seeds
    groups = {cell_of(one): pick_runs(label, one, seeds, runs) for label, one in conditions.items()}
    state = _grid_state(config, groups)
    return {cell.label: cell.settings for cell in state.missing} if state else {}


# --------------------------------------------------------------------------------- what they showed
def read_grid(data: ReportInput, groups: Sequence[RunGroup]) -> GridResults:
    """Work out what the runs say about the grid.

    Args:
        data: the settings and the finished runs.
        groups: the runs of each configuration.

    Returns:
        The results.

    Raises:
        GroupError: when a floor broke its own rule in a run.
        FinishedRunError: when a run lacks a value that is needed.
    """
    by_cell = {cell_of(data.conditions[group.label]): group for group in groups}
    outcomes = read_outcomes({cell: group.runs for cell, group in by_cell.items()})
    try:
        require_kept_floors(outcomes)
    except PlanError as error:
        raise GroupError(str(error)) from error
    settings, state = data.config.exp2, _grid_state(data.config, by_cell)
    if state and state.missing:
        # The winner so far lies on the edge, and the configurations past it are not finished.
        state = None
    # Before the choice the first target is the one to look at.
    target = state.choice.target if state else settings.participation_target
    return GridResults(
        groups=by_cell,
        outcomes={one.cell: one for one in outcomes},
        feasible=frozenset(
            one.cell for one in outcomes if is_feasible(one, target, settings.feasible_if)
        ),
        target=target,
        state=state,
    )


# ---------------------------------------------------------------------------------------- the files
def _about_choice(results: GridResults, first_target: float, is_trial: bool) -> list[str]:
    """Say what feasible means here and what was chosen.

    Args:
        results: the grid.
        first_target: the participation target that was tried first.
        is_trial: whether these runs are a trial, whose choice no experiment uses.

    Returns:
        Two paragraphs.
    """
    feasible = f"Feasible: no station's u is below {results.target:.2f} in any seed."
    if results.state is None:
        return [feasible, _NO_WINNER_YET]
    if results.target != first_target:
        feasible += f" No configuration reached {first_target:.2f}, so the target was lowered."
    if results.chosen is None:
        return [feasible, _NOTHING_FEASIBLE]
    added = len(results.state.added)
    chosen = (
        f"The rule picks {results.chosen.label}. This is a trial, so Experiment 3 does not use it."
        if is_trial
        else f"Chosen for Experiment 3: {results.chosen.label}."
    )
    if added:
        chosen += f" The best one of the planned grid lay on its edge, so {added} were added."
    if results.state.on_edge:
        chosen += " It lies on the edge of what was tried."
    return [feasible, chosen]


def _write_tables(
    folder: Path, results: GridResults, config: ResolvedConfig, why_trial: Sequence[str]
) -> list[Path]:
    """Write T-exp2, and T-exp2-best when there is a winner.

    Args:
        folder: where they go.
        results: the grid.
        config: the experiment's config.
        why_trial: why the numbers are not results.

    Returns:
        Their Markdown files.
    """
    runs = [run for group in results.groups.values() for run in group.runs]
    method = config.stats.ci
    about = [
        *_about_choice(results, config.exp2.participation_target, bool(why_trial)),
        _ABOUT_MEANS,
    ]
    about_runs = [
        f"All runs were made with the `{config.engine.name}` engine.",
        *warn_of_sources(runs),
    ]

    def table(name: str, rows: Sequence[Row], title: str, *notes: str) -> Path:
        return write_table(
            folder, name, for_csv(rows), title, runs, why_trial, notes, shown=for_reader(rows)
        )

    floor = _ABOUT_FLOOR.format(T=config.fl.T)
    every = table(
        "T-exp2",
        grid_rows(results, method),
        "T-exp2: every configuration of the three mechanisms",
        *about, floor, *about_runs,
    )  # fmt: skip
    if not (best := best_rows(results, method)):
        # An earlier report may have named a winner here.
        remove_table(folder, _BEST, "this report has no winner")
        return [every]
    title = "T-exp2-best: the best configuration of each mechanism"
    return [every, table(_BEST, best, title, *about, _ABOUT_LUCK, *about_runs)]


def _write_figure(folder: Path, results: GridResults, why_trial: Sequence[str]) -> Path:
    """Write F-4 and return its PNG."""
    points = [
        GridPoint(
            cell=cell,
            val_ba=one.mean_val_ba,
            lowest_u=one.lowest,
            is_feasible=cell in results.feasible,
            is_chosen=cell == results.chosen,
        )
        for cell, one in results.outcomes.items()
    ]
    runs = [run for group in results.groups.values() for run in group.runs]
    title = (
        "Validation balanced accuracy (mean over seeds) and lowest participation rate of any "
        "station in any seed, over K and the participation floor, for each mechanism"
    )
    with thesis_style():
        return write_figure(
            folder, "F-4", draw_grids(points, results.target), title, runs, why_trial
        )


def write(folder: Path, data: ReportInput) -> list[Path]:
    """Write every table and figure of Experiment 2.

    Args:
        folder: the experiment's result folder, ``results/exp2``.
        data: the settings and the finished runs.

    Returns:
        The files to look at.

    Raises:
        GroupError: when no run fits, the runs cannot be compared, or a floor broke its rule.
        FinishedRunError: when a run lacks a value that is needed.
    """
    groups = group_runs(data.conditions, data.config.exp.seeds, data.runs)
    results = read_grid(data, groups)
    why_trial = [
        *reasons_for_trial(data.own, data.config, list(data.conditions), groups),
        *data.not_passed,
    ]
    place = folder / TRIAL_FOLDER if why_trial else folder
    return [
        *_write_tables(place / "tables", results, data.config, why_trial),
        _write_figure(place / "figures", results, why_trial),
    ]


REPORT = Report(conditions=grid_conditions, write=write, further=conditions_past_the_edge)
