"""``ambagai exp exp2``: the pilot, the grid, one step past its edge, and the choice.

Everything but the mechanism, K and the floor is the same in all runs (Ch3 3.5): scenario S2, the
tuned model, 150 rounds and ten seeds. The runs come in three stages, and each one starts when the
one before is finished:

1. the pilot, K = 10 with a floor of 0.10 for each mechanism (T-EXP-03b). Its runs are those cells
   of the grid, so nothing runs twice;
2. the rest of the 39 configurations;
3. only when the best one lies on the edge of the grid: one more step in that direction.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ambagai.config.loader import load_config
from ambagai.config.schema import ResolvedConfig
from ambagai.experiments.bandwidth import require_bandwidth
from ambagai.experiments.catalog import Conclusion, Experiment, Results
from ambagai.experiments.exp2 import events
from ambagai.experiments.exp2.choice import GridState, follow_edge
from ambagai.experiments.exp2.choice_file import CHOICE_FILE, make_choice, write_choice
from ambagai.experiments.exp2.full_set import EXPERIMENT
from ambagai.experiments.exp2.grid import Cell, cell_of, pilot_cells, planned_cells
from ambagai.experiments.exp2.outcome import Outcome, needed_measures, read_outcomes
from ambagai.experiments.planner import Condition, Job, PlanError
from ambagai.logging.finished_run import FinishedRun, open_run
from ambagai.reporting.trial import changed_without_effect


def measure(jobs: Sequence[Job]) -> list[Outcome]:
    """Read what the finished runs of every configuration measured.

    Args:
        jobs: the runs.

    Returns:
        One outcome per configuration.
    """
    groups: dict[Cell, list[FinishedRun]] = {}
    for job in jobs:
        groups.setdefault(cell_of(job.config), []).append(open_run(job.folder))
    return read_outcomes(groups)


def require_kept_floors(outcomes: Sequence[Outcome]) -> None:
    """Stop when a floor broke its own rule in any round of any run (Eq 3.12, validation check 3).

    That is a mistake in the code and no property of a configuration, so nothing may be chosen.

    Args:
        outcomes: what the configurations measured.

    Raises:
        PlanError: naming the configurations.
    """
    broken = [one for one in outcomes if one.floor_violations]
    if broken:
        events.log_broken_floor(broken)
        raise PlanError(
            "the participation floor left out a station that should have been selected, in "
            f"{'; '.join(one.cell.label for one in broken)}. That is a mistake in the code; run "
            "`ambagai validate check3` and choose nothing from these runs"
        )


def describe(state: GridState) -> list[str]:
    """Say what was chosen, in a few lines for the screen.

    Args:
        state: the finished choice.

    Returns:
        The lines.
    """
    choice = state.choice
    if choice.chosen is None:
        return [
            f"no configuration is chosen: none keeps every station at {choice.target:.2f} or more",
            "Yash decides how to go on",
        ]
    lines = [
        f"chosen: {choice.chosen.cell.label}, validation balanced accuracy "
        f"{choice.chosen.mean_val_ba:.4f}, lowest participation {choice.chosen.lowest:.3f}",
        f"{len(choice.feasible)} of {len(choice.ranked)} configurations keep every station at "
        f"{choice.target:.2f} or more",
    ]
    if choice.is_fallback:
        lines.append("the target was lowered, because none reached the first one")
    if state.on_edge:
        lines.append("it lies on the edge of the grid, which was not extended any further")
    for one in list(choice.best_of_each_mechanism().values())[1:]:
        note = "" if one.cell in choice.feasible else ", not feasible"
        lines.append(f"best of the others: {one.cell.label}, {one.mean_val_ba:.4f}{note}")
    return lines


class Experiment2(Experiment):
    """Three mechanisms x K x floor under S2, and the best of them for Experiment 3."""

    hands_on = CHOICE_FILE
    leaves_open = "RQ4, and the mechanism, K and floor that Experiment 3 compares"

    def needed_measures(self, config: ResolvedConfig) -> tuple[str, ...]:
        """Name what the choice reads."""
        return needed_measures(config.effective_rho)

    def conditions(self, config: ResolvedConfig) -> list[Condition]:
        """Start with the pilot, or with the whole grid when the pilot is not part of it."""
        require_bandwidth(config)
        cells = pilot_cells(config) or planned_cells(config.exp2)
        return [cell.condition for cell in cells]

    def all_conditions(self, config: ResolvedConfig) -> list[Condition]:
        """List the whole grid, without what may follow past its edge."""
        require_bandwidth(config)
        return [cell.condition for cell in planned_cells(config.exp2)]

    def follow_up(self, config: ResolvedConfig, jobs: Sequence[Job]) -> list[Condition]:
        """Go from the pilot to the rest of the grid, and from there past the edge."""
        planned, outcomes = planned_cells(config.exp2), measure(jobs)
        require_kept_floors(outcomes)
        done = {one.cell for one in outcomes}
        rest = [cell for cell in planned if cell not in done]
        if rest:
            events.log_pilot(outcomes, config.exp2.participation_target, len(rest))
            return [cell.condition for cell in rest]
        state = follow_edge(outcomes, planned, config.exp2)
        if state.missing and state.choice.chosen:
            events.log_extension(state.choice.chosen, state.missing)
        return [cell.condition for cell in state.missing]

    def conclude(self, results: Results) -> Conclusion:
        """Choose the configuration and write it for Experiment 3."""
        settings = results.config.exp2
        state = follow_edge(measure(results.jobs), planned_cells(settings), settings)
        lines = describe(state)
        targets = (settings.participation_target, settings.participation_target_fallback)
        events.log_choice(state, targets, lines)
        path = _choice_path(results)
        recorded = changed_without_effect(load_config(EXPERIMENT), results.config)
        write_choice(path, make_choice(state, settings, results.why_trial, recorded))
        events.log_choice_file(path, bool(results.why_trial))
        return Conclusion(lines, files=[path])


def _choice_path(results: Results) -> Path:
    """Name the file: beside the experiments' folders, or inside the trial's own."""
    folder = results.folder if results.why_trial else results.folder.parent
    return folder / CHOICE_FILE
