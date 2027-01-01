"""The two tables of Experiment 2: every configuration, and the best one of each mechanism (RQ4).

``T-exp2`` has one row per configuration. ``T-exp2-best`` puts the best configuration of every
mechanism beside the chosen one, with the difference between them seed by seed. No column holds a
test score, because the choice must not know one (Ch3 3.5).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ambagai.experiments.exp2.choice import GridState
from ambagai.experiments.exp2.grid import MECHANISM_NAMES, Cell
from ambagai.experiments.exp2.outcome import Outcome
from ambagai.logging.finished_run import FinishedRun
from ambagai.metrics.floor_audit import audit_floor, count_waits
from ambagai.reporting.interval_cells import Row
from ambagai.reporting.run_groups import RunGroup
from ambagai.stats.ci import MeanInterval, mean_interval

CHOSEN = "chosen"
BEST = "best of its mechanism"


@dataclass(frozen=True)
class GridResults:
    """What the report knows about the grid.

    Attributes:
        groups: the runs of every configuration that has one.
        outcomes: what they measured, for the same configurations.
        feasible: the configurations that reach the target.
        target: that target.
        state: the finished choice, or None while runs are missing.
    """

    groups: Mapping[Cell, RunGroup]
    outcomes: Mapping[Cell, Outcome]
    feasible: frozenset[Cell]
    target: float
    state: GridState | None

    @property
    def chosen(self) -> Cell | None:
        """The winner; None while runs are missing, or when nothing is feasible."""
        winner = self.state.choice.chosen if self.state else None
        return winner.cell if winner else None

    @property
    def best(self) -> list[Outcome]:
        """The best configuration of every mechanism, the winner's first; empty until the choice."""
        return list(self.state.choice.best_of_each_mechanism().values()) if self.state else []


def _waits(run: FinishedRun) -> int:
    """Count the rounds in which an online station behind the floor was not selected."""
    rounds, config = run.rounds(["available_all", "selected"]), run.config
    audited = audit_floor(
        rounds["available_all"].tolist(),
        rounds["selected"].tolist(),
        config.selection.floor.rho,
        config.fl.K,
        len(run.tiers),
    )
    return count_waits(audited)


def _floor_cells(outcome: Outcome, runs: Sequence[FinishedRun], method: str) -> Row:
    """Say what the floor did; empty for a configuration without one."""
    has_floor = outcome.cell.rho > 0
    return {
        "Places filled by the floor": mean_interval(outcome.floor_slot_share, method)
        if has_floor
        else None,
        "Rounds in which one behind the floor waited": mean_interval(
            [_waits(run) for run in runs], method
        )
        if has_floor
        else None,
    }


def _own_cells(outcome: Outcome, results: GridResults, method: str) -> Row:
    """Name a configuration and give what the choice looks at."""
    cell = outcome.cell
    return {
        "Mechanism": MECHANISM_NAMES[cell.mechanism],
        "K": cell.K,
        # Two decimals, as in the grid; as a number it would have three.
        "Floor": f"{cell.rho:.2f}",
        "Runs": len(outcome.seeds),
        "Validation BA": mean_interval(outcome.val_ba, method),
        "Lowest u": outcome.lowest,
        "Feasible": "yes" if cell in results.feasible else "no",
    }


def _in_order(cells: Sequence[Cell]) -> list[Cell]:
    """Sort by mechanism in the order of Ch3 3.2, then by K and by floor."""
    order = list(MECHANISM_NAMES)
    return sorted(cells, key=lambda cell: (order.index(cell.mechanism), cell.K, cell.rho))


def grid_rows(results: GridResults, method: str) -> list[Row]:
    """Build T-exp2.

    Args:
        results: the grid.
        method: ``stats.ci``.

    Returns:
        One row per configuration that has a run.
    """
    marks = {outcome.cell: BEST for outcome in results.best}
    if results.chosen:
        marks[results.chosen] = CHOSEN
    return [
        {
            **_own_cells(results.outcomes[cell], results, method),
            **_floor_cells(results.outcomes[cell], results.groups[cell].runs, method),
            "Choice": marks.get(cell, ""),
        }
        for cell in _in_order(list(results.outcomes))
    ]


def _difference(winner: Outcome, other: Outcome, method: str) -> MeanInterval:
    """Average the winner's score minus another one's over the seeds that both have.

    Seed by seed, because both met the same stations online and the same speeds in it (Ch3 3.4.8).
    """
    of_winner = dict(zip(winner.seeds, winner.val_ba, strict=True))
    pairs = zip(other.seeds, other.val_ba, strict=True)
    return mean_interval([of_winner[seed] - score for seed, score in pairs], method)


def best_rows(results: GridResults, method: str) -> list[Row]:
    """Build T-exp2-best.

    Args:
        results: the grid, with a choice.
        method: ``stats.ci``.

    Returns:
        One row per mechanism, the chosen one first; empty when nothing was chosen.
    """
    if results.chosen is None:
        return []
    winner, *_ = results.best
    return [
        {
            **_own_cells(one, results, method),
            "Chosen minus this one": None if one is winner else _difference(winner, one, method),
        }
        for one in results.best
    ]
