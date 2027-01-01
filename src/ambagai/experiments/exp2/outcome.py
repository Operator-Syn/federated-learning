"""What the runs of one configuration measured, as far as the choice may know it.

Ch3 3.5: "The test records will not be used during configuration selection." The choice sees a run
only through :class:`Outcome`, which has no field for a test score.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ambagai.experiments.exp2.grid import Cell
from ambagai.logging.finished_run import FinishedRun, require_fields

# The fields of summary.json the choice needs. A floor of 0 leaves the last two empty.
_ALWAYS = ("overall_val_ba_final", "u", "min_u")
_WITH_A_FLOOR = ("floor_violations", "floor_slot_share")


def needed_measures(rho: float) -> tuple[str, ...]:
    """Name the fields of ``summary.json`` that the choice needs.

    Args:
        rho: the run's participation floor.

    Returns:
        The names.
    """
    return (*_ALWAYS, *(_WITH_A_FLOOR if rho > 0 else ()))


@dataclass(frozen=True)
class Outcome:
    """The runs of one configuration, one per seed.

    Attributes:
        cell: the configuration.
        condition_id: its name in ``runs/exp2/``.
        config_hash: the hash of its settings.
        seeds: the seeds of the runs.
        val_ba: the final overall validation balanced accuracy of each run.
        lowest_u: the lowest participation rate among the stations in each run.
        lowest_mean_u: the lowest participation rate after averaging every station over the seeds.
        floor_violations: rounds in which the floor broke its own rule, all runs together.
        floor_slot_share: the share of places that went to stations behind the floor in each run; 0
            without a floor.
    """

    cell: Cell
    condition_id: str
    config_hash: str
    seeds: list[int]
    val_ba: list[float]
    lowest_u: list[float]
    lowest_mean_u: float
    floor_violations: int
    floor_slot_share: list[float]

    @property
    def mean_val_ba(self) -> float:
        """The score the rule compares: the mean over the seeds."""
        return float(np.mean(self.val_ba))

    @property
    def lowest(self) -> float:
        """The lowest participation rate of any station in any seed."""
        return min(self.lowest_u)


def read_outcome(cell: Cell, runs: Sequence[FinishedRun]) -> Outcome:
    """Collect what the runs of a configuration measured.

    Args:
        cell: the configuration.
        runs: its finished runs, at least one.

    Returns:
        The outcome.

    Raises:
        FinishedRunError: when a run has no value for a field that is needed.
    """
    require_fields(runs, needed_measures(cell.rho))
    summaries = [run.summary for run in runs]
    rates = np.array([summary["u"] for summary in summaries], dtype=np.float64)
    return Outcome(
        cell=cell,
        condition_id=runs[0].condition_id,
        config_hash=runs[0].config_hash,
        seeds=[run.seed for run in runs],
        val_ba=[float(summary["overall_val_ba_final"]) for summary in summaries],
        lowest_u=[float(summary["min_u"]) for summary in summaries],
        lowest_mean_u=float(rates.mean(axis=0).min()),
        floor_violations=sum(summary["floor_violations"] or 0 for summary in summaries),
        floor_slot_share=[float(summary["floor_slot_share"] or 0.0) for summary in summaries],
    )


def read_outcomes(groups: Mapping[Cell, Sequence[FinishedRun]]) -> list[Outcome]:
    """Collect the outcome of every configuration that has a run.

    Args:
        groups: the finished runs of each configuration.

    Returns:
        One outcome each, in the same order.
    """
    return [read_outcome(cell, runs) for cell, runs in groups.items() if runs]
