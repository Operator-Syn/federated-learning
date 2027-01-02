"""The two tables of Experiment 1: the baseline in each scenario (RQ3).

``T-exp1`` has one row per scenario. ``T-exp1-tiers`` has one row per scenario and tier, because a
tier's mean station score is only readable beside the number of stations that lack a demand level
and the recall of each level (plan chapter 10).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from ambagai.availability.tiers import TIER_NAMES
from ambagai.data.labels import CLASS_NAMES
from ambagai.experiments.exp1 import REPORTED_MEASURES
from ambagai.logging.finished_run import FinishedRun, require_fields
from ambagai.reporting.interval_cells import Row
from ambagai.reporting.run_groups import RunGroup
from ambagai.reporting.station_means import common_tiers
from ambagai.stats.ci import MeanInterval, mean_interval

Summary = dict[str, Any]


# ----------------------------------------------------------------------------- one row per scenario
def _measures(target: float) -> dict[str, Callable[[Summary], float]]:
    """Name the columns of T-exp1 and say where each comes from.

    Args:
        target: the participation target.

    Returns:
        Heading to a function that reads the value from a run's summary.
    """
    return {
        "Lowest u": lambda run: run["min_u"],
        f"Stations with u below {target:.2f}": lambda run: run["n_below_target"],
        **{f"Mean u, {tier}": lambda run, t=tier: run["tier_mean_u"][t] for tier in TIER_NAMES},
        "Test BA": lambda run: run["overall_test_ba"],
        **{
            f"Station BA, {tier}": lambda run, t=tier: run["tier_mean_ba"][t] for tier in TIER_NAMES
        },
        "Station BA, high minus low": lambda run: run["tier_gap_ba"],
        "Station BA, lowest 10%": lambda run: run["lowest10_mean_ba"],
        "Round duration": lambda run: run["mean_round_duration"],
        "Round duration / D": lambda run: run["mean_round_duration"] / run["D"],
        "Stations with d(s) > D": lambda run: run["n_stations_d_gt_D"],
    }


def _over_seeds(
    runs: Sequence[FinishedRun], read: Callable[[Summary], float], method: str
) -> MeanInterval:
    """Average one measure over the seeds of a scenario."""
    return mean_interval([read(run.summary) for run in runs], method)


def scenario_rows(groups: Sequence[RunGroup], target: float, method: str) -> list[Row]:
    """Build T-exp1.

    Args:
        groups: the runs of each scenario.
        target: the participation target, 0.10 in Ch3.
        method: ``stats.ci``.

    Returns:
        One row per scenario.
    """
    return [
        {
            "Scenario": group.label,
            "Runs": len(group.runs),
            **{
                name: _over_seeds(group.runs, read, method)
                for name, read in _measures(target).items()
            },
        }
        for group in groups
    ]


# -------------------------------------------------------------------- one row per scenario and tier
def _recall_cell(
    runs: Sequence[FinishedRun], tier: str, level: int, method: str
) -> MeanInterval | None:
    """Average the recall of one level in one tier, or return None when no test month has it."""
    recalls = [run.summary["tier_recall"][tier][level] for run in runs]
    # Which months have the level is a fact of the data, so it is the same for every seed.
    return None if None in recalls else mean_interval(recalls, method)


def _stations_that_lack_a_level(group: RunGroup, tier: str, method: str) -> int | MeanInterval:
    """Count the stations of a tier that lack a demand level in their test months.

    With tiers from the records the number is a fact of the data and the same under every seed.
    Where the tiers are drawn for each seed, it is a mean over the seeds.
    """
    counts = [run.summary["tier_n_flagged"][tier] for run in group.runs]
    return counts[0] if len(set(counts)) == 1 else mean_interval(counts, method)


def _tier_row(group: RunGroup, tier: str, method: str) -> Row:
    """Build the row of one tier in one scenario."""
    first = group.runs[0]
    return {
        "Scenario": group.label,
        "Tier": tier,
        "Stations": first.tiers.count(tier),
        "Stations that lack a level": _stations_that_lack_a_level(group, tier, method),
        "Station BA": _over_seeds(group.runs, lambda run: run["tier_mean_ba"][tier], method),
        **{
            f"Recall, {name.replace('_', ' ')}": _recall_cell(group.runs, tier, level, method)
            for level, name in enumerate(CLASS_NAMES)
        },
    }


def tier_rows(groups: Sequence[RunGroup], method: str) -> list[Row]:
    """Build T-exp1-tiers.

    Args:
        groups: the runs of each scenario.
        method: ``stats.ci``.

    Returns:
        One row per scenario and tier.
    """
    return [_tier_row(group, tier, method) for group in groups for tier in TIER_NAMES]


def check_fields(groups: Sequence[RunGroup]) -> None:
    """Stop before anything is written when the runs cannot fill every table and figure.

    Args:
        groups: the runs of each scenario.

    Raises:
        FinishedRunError: when a run lacks a value, naming the fields and the runs.
    """
    require_fields([run for group in groups for run in group.runs], REPORTED_MEASURES)


def check_tiers(groups: Sequence[RunGroup]) -> None:
    """Stop before anything is written when no figure can colour a station by its tier.

    Args:
        groups: the runs of each scenario.

    Raises:
        GroupError: when the stations change their tier from seed to seed.
    """
    for group in groups:
        common_tiers(group.runs)
