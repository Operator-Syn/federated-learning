"""Work the main numbers of the tables out a second time, straight from the run folders.

Making a table again with the code that wrote it finds a file that is old or was changed. It cannot
find a mistake in that code. So the main columns are averaged here once more, with nothing but the
``summary.json`` of every run and plain arithmetic. For example, with two seeds::

    Test BA of S0 = (0.700 + 0.710) / 2 = 0.705

Only the columns that are such a mean (or, for the lowest participation in Experiment 2, a minimum)
are counted again. Intervals, p values and verdicts have their own tests against other libraries.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from statistics import fmean
from typing import Any

from ambagai.experiments.exp3 import BASELINE
from ambagai.experiments.planner import Job
from ambagai.experiments.sensitivity import is_for_tau_alone, is_sensitivity
from ambagai.logging.summary import SUMMARY_FILE
from ambagai.reporting.looks import approach_name
from ambagai.study.compare import Difference, FileCheck, compare_values

Summary = Mapping[str, Any]
# What the cells in the first columns of a row say, for example ("S2", "Baseline").
RowKey = tuple[str, ...]

_TIERS = ("high", "medium", "low")
# Heading in the table to the field of summary.json, with a dot for a value per tier.
_MEANS = {
    "Lowest u": "min_u",
    "Test BA": "overall_test_ba",
    "Station BA, high minus low": "tier_gap_ba",
    "Station BA, lowest 10%": "lowest10_mean_ba",
    "Round duration": "mean_round_duration",
    "Stations with d(s) > D": "n_stations_d_gt_D",
    **{f"Mean u, {tier}": f"tier_mean_u.{tier}" for tier in _TIERS},
    **{f"Station BA, {tier}": f"tier_mean_ba.{tier}" for tier in _TIERS},
}


@dataclass(frozen=True)
class Column:
    """A column that is worked out again.

    Attributes:
        field: the field of ``summary.json``.
        over_seeds: how the values of all seeds become one.
    """

    field: str
    over_seeds: Callable[[Sequence[float]], float] = fmean


@dataclass(frozen=True)
class CountedTable:
    """A table whose main columns are worked out again.

    Attributes:
        experiment: whose table it is.
        name: its file name without an ending.
        key_columns: the columns that say which condition a row is about.
        key_of: gives the same words for a run of the plan.
        columns: heading to column.
    """

    experiment: str
    name: str
    key_columns: tuple[str, ...]
    key_of: Callable[[Job], RowKey]
    columns: Mapping[str, Column]


def _scenario(job: Job) -> str:
    """Name the scenario of a run as the tables do: ``S4@0.3``."""
    return job.condition.label.partition(",")[0]


def _approach(job: Job) -> RowKey:
    """Say which row of Experiment 3's tables a run belongs to."""
    return (_scenario(job), approach_name(job.config.selection.mechanism))


def _configuration(job: Job) -> RowKey:
    """Say which row of Experiment 2's table a run belongs to."""
    config = job.config
    mechanism = approach_name(config.selection.mechanism)
    return (mechanism, str(config.fl.K), f"{config.effective_rho:.2f}")


_OF_MEANS = {heading: Column(field) for heading, field in _MEANS.items()}
TABLES = (
    CountedTable("exp1", "T-exp1", ("Scenario",), lambda job: (_scenario(job),), _OF_MEANS),
    CountedTable(
        "exp2",
        "T-exp2",
        ("Mechanism", "K", "Floor"),
        _configuration,
        {
            "Validation BA": Column("overall_val_ba_final"),
            "Lowest u": Column("min_u", min),
        },
    ),
    CountedTable("exp3", "T-exp3-measures", ("Scenario", "Approach"), _approach, _OF_MEANS),
)
# The same columns as in the table that judges, whose numbers are differences of two such means.
_DIFFERENCES = {"Lowest u, difference": "min_u", "Test BA, difference": "overall_test_ba"}
_VERDICT = CountedTable(
    "exp3",
    "T-exp3-verdict",
    ("Scenario",),
    lambda job: (_scenario(job),),
    {heading: Column(field) for heading, field in _DIFFERENCES.items()},
)


def _field(summary: Summary, name: str) -> float:
    """Read a field of a summary; a dot leads into a value per tier."""
    node: Any = summary
    for part in name.split("."):
        node = node[part]
    return float(node)


def _summaries(key_of: Callable[[Job], RowKey], jobs: Sequence[Job]) -> dict[RowKey, list[Summary]]:
    """Read the summary of every run, by the row it belongs to."""
    found: dict[RowKey, list[Summary]] = {}
    for job in jobs:
        text = (job.folder / SUMMARY_FILE).read_text(encoding="utf-8")
        found.setdefault(key_of(job), []).append(json.loads(text))
    return found


def _means_again(table: CountedTable, jobs: Sequence[Job]) -> dict[str, float]:
    """Average every main column of a table, straight from the summaries."""
    return {
        f"{', '.join(key)}, {heading}": column.over_seeds([_field(one, column.field) for one in of])
        for key, of in _summaries(table.key_of, jobs).items()
        for heading, column in table.columns.items()
    }


def _stored_cells(path: Path, table: CountedTable) -> dict[str, str]:
    """Read the same columns from a stored table."""
    with path.open(encoding="utf-8", newline="") as file:
        return {
            f"{', '.join(row[name] for name in table.key_columns)}, {heading}": row[heading]
            for row in csv.DictReader(file)
            for heading in table.columns
        }


def _differences_again(jobs: Sequence[Job]) -> dict[str, float]:
    """Work out Experiment 3's two judged differences: the mechanism's mean minus the baseline's.

    The mean of the differences per seed is the same number as the difference of the two means.
    """
    groups = _summaries(_approach, jobs)
    baseline = approach_name(BASELINE)
    return {
        f"{scenario}, {heading}": fmean(_field(one, field) for one in of)
        - fmean(_field(one, field) for one in groups[scenario, baseline])
        for (scenario, approach), of in groups.items()
        if approach != baseline
        for heading, field in _DIFFERENCES.items()
    }


def _tau_again(jobs: Sequence[Job], fraction: float) -> dict[str, float]:
    """Work tau out: a fraction of the baseline's mean score when every station is online."""
    scores = [
        _field(one, "overall_val_ba_final")
        for (scenario,), of in _summaries(lambda job: (_scenario(job),), jobs).items()
        if scenario == "S0"
        for one in of
    ]
    return {"tau": fraction * fmean(scores)}


def _tables_like(experiment: str) -> str:
    """Name the experiment whose tables another one has: a variant has those of Experiment 3."""
    return "exp3" if is_sensitivity(experiment) else experiment


def _check(
    file: str, stored: Callable[[], Mapping[str, Any]], again: Mapping[str, Any]
) -> FileCheck:
    """Compare what a file holds with what was worked out again.

    Args:
        file: the file, from the results folder on.
        stored: reads the numbers from it.
        again: the numbers.

    Returns:
        How many numbers were compared, and which ones differ.
    """
    name = f"{file}, counted again"
    try:
        return compare_values(name, stored(), again)
    except (KeyError, ValueError, OSError) as error:
        return FileCheck(name, 0, [Difference(name, f"cannot be read ({error!r})")])


def count_again(
    experiment: str, jobs: Sequence[Job], folder: Path, results: Path
) -> list[FileCheck]:
    """Work the main numbers of one experiment out again and compare them with the stored ones.

    Args:
        experiment: the experiment.
        jobs: every run of it, all finished.
        folder: where its tables are; a trial has a folder of its own.
        results: the folder for all results, which ``folder`` is in.

    Returns:
        One check for every table that has such numbers.
    """
    place, like = folder.relative_to(results).as_posix(), _tables_like(experiment)
    # No row of a table is about the runs that only give tau.
    jobs = [job for job in jobs if not is_for_tau_alone(job.condition)]
    checks = [
        _check(
            f"{place}/{table.name}.csv",
            partial(_stored_cells, folder / f"{table.name}.csv", table),
            _means_again(table, jobs),
        )
        for table in TABLES
        if table.experiment == like
    ]
    verdict = folder / f"{_VERDICT.name}.csv"
    if like == _VERDICT.experiment:
        checks.append(
            _check(
                f"{place}/{verdict.name}",
                partial(_stored_cells, verdict, _VERDICT),
                _differences_again(jobs),
            )
        )
    return checks


def count_tau_again(jobs: Sequence[Job], path: Path) -> FileCheck:
    """Work tau out again and compare it with the stored one.

    Args:
        jobs: every run of Experiment 1, all finished.
        path: ``tau.json``.

    Returns:
        The check of that one number.
    """
    fraction = jobs[0].config.metrics.threshold_fraction
    return _check(
        path.name,
        lambda: {"tau": json.loads(path.read_text(encoding="utf-8"))["tau"]},
        _tau_again(jobs, fraction),
    )
