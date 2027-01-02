"""Work T-sens out a second time, straight from the run folders (M8).

Like :mod:`ambagai.study.second_count`, and for the same reason: a table that is made again has the
same mistake as the code that makes it. Here the differences, their signs and the answer "robust"
come from nothing but the ``summary.json`` of every run and plain arithmetic. For example, with two
seeds of each approach::

    difference = (0.12 + 0.10) / 2 - (0.05 + 0.05) / 2 = 0.06, so the sign is +

The time to tau is not counted here: it is in no summary.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

from ambagai.experiments.exp3 import BASELINE
from ambagai.experiments.planner import Job
from ambagai.logging.summary import SUMMARY_FILE
from ambagai.study.compare import Difference, FileCheck, compare_values

TABLE = "T-sens.csv"
# The measure in the table to the fields that lead to it in summary.json.
_FIELDS = {
    "Lowest u": ("min_u",),
    "Test BA": ("overall_test_ba",),
    "Station BA, low": ("tier_mean_ba", "low"),
    "Round duration": ("mean_round_duration",),
}
# What the computer leaves of a zero, beside numbers of this size.
_ZERO = 1e-12

# One finding: scenario and measure.
Key = tuple[str, str]


def _compared_jobs(jobs: Sequence[Job]) -> list[Job]:
    """Keep the runs that are compared, by their K.

    A variant with other labels can also have baseline runs with another K. They only give it its
    tau.
    """
    used = {job.config.fl.K for job in jobs if job.config.selection.mechanism != BASELINE}
    return [job for job in jobs if job.config.fl.K in used]


def _values(jobs: Sequence[Job]) -> dict[tuple[Key, bool], list[float]]:
    """Read every measure of every run, by scenario, measure and whether it is the baseline."""
    found: dict[tuple[Key, bool], list[float]] = {}
    for job in jobs:
        scenario = job.condition.label.partition(",")[0]
        is_baseline = job.config.selection.mechanism == BASELINE
        summary = json.loads((job.folder / SUMMARY_FILE).read_text(encoding="utf-8"))
        for measure, path in _FIELDS.items():
            node: Any = summary
            for part in path:
                node = node[part]
            found.setdefault(((scenario, measure), is_baseline), []).append(float(node))
    return found


def _differences(jobs: Sequence[Job]) -> dict[Key, float]:
    """Subtract the baseline's mean from the mechanism's, for every finding.

    Args:
        jobs: every run of Experiment 3 or of one variant.

    Returns:
        Zero where only the rounding of a zero is left.
    """
    values, found = _values(_compared_jobs(jobs)), {}
    for (key, is_baseline), ours in values.items():
        if is_baseline:
            continue
        theirs = fmean(values[key, True])
        gap = fmean(ours) - theirs
        found[key] = 0.0 if abs(gap) <= _ZERO * max(1.0, abs(theirs)) else gap
    return found


def _sign(gap: float) -> str:
    """Write the sign of a difference as the table does."""
    return "0" if gap == 0 else "+" if gap > 0 else "-"


def _answer(signs: Sequence[str]) -> str:
    """Say whether a finding is robust: the first sign is the main run's, and none is missing."""
    main, *others = signs
    if main == "0":
        return "no direction"
    return "yes" if all(other == main for other in others) else "no"


def _again(jobs: Mapping[str, Sequence[Job]]) -> dict[str, float | str]:
    """Work every difference, sign and answer out.

    Args:
        jobs: the runs behind every column, the main run first.

    Returns:
        The place in the table to what should stand there.
    """
    columns = {name: _differences(of) for name, of in jobs.items()}
    main = next(iter(columns.values()))
    cells: dict[str, float | str] = {}
    for key in main:
        row = ", ".join(key)
        for name, found in columns.items():
            cells[f"{row}, {name}: difference"] = found[key]
            cells[f"{row}, {name}: sign"] = _sign(found[key])
        cells[f"{row}, Robust"] = _answer([_sign(found[key]) for found in columns.values()])
    return cells


def _stored(path: Path, columns: Sequence[str]) -> dict[str, str]:
    """Read the same cells from the stored table."""
    headings = [f"{name}: {part}" for name in columns for part in ("difference", "sign")]
    with path.open(encoding="utf-8", newline="") as file:
        return {
            f"{row['Scenario']}, {row['Measure']}, {heading}": row[heading]
            for row in csv.DictReader(file)
            if row["Measure"] in _FIELDS
            for heading in [*headings, "Robust"]
        }


def count_robustness_again(
    jobs: Mapping[str, Sequence[Job]], folder: Path, results: Path
) -> FileCheck:
    """Work T-sens out again and compare it with the stored table.

    Args:
        jobs: for the heading of every column its finished runs, the main run first. Every set is
            complete.
        folder: where the table is; a trial has a folder of its own.
        results: the folder for all results, which ``folder`` is in.

    Returns:
        How many cells were compared, and which ones differ.
    """
    name = f"{(folder / TABLE).relative_to(results).as_posix()}, counted again"
    again = _again(jobs)
    try:
        return compare_values(name, _stored(folder / TABLE, list(jobs)), again)
    except (KeyError, ValueError, OSError) as error:
        return FileCheck(name, 0, [Difference(name, f"cannot be read ({error!r})")])
