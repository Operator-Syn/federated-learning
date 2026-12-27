"""The report of Experiment 1: T-exp1, T-exp1-tiers and the figures F-1, F-2 and F-3 (RQ3).

It reads finished runs only and trains nothing, so it can be repeated at any time. As long as the
numbers are not results (:mod:`ambagai.reporting.trial`) everything goes into a folder ``trial``
and carries the mark.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from ambagai.config.schema import ResolvedConfig
from ambagai.experiments.exp1 import scenario_condition
from ambagai.reporting.catalog import Report, ReportInput
from ambagai.reporting.curve_figure import draw_curves
from ambagai.reporting.exp1_tables import check_fields, scenario_rows, tier_rows
from ambagai.reporting.figures import thesis_style, write_figure
from ambagai.reporting.interval_cells import Row, for_csv, for_reader
from ambagai.reporting.participation_figure import draw_participation
from ambagai.reporting.run_groups import RunGroup, group_runs
from ambagai.reporting.sources import warn_of_sources
from ambagai.reporting.station_score_figure import draw_station_scores
from ambagai.reporting.tables import write_table
from ambagai.reporting.trial import reasons_for_trial

TRIAL_FOLDER = "trial"

_ABOUT_MEANS = (
    "Each number is the mean over the seeds, with its 95% interval (Student's t). BA is balanced "
    "accuracy, on the test months; u is the share of rounds in which a station's update was part "
    "of the average; D is the deadline of a round. Round durations are in the time unit of the "
    "simulation."
)
_ABOUT_TIERS = (
    "A station is scored on the demand levels that occur in its own test months. One that lacks a "
    "level, mostly below usual, is spared the recall of that level, so a tier with many such "
    "stations can have a higher mean although its months are not predicted better. The recalls "
    "count all test months of the tier together and do not have this problem."
)


def scenario_conditions(config: ResolvedConfig) -> dict[str, Mapping[str, object]]:
    """List the conditions of Experiment 1: the baseline in every scenario.

    Args:
        config: the experiment's config; ``exp3.scenarios`` lists the scenarios.

    Returns:
        For each scenario's short name the settings that make it.
    """
    return {label: scenario_condition(label).settings for label in config.exp3.scenarios}


def _write_tables(
    folder: Path, groups: Sequence[RunGroup], config: ResolvedConfig, why_trial: Sequence[str]
) -> list[Path]:
    """Write the two tables.

    Args:
        folder: where they go.
        groups: the runs of each scenario.
        config: the experiment's config.
        why_trial: why the numbers are not results.

    Returns:
        Their Markdown files.
    """
    runs, method = [run for group in groups for run in group.runs], config.stats.ci
    target = config.exp2.participation_target

    # The engine is part of the settings, so all runs of a report have the same one.
    about_runs = [
        f"All runs were made with the `{config.engine.name}` engine.",
        *warn_of_sources(runs),
    ]

    def table(name: str, rows: Sequence[Row], title: str, *notes: str) -> Path:
        return write_table(
            folder, name, for_csv(rows), title, runs, why_trial, notes, shown=for_reader(rows)
        )

    return [
        table(
            "T-exp1",
            scenario_rows(groups, target, method),
            "T-exp1: the baseline in each scenario",
            _ABOUT_MEANS,
            "Read the station scores of the tiers together with T-exp1-tiers.",
            *about_runs,
        ),
        table(
            "T-exp1-tiers",
            tier_rows(groups, method),
            "T-exp1-tiers: how well each tier is predicted",
            _ABOUT_MEANS,
            _ABOUT_TIERS,
            *about_runs,
        ),
    ]


def _write_figures(
    folder: Path, groups: Sequence[RunGroup], config: ResolvedConfig, why_trial: Sequence[str]
) -> list[Path]:
    """Write the three figures.

    Args:
        folder: where they go.
        groups: the runs of each scenario.
        config: the experiment's config.
        why_trial: why they show no results.

    Returns:
        Their PNG files.
    """
    runs = [run for group in groups for run in group.runs]
    target = config.exp2.participation_target
    with thesis_style():
        figures = {
            "F-1": (
                draw_curves(groups, config.stats.ci),
                "Validation balanced accuracy per round, mean over seeds with 95% interval",
            ),
            "F-2": (
                draw_participation(groups, target),
                "Participation rate per station, mean over seeds, by tier",
            ),
            "F-3": (
                draw_station_scores(groups),
                "Test balanced accuracy per station, mean over seeds, by tier",
            ),
        }
        return [
            write_figure(folder, name, figure, title, runs, why_trial)
            for name, (figure, title) in figures.items()
        ]


def write(folder: Path, data: ReportInput) -> list[Path]:
    """Write every table and figure of Experiment 1.

    Args:
        folder: the experiment's result folder, ``results/exp1``.
        data: the settings and the finished runs.

    Returns:
        The files to look at: two tables and three pictures.

    Raises:
        GroupError: when no run fits, or the runs cannot be compared.
        FinishedRunError: when a run lacks a value that is needed.
    """
    config = data.config
    groups = group_runs(data.conditions, config.exp.seeds, data.runs)
    check_fields(groups)
    why_trial = reasons_for_trial(data.own, config, list(data.conditions), groups)
    place = folder / TRIAL_FOLDER if why_trial else folder
    return [
        *_write_tables(place / "tables", groups, config, why_trial),
        *_write_figures(place / "figures", groups, config, why_trial),
    ]


REPORT = Report(conditions=scenario_conditions, write=write)
