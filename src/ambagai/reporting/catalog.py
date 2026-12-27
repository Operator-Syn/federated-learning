"""Which experiments have a report, and how one is made from the finished runs.

A report is one module with a :class:`Report` and one line in :data:`REPORTS`. It says which
conditions the experiment has and how its tables and figures are written; finding the runs is the
same for every experiment and happens here.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ambagai.config.loader import load_config
from ambagai.config.registry import Registry
from ambagai.config.schema import ResolvedConfig
from ambagai.experiments.planner import as_overrides
from ambagai.logging.finished_run import FinishedRun, find_runs


@dataclass(frozen=True)
class ReportInput:
    """What a report is made from.

    Attributes:
        own: the experiment's config, without anything given on the command line.
        config: the same with the command line's settings. The runs are looked up with it.
        conditions: the complete config of every condition, by its short name.
        runs: every finished run of the experiment.
    """

    own: ResolvedConfig
    config: ResolvedConfig
    conditions: Mapping[str, ResolvedConfig]
    runs: Sequence[FinishedRun]


@dataclass(frozen=True)
class Report:
    """The report of one experiment.

    Attributes:
        conditions: gives for each condition's short name the settings that make it.
        write: writes the tables and figures into a folder and returns the files to look at.
    """

    conditions: Callable[[ResolvedConfig], Mapping[str, Mapping[str, object]]]
    write: Callable[[Path, ReportInput], list[Path]]


REPORTS = Registry("report", "`ambagai results report --experiment`")
REPORTS.register("exp1", "ambagai.reporting.exp1:REPORT")


def read_input(
    experiment: str,
    root: Path,
    config: Path | None = None,
    overrides: Sequence[str] = (),
) -> ReportInput:
    """Find everything a report needs: the settings of every condition and the finished runs.

    Args:
        experiment: the experiment's name.
        root: the repository root, which a relative ``log.dir`` starts from.
        config: an extra YAML file that was used for the runs.
        overrides: the ``--set`` values that were used for the runs.

    Returns:
        The input.

    Raises:
        UnknownOptionError: when the experiment has no report.
        ConfigError: when the settings are not valid.
        FinishedRunError: when a finished run is damaged.
    """
    report: Report = REPORTS.get_entry(experiment).resolve()
    used = load_config(experiment, config, overrides)
    conditions = {
        label: load_config(experiment, config, [*overrides, *as_overrides(settings)])
        for label, settings in report.conditions(used).items()
    }
    runs = find_runs(root / used.log.dir / experiment)
    return ReportInput(load_config(experiment), used, conditions, runs)


def write_report(experiment: str, folder: Path, data: ReportInput) -> list[Path]:
    """Write the tables and figures of an experiment.

    Args:
        experiment: the experiment's name.
        folder: its result folder.
        data: the settings and the runs, from :func:`read_input`.

    Returns:
        The files to look at.
    """
    report: Report = REPORTS.get_entry(experiment).resolve()
    return report.write(folder, data)
