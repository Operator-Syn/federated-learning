"""Which experiments have a report, and how one is made from the finished runs.

A report is one module with a :class:`Report` and one line in :data:`REPORTS`. It says which
conditions the experiment has and how its tables and figures are written; finding the runs is the
same for every experiment and happens here.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ambagai.config.loader import load_config
from ambagai.config.registry import Registry
from ambagai.config.schema import ResolvedConfig
from ambagai.experiments.catalog import find_experiment, overrides_as_meant
from ambagai.experiments.planner import as_overrides
from ambagai.logging.finished_run import FinishedRun, find_runs, open_run
from ambagai.logging.run_folder import run_folder_path

RESULTS_FOLDER = "results"

# The settings that make one condition, dotted key to value.
Settings = Mapping[str, object]


@dataclass(frozen=True)
class ReportInput:
    """What a report is made from.

    Attributes:
        own: the experiment's config, without anything given on the command line.
        config: the same with the command line's settings. The runs are looked up with it.
        conditions: the complete config of every condition, by its short name.
        runs: every finished run of the experiment, with those of another experiment that count.
        from_before: the settings that an earlier experiment decided, dotted key to value. They are
            in ``conditions`` and not in ``config``.
        results: the folder for all results, where files that several experiments read lie.
        not_passed: why the completeness check did not pass, which keeps the numbers from being
            results; empty when it did (:mod:`ambagai.reporting.checked`).
    """

    own: ResolvedConfig
    config: ResolvedConfig
    conditions: Mapping[str, ResolvedConfig]
    runs: Sequence[FinishedRun]
    from_before: Mapping[str, object] = field(default_factory=dict)
    results: Path = Path("results")
    not_passed: Sequence[str] = ()


@dataclass(frozen=True)
class Report:
    """The report of one experiment.

    Attributes:
        conditions: gives for each condition's short name the settings that make it.
        write: writes the tables and figures into a folder and returns the files to look at.
        used_again: gives for a condition's short name the other experiment whose finished runs
            count for it, or nothing.
        further: for an experiment that goes on after its first runs: from the config, the
            conditions known so far and all runs, it gives the conditions that follow from them.
            It is asked again until nothing new comes.
    """

    conditions: Callable[[ResolvedConfig], Mapping[str, Settings]]
    write: Callable[[Path, ReportInput], list[Path]]
    used_again: Callable[[ResolvedConfig, str], str] = lambda config, label: ""
    further: (
        Callable[
            [ResolvedConfig, Mapping[str, ResolvedConfig], Sequence[FinishedRun]],
            Mapping[str, Settings],
        ]
        | None
    ) = None


REPORTS = Registry("report", "`ambagai results report --experiment`")
REPORTS.register("exp1", "ambagai.reporting.exp1:REPORT")
REPORTS.register("exp2", "ambagai.reporting.exp2:REPORT")
REPORTS.register("exp3", "ambagai.reporting.exp3:REPORT")
# One report for all of them: what a variant changed stands in the settings of its runs.
for _name in (
    "surge13", "surge20", "random_tiers", "deadline_short", "deadline_long",
    "round_noise_low", "round_noise_high",
):  # fmt: skip
    REPORTS.register(f"sensitivity_{_name}", "ambagai.reporting.sensitivity:REPORT")


def _runs_used_again(
    runs_dir: Path,
    sources: Mapping[str, str],
    conditions: Mapping[str, ResolvedConfig],
    seeds: Sequence[int],
) -> list[FinishedRun]:
    """Open the finished runs of other experiments that count here.

    They are in the folder of the same condition and seed there, as the plan found them
    (:func:`ambagai.experiments.planner.list_jobs`).

    Args:
        runs_dir: the folder for all runs.
        sources: for each condition the other experiment, or nothing.
        conditions: the complete config of every condition.
        seeds: the seeds.

    Returns:
        The runs that are there.
    """
    folders = [
        run_folder_path(runs_dir, source, conditions[label], seed)
        for label, source in sources.items()
        if source
        for seed in seeds
    ]
    return [open_run(folder) for folder in folders if folder.is_dir()]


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
        PlanError: when an earlier experiment has not decided a setting yet, or the user gave two
            values for one.
        FinishedRunError: when a finished run is damaged.
    """
    report: Report = REPORTS.get_entry(experiment).resolve()
    overrides = overrides_as_meant(experiment, overrides, config)
    used = load_config(experiment, config, overrides)
    from_before = find_experiment(experiment).settings_from_before(used, root)
    overrides = [*overrides, *as_overrides(from_before)]
    settled = load_config(experiment, config, overrides)

    def complete(conditions: Mapping[str, Settings]) -> dict[str, ResolvedConfig]:
        """Turn the settings of some conditions into complete configs."""
        return {
            label: load_config(experiment, config, [*overrides, *as_overrides(settings)])
            for label, settings in conditions.items()
        }

    conditions = complete(report.conditions(settled))
    runs_dir = root / used.log.dir
    sources = {label: report.used_again(settled, label) for label in conditions}
    again = _runs_used_again(runs_dir, sources, conditions, used.exp.seeds)
    counted = {(run.config_hash, run.seed) for run in again}
    # The plan takes the other experiment's run when both have one, so the report does too.
    own = [
        run
        for run in find_runs(runs_dir / experiment)
        if (run.config_hash, run.seed) not in counted
    ]
    runs = [*own, *again]
    while report.further:
        found = report.further(settled, conditions, runs)
        new = {label: settings for label, settings in found.items() if label not in conditions}
        if not new:
            break
        conditions |= complete(new)
    return ReportInput(
        own=load_config(experiment),
        config=used,
        conditions=conditions,
        runs=runs,
        from_before=from_before,
        results=root / RESULTS_FOLDER,
    )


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
