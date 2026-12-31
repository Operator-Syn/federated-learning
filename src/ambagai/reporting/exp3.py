"""The report of Experiment 3: the adapted mechanism against the baseline (RQ5).

Four tables and the figures F-1 to F-3, F-5 and F-6. Like every report it reads finished runs only,
so it can be made again at any time. ``ambagai exp exp3`` ends with it.

A comparison with a mechanism, K or floor that was given by hand is not the one the study needs. It
goes into a folder of its own, ``trial/<mechanism>_K<K>_rho<rho>``, so that trials of several
methods stand beside each other and none is taken for the result.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

from matplotlib.figure import Figure

from ambagai.config.schema import AdaptedConfig, ResolvedConfig
from ambagai.experiments.adapted_setup import AdaptedSetup, setup_of
from ambagai.experiments.catalog import find_experiment
from ambagai.experiments.exp3 import (
    BASELINE,
    baseline_source,
    compared_conditions,
    condition_label,
)
from ambagai.logging.events import log_event
from ambagai.reporting.catalog import Report, ReportInput
from ambagai.reporting.compared_figures import (
    draw_both_curves,
    draw_both_rates,
    draw_both_station_scores,
)
from ambagai.reporting.exp1 import ABOUT_MEANS, ABOUT_TIERS
from ambagai.reporting.exp1_tables import check_fields
from ambagai.reporting.exp3_tables import (
    EXPERIMENT,
    both_tier_rows,
    compare_approaches,
    comparison_rows,
    measure_rows,
    sweep_sentence,
    verdict_rows,
    verdicts,
    why_not_compared,
)
from ambagai.reporting.figures import thesis_style, write_figure
from ambagai.reporting.interval_cells import Row, for_csv, for_reader
from ambagai.reporting.looks import approach_name
from ambagai.reporting.paired_table import about_paired
from ambagai.reporting.run_groups import group_runs
from ambagai.reporting.run_pairs import PairedGroup, pair_groups
from ambagai.reporting.sources import warn_of_sources
from ambagai.reporting.sweep_figures import draw_sweep, draw_times
from ambagai.reporting.tables import write_table
from ambagai.reporting.tau_times import TauTimes, find_tau_times
from ambagai.reporting.trial import TRIAL_FOLDER, reasons_for_trial

_LOG = logging.getLogger(__name__)

_ABOUT_DIFFERENCE = (
    "Both approaches had the same first model, stations, speeds and outages under each seed. A "
    "difference is the adapted mechanism minus the baseline."
)
_ABOUT_VERDICT = (
    "The mechanism outperforms the baseline in a scenario when its lowest participation rate is "
    "significantly higher and its test balanced accuracy is not significantly lower. Not "
    "significantly lower is no proof that the accuracy stayed the same: the interval shows how "
    "large a fall is still possible."
)
_ABOUT_FLOOR = (
    "The floor can only pick stations that are online. In S4 a low tier that is online less often "
    "than the floor asks for stays below it, which is reported and is no failure."
)


# --------------------------------------------------------------------------------- what is compared
def _settled(config: ResolvedConfig) -> AdaptedSetup:
    """Read the setup from a config in which nothing is left open."""
    return setup_of(config.exp3.adapted, config.exp3.adapted)


def _setup(data: ReportInput) -> AdaptedSetup:
    """Say what the baseline is compared with, and which part of it was given by hand."""
    given = data.config.exp3.adapted
    chosen = {key.rpartition(".")[2]: value for key, value in data.from_before.items()}
    complete = AdaptedConfig.model_validate(given.model_dump(exclude_none=True) | chosen)
    return setup_of(given, complete)


def report_conditions(config: ResolvedConfig) -> dict[str, Mapping[str, object]]:
    """List both approaches in every scenario.

    Args:
        config: the experiment's config with the choice of Experiment 2.

    Returns:
        For each condition's short name the settings that make it.
    """
    conditions = compared_conditions(config.exp3.scenarios, _settled(config))
    return {condition.label: condition.settings for condition in conditions}


def used_again(config: ResolvedConfig, label: str) -> str:
    """Name the experiment whose finished runs count for a condition: the baseline's, at most."""
    baselines = {condition_label(scenario, BASELINE) for scenario in config.exp3.scenarios}
    return baseline_source(_settled(config)) if label in baselines else ""


def _about_setup(setup: AdaptedSetup) -> str:
    """Tell a reader what is compared and who decided it."""
    return (
        f"Adapted mechanism: {approach_name(setup.mechanism)} with K = {setup.K} and a "
        f"participation floor of {setup.rho:g} ({setup.origin}). The baseline selects "
        f"{setup.K} stations per round too."
    )


# --------------------------------------------------------------------------------------- the tables
def _waiting(missing: Sequence[str]) -> list[Row]:
    """Say in a table's place what it waits for, so that an older table is never taken for it."""
    log_event(
        _LOG,
        "approaches_not_compared",
        f"no paired comparison: {'; '.join(missing)}",
        level=logging.WARNING,
        reasons=list(missing),
    )
    return [{"Not compared yet": reason} for reason in missing]


def _compared_rows(
    pairs: Sequence[PairedGroup], config: ResolvedConfig, tau: TauTimes
) -> tuple[list[Row], list[Row], list[str]]:
    """Build T-exp3 and T-exp3-verdict, or say in their place what is missing.

    Args:
        pairs: both approaches in each scenario.
        config: the experiment's config.
        tau: when each run reached tau.

    Returns:
        The rows of both tables and the notes about the tests.
    """
    missing = why_not_compared(pairs, config, tau)
    if missing:
        rows = _waiting(missing)
        return rows, rows, []
    results = compare_approaches(pairs, config, tau)
    judged = verdicts(results, config)
    verdict = verdict_rows(results, judged) or [
        {"Not judged": "stats.tested leaves out a measure of the outperform rule"}
    ]
    notes = [*about_paired(results, config.stats), *filter(None, [sweep_sentence(judged)])]
    return comparison_rows(pairs, results, judged, tau, config.stats.ci), verdict, notes


def _about_tau(tau: TauTimes) -> str:
    """Say what the time to tau is an average of, or why there is none."""
    if tau.tau is None:
        return f"The time to tau is left open: {tau.why_open}."
    return (
        f"tau is {tau.tau.tau:.3f}, from the baseline's S0 runs of Experiment 1. The time to tau "
        "is the mean over the runs that reached it, so read it with the number of those runs in "
        "T-exp3-measures."
    )


def _write_tables(
    folder: Path,
    pairs: Sequence[PairedGroup],
    config: ResolvedConfig,
    tau: TauTimes,
    about: Sequence[str],
    why_trial: Sequence[str],
) -> list[Path]:
    """Write the four tables.

    Args:
        folder: where they go.
        pairs: both approaches in each scenario.
        config: the experiment's config.
        tau: when each run reached tau.
        about: what every table says about the comparison and its runs.
        why_trial: why the numbers are not results.

    Returns:
        Their Markdown files.
    """
    runs = [run for pair in pairs for run in pair.runs]
    about_tau = _about_tau(tau)
    compared, verdict, about_tests = _compared_rows(pairs, config, tau)

    def table(name: str, rows: Sequence[Row], title: str, *notes: str) -> Path:
        """Write one table with the notes that all of them have."""
        return write_table(
            folder,
            name,
            for_csv(rows),
            f"{name}: {title}",
            runs,
            why_trial,
            [about[0], *notes, *about[1:]],
            shown=for_reader(rows),
        )

    return [
        table(
            "T-exp3-verdict",
            verdict,
            "does the mechanism outperform the baseline",
            _ABOUT_DIFFERENCE,
            _ABOUT_VERDICT,
            *about_tests,
        ),
        table(
            "T-exp3",
            compared,
            "the adapted mechanism beside the baseline",
            _ABOUT_DIFFERENCE,
            *about_tests,
            about_tau,
        ),
        table(
            "T-exp3-measures",
            measure_rows(pairs, config, tau),
            "every measure of both approaches",
            ABOUT_MEANS,
            _ABOUT_FLOOR,
            about_tau,
        ),
        table(
            "T-exp3-tiers",
            both_tier_rows(pairs, config.stats.ci),
            "how well each tier is predicted",
            ABOUT_MEANS,
            ABOUT_TIERS,
        ),
    ]


# -------------------------------------------------------------------------------------- the figures
def _figures(
    pairs: Sequence[PairedGroup], config: ResolvedConfig, tau: TauTimes
) -> dict[str, tuple[Figure | None, str]]:
    """Draw every figure.

    Args:
        pairs: both approaches in each scenario.
        config: the experiment's config.
        tau: when each run reached tau.

    Returns:
        For each name the figure, None where the runs have nothing for it, and what it shows.
    """
    target, method = config.exp2.participation_target, config.stats.ci
    return {
        "F-1": (
            draw_both_curves(pairs, method),
            "Validation balanced accuracy per round, mean over seeds with 95% interval",
        ),
        "F-2": (
            draw_both_rates(pairs, target),
            "Participation rate per station, mean over seeds, by tier",
        ),
        "F-3": (
            draw_both_station_scores(pairs),
            "Test balanced accuracy per station, mean over seeds, by tier",
        ),
        "F-5": (
            draw_sweep(pairs, target, method),
            "S4: participation and balanced accuracy by how often the low tier is online",
        ),
        "F-6": (draw_times(pairs, tau, method), "Time to tau and round duration per scenario"),
    }


def _write_figures(
    folder: Path,
    pairs: Sequence[PairedGroup],
    config: ResolvedConfig,
    tau: TauTimes,
    setup: AdaptedSetup,
    why_trial: Sequence[str],
) -> list[Path]:
    """Write the figures. One that the runs have nothing for is removed, not left from before.

    Args:
        folder: where they go.
        pairs: both approaches in each scenario.
        config: the experiment's config.
        tau: when each run reached tau.
        setup: what the baseline is compared with.
        why_trial: why they show no results.

    Returns:
        Their PNG files.
    """
    runs, written = [run for pair in pairs for run in pair.runs], []
    with thesis_style():
        for name, (figure, shows) in _figures(pairs, config, tau).items():
            title = f"{shows}; {setup.name} against the baseline ({setup.origin})"
            if figure is None:
                _leave_out(folder, name)
            else:
                written.append(write_figure(folder, name, figure, title, runs, why_trial))
    return written


def _leave_out(folder: Path, name: str) -> None:
    """Remove the files of a figure that these runs cannot fill, and log it."""
    for suffix in ("png", "pdf", "meta.json"):
        (folder / f"{name}.{suffix}").unlink(missing_ok=True)
    log_event(_LOG, "figure_left_out", f"no {name}: no run of S4", name_of_figure=name)


def write(folder: Path, data: ReportInput) -> list[Path]:
    """Write every table and figure of Experiment 3.

    Args:
        folder: the experiment's result folder, ``results/exp3``.
        data: the settings and the finished runs.

    Returns:
        The files to look at: four tables and up to five pictures.

    Raises:
        GroupError: when no run fits, or two runs of a pair did not meet the same conditions.
        FinishedRunError: when a run lacks a value that is needed.
        PairError: when the runs of a comparison cannot be paired.
    """
    config, setup = data.config, _setup(data)
    groups = group_runs(data.conditions, config.exp.seeds, data.runs)
    check_fields(groups)
    why_trial = [
        *reasons_for_trial(data.own, config, list(data.conditions), groups),
        *find_experiment(EXPERIMENT).why_trial(config),
        *data.not_passed,
    ]
    scenarios = config.exp3.scenarios
    names = [
        (condition_label(one, BASELINE), condition_label(one, setup.mechanism)) for one in scenarios
    ]
    pairs = pair_groups(scenarios, names, groups)
    runs = [run for pair in pairs for run in pair.runs]
    tau = find_tau_times(data.results, pairs[0].baseline.runs[0].config, runs)
    about = [
        _about_setup(setup),
        f"All runs were made with the `{config.engine.name}` engine.",
        *warn_of_sources(runs),
    ]
    place = folder / TRIAL_FOLDER / setup.name if why_trial else folder
    return [
        *_write_tables(place / "tables", pairs, config, tau, about, why_trial),
        *_write_figures(place / "figures", pairs, config, tau, setup, why_trial),
    ]


REPORT = Report(conditions=report_conditions, write=write, used_again=used_again)
