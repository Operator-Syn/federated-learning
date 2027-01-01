"""Gather an experiment's runs into one table, one row per run (T-LOG-04).

``results/<experiment>/runs.parquet`` holds for every run its settings, everything in its
``summary.json``, and codes for the conditions it met. It is there for a look or a calculation that
no report has. The reports themselves read the run folders.

The runs come from the completeness check, so a run that is missing or damaged is named and never
just absent. As long as the check does not pass, or the settings are not the experiment's own, the
table goes into the trial's folder.
"""

from __future__ import annotations

import io
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ambagai.config.changes import flat_settings
from ambagai.experiments.catalog import find_experiment
from ambagai.experiments.completeness import Completeness
from ambagai.experiments.completeness_text import problems
from ambagai.experiments.exp3 import BASELINE
from ambagai.experiments.run_state import Checked, RunState
from ambagai.logging.events import log_event
from ambagai.logging.finished_run import FinishedRun, open_run
from ambagai.logging.shared_conditions import availability_code, first_model_hash, timing_code
from ambagai.logging.summary import METRIC_FIELDS, RUN_FIELDS
from ambagai.logging.whole_files import write_whole
from ambagai.reporting.origin import write_origin
from ambagai.reporting.tau_times import TauTimes, find_tau_times
from ambagai.reporting.trial import TRIAL_FOLDER

_LOG = logging.getLogger(__name__)

NAME = "runs"
# A damaged run has no numbers that can be trusted, so it gets no row.
_READABLE = (RunState.finished, RunState.skipped_station, RunState.other_data)
_FLOOR = "selection.floor.rho"
# In every table, beside the settings that the experiment varies.
_ALWAYS = ("selection.mechanism", "fl.K", _FLOOR, "availability.scenario", "engine.name")
# The curve is in the run folder, and the summary only names its file.
_NOT_A_NUMBER = ("val_ba_curve",)
# One entry for each station that lacks a demand level, so the keys differ from run to run.
_AS_TEXT = ("station_ba_flags",)

Row = dict[str, object]


@dataclass(frozen=True)
class RunTable:
    """The table of an experiment.

    Attributes:
        path: the file.
        rows: how many runs are in it.
        why_trial: why its numbers are not results; empty when they are.
    """

    path: Path
    rows: int
    why_trial: list[str]


# ------------------------------------------------------------------------------------------ one row
def _settings_of(checked: Checked, varied: Sequence[str]) -> Row:
    """Return the settings of a run that a reader needs to tell it from the others."""
    config = checked.job.config
    every = flat_settings(config.to_dict())
    # The baseline has no floor, whatever the settings say.
    row: Row = {key: every.get(key) for key in varied}
    row[_FLOOR] = config.effective_rho
    return row


def _measures_of(summary: Mapping[str, object]) -> Row:
    """Turn a summary into cells: a value per tier becomes one column for each tier."""
    row: Row = {}
    for name in (*RUN_FIELDS, *METRIC_FIELDS):
        value = summary[name]
        if name in _NOT_A_NUMBER:
            continue
        if name in _AS_TEXT:
            row[name] = json.dumps(value, sort_keys=True)
        elif isinstance(value, Mapping):
            row |= {f"{name}.{part}": one for part, one in value.items()}
        else:
            row[name] = value
    return row


def _met_by(run: FinishedRun) -> Row:
    """Return the codes of the conditions a run met. Equal codes in two rows make a pair."""
    return {
        "availability_code": availability_code(run.folder),
        "timing_code": timing_code(run.folder),
        "first_model_hash": first_model_hash(run.folder),
        "data_hash": run.data_hashes.get("clients_stage"),
        "git_commit": run.provenance["git"]["commit"],
        "git_dirty": run.provenance["git"]["dirty"],
    }


def _row(checked: Checked, run: FinishedRun, varied: Sequence[str], tau: TauTimes | None) -> Row:
    """Build the row of one run.

    Args:
        checked: the run with the state of its folder.
        run: the same run, opened.
        varied: the settings to show.
        tau: when each run reached tau, where that is known.

    Returns:
        Column to value.
    """
    row: Row = {
        "experiment": checked.job.experiment,
        "condition": checked.job.condition.label,
        "state": checked.verdict.state.value,
        **_settings_of(checked, varied),
        **_measures_of(run.summary),
        **_met_by(run),
    }
    if tau is not None and tau.tau is not None:
        time = tau.of(run)
        row |= {"tau": tau.tau.tau, "time_to_tau": time.time, "reached_tau": time.reached}
    return row


# ---------------------------------------------------------------------------------------- the table
def _varied_settings(readable: Sequence[Checked]) -> list[str]:
    """List the settings to show: a few always, then those that the conditions change."""
    changed = [key for one in readable for key in one.job.condition.settings]
    return list(dict.fromkeys([*_ALWAYS, *changed]))


def _tau_times(result: Completeness, runs: Mapping[Path, FinishedRun]) -> TauTimes | None:
    """Work out the time to tau where the experiment has the baseline, whose settings tau needs."""
    baselines = [
        job.config
        for job in result.finished
        if job.config.selection.mechanism == BASELINE and job.folder in runs
    ]
    if not baselines:
        return None
    return find_tau_times(result.settled.root / "results", baselines[0], list(runs.values()))


def build_rows(result: Completeness) -> tuple[pd.DataFrame, list[FinishedRun]]:
    """Read every run that can be read.

    Args:
        result: what the completeness check found.

    Returns:
        One row per run in the order of the plan, and the runs.
    """
    readable = [one for one in result.checked if one.verdict.state in _READABLE]
    runs = {one.job.folder: open_run(one.job.folder) for one in readable}
    varied, tau = _varied_settings(readable), _tau_times(result, runs)
    rows = [_row(one, runs[one.job.folder], varied, tau) for one in readable]
    return pd.DataFrame(rows), list(runs.values())


def table_folder(folder: Path, result: Completeness, why_trial: Sequence[str]) -> Path:
    """Say where the table goes, beside the report of the same runs.

    Args:
        folder: the experiment's result folder.
        result: what the completeness check found.
        why_trial: why the numbers are not results.

    Returns:
        The folder itself, or the trial's own.
    """
    if not why_trial:
        return folder
    settled = result.settled
    return folder / TRIAL_FOLDER / find_experiment(settled.name).trial_name(settled.config)


def write_run_table(folder: Path, result: Completeness) -> RunTable | None:
    """Write ``runs.parquet`` with ``runs.meta.json`` beside it, replacing earlier ones.

    Args:
        folder: the experiment's result folder, ``results/<experiment>``.
        result: what the completeness check found.

    Returns:
        The table, or None when there is no run to put into it.
    """
    frame, runs = build_rows(result)
    why_trial = [*result.why_small, *problems(result)]
    if frame.empty:
        log_event(
            _LOG, "run_table_left_out", "no run can be read, so there is no table",
            level=logging.WARNING, why=why_trial,
        )  # fmt: skip
        return None
    # In the table too, because the file can be read without its neighbour.
    frame.insert(0, "is_trial", bool(why_trial))
    place = table_folder(folder, result, why_trial)
    place.mkdir(parents=True, exist_ok=True)
    content = io.BytesIO()
    frame.to_parquet(content, index=False)
    path = place / f"{NAME}.parquet"
    write_whole(path, content.getvalue())
    title = f"Every run of {result.settled.name}, one row each"
    write_origin(place, NAME, title, runs, why_trial)
    log_event(
        _LOG,
        "run_table_written",
        f"wrote {len(frame)} of {len(result.checked)} planned runs to {path.name}",
        level=logging.INFO if len(frame) == len(result.checked) else logging.WARNING,
        rows=len(frame),
        planned=len(result.checked),
        columns=list(frame.columns),
        why_trial=why_trial,
    )
    return RunTable(path, len(frame), why_trial)
