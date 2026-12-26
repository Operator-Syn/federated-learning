"""Say what is in a run's final folder: nothing, a finished run, or something that cannot be used.

A run folder gets its final name only when it is complete (:mod:`ambagai.logging.run_folder`). It
can still be unusable later: a file can be lost while copying, the data can be built again from
other workbooks, or the run went on without a station that kept failing. A plan looks at every
folder with :func:`inspect_run` before it counts a run as done.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from itertools import count
from pathlib import Path
from typing import Any

import pandas as pd

from ambagai.experiments.planner import Job
from ambagai.logging.events import log_event
from ambagai.logging.provenance import PROVENANCE_FILE
from ambagai.logging.run_folder import missing_files
from ambagai.logging.runlog import ROUNDS_FILE, round_files
from ambagai.logging.summary import SUMMARY_FILE

_LOG = logging.getLogger(__name__)


class RunState(StrEnum):
    """What a plan can find in a run's final folder."""

    missing = "missing"
    finished = "finished"
    # Files are gone, cut off or contradict each other.
    damaged = "damaged"
    # The run went on without a station that failed twice (plan chapter 09).
    skipped_station = "skipped_station"
    # A complete run, but on prepared data that is not the data of today.
    other_data = "other_data"


# A plan runs these again; the old folder is kept beside the new one.
TO_REPEAT = (RunState.damaged, RunState.skipped_station)


@dataclass(frozen=True)
class RunVerdict:
    """What was found, and why.

    Attributes:
        state: the state.
        reason: the cause in a few words; empty for a finished or a missing run.
    """

    state: RunState
    reason: str = ""


def read_summary(folder: Path) -> dict[str, Any]:
    """Read a run's ``summary.json``.

    Args:
        folder: the run folder.

    Returns:
        Its fields.
    """
    return json.loads((folder / SUMMARY_FILE).read_text(encoding="utf-8"))


def read_provenance(folder: Path) -> dict[str, Any]:
    """Read a run's ``provenance.json``.

    Args:
        folder: the run folder.

    Returns:
        Its fields.
    """
    return json.loads((folder / PROVENANCE_FILE).read_text(encoding="utf-8"))


def _is_empty(folder: Path) -> bool:
    """Whether there is nothing at a path, or a folder with nothing in it."""
    return not folder.exists() or (folder.is_dir() and not any(folder.iterdir()))


def _contradiction(job: Job, summary: Mapping[str, Any]) -> str:
    """Compare a run's own files with each other and with the job.

    Args:
        job: what the folder should hold.
        summary: its ``summary.json``.

    Returns:
        The first thing that does not fit, or nothing.
    """
    expected = {
        "config_hash": job.config.config_hash(),
        "seed": job.seed,
        "T": job.config.fl.T,
    }
    for name, value in expected.items():
        if summary[name] != value:
            return f"{name} in {SUMMARY_FILE} is {summary[name]}, expected {value}"
    # Read completely, because a table that is cut off or changed fails only while it is read.
    tables = {
        name: pd.read_parquet(job.folder / name) for name in round_files(job.config.log.round_level)
    }
    rounds = tables[ROUNDS_FILE]
    if rounds["round"].tolist() != list(range(1, job.config.fl.T + 1)):
        return f"{ROUNDS_FILE} does not hold rounds 1 to {job.config.fl.T}"
    if rounds["val_ba"].iloc[-1] != summary["overall_val_ba_final"]:
        return f"the last score in {ROUNDS_FILE} is not the final score in {SUMMARY_FILE}"
    return ""


def _find_damage(job: Job) -> str:
    """Look for missing, unreadable and contradicting files.

    Args:
        job: what the folder should hold.

    Returns:
        The damage in a few words, or nothing.
    """
    if not job.folder.is_dir():
        return "a file has the name of the run folder"
    missing = missing_files(job.folder, job.config)
    if missing:
        return f"missing or empty: {', '.join(missing)}"
    try:
        read_provenance(job.folder)
        return _contradiction(job, read_summary(job.folder))
    # Whatever a damaged file makes its reader raise. The folder is kept, so nothing is lost.
    except Exception as error:  # noqa: BLE001
        return f"cannot be read ({type(error).__name__})"


def inspect_run(job: Job, data_hashes: Mapping[str, str]) -> RunVerdict:
    """Say whether a run is finished and can be used.

    Args:
        job: the run.
        data_hashes: the hashes of the prepared data it should have read, from
            :func:`ambagai.logging.provenance.manifest_hashes`.

    Returns:
        The state of its folder. Nothing is changed.
    """
    if _is_empty(job.folder):
        return RunVerdict(RunState.missing)
    damage = _find_damage(job)
    if damage:
        return RunVerdict(RunState.damaged, damage)
    if read_provenance(job.folder)["data_manifests"] != dict(data_hashes):
        return RunVerdict(RunState.other_data, "it read another build of the prepared data")
    skipped = read_summary(job.folder)["n_skipped_trainings"]
    if skipped:
        return RunVerdict(
            RunState.skipped_station, f"{skipped} trainings were skipped after two failed tries"
        )
    return RunVerdict(RunState.finished)


def set_aside(job: Job, verdict: RunVerdict) -> Path:
    """Move a run that cannot be used out of the way of the next try. Nothing is deleted.

    Args:
        job: the run.
        verdict: why it cannot be used.

    Returns:
        Its new place, ``<state>_seed_<k>_<number>`` beside the final folder.
    """
    places = (
        job.folder.with_name(f"{verdict.state}_{job.folder.name}_{number}") for number in count(1)
    )
    place = next(place for place in places if not place.exists())
    job.folder.rename(place)
    log_event(
        _LOG,
        "run_set_aside",
        f"{job.name} runs again, its folder is now {place.name}: {verdict.reason}",
        level=logging.WARNING,
        condition_id=job.config.condition_id(),
        seed=job.seed,
        state=verdict.state.value,
        reason=verdict.reason,
        kept_in=place.name,
    )
    return place
