"""Say what is in a run's final folder: nothing, a finished run, or something that cannot be used.

A run folder gets its final name only when it is complete (:mod:`ambagai.logging.run_folder`). It
can still be unusable later: a file can be lost while copying, the data can be built again from
other workbooks, or the run went on without a station that kept failing. A plan looks at every
folder with :func:`inspect_run` before it counts a run as done.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import count
from pathlib import Path
from typing import Any

from ambagai.experiments.planner import Job
from ambagai.experiments.run_files import find_damage
from ambagai.logging.events import log_event
from ambagai.logging.provenance import PROVENANCE_FILE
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


@dataclass(frozen=True)
class Checked:
    """A run with where its data is and what its folder holds.

    Attributes:
        job: the run.
        data_root: the root it reads its prepared data from.
        verdict: the state of its folder.
    """

    job: Job
    data_root: Path
    verdict: RunVerdict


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
    damage = find_damage(job)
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


def inspect_jobs(
    jobs: Sequence[Job], roots: Sequence[Path], hashes: Mapping[Path, Mapping[str, str]]
) -> list[Checked]:
    """Look at the folder of every run. Nothing is changed.

    Args:
        jobs: the runs.
        roots: the root of the prepared data of each.
        hashes: for every such root the hashes of its data.

    Returns:
        What was found, in the same order.
    """
    return [
        Checked(job, root, inspect_run(job, hashes[root]))
        for job, root in zip(jobs, roots, strict=True)
    ]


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
