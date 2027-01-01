"""Read every file of a finished run and compare them with each other.

A file can be cut off or lost while a run folder is copied, or come from another run. Its numbers
would then look like any others. So a plan reads all files of a run before it counts the run as
done: each has one check here, which returns what is wrong in a few words, or nothing. Most things
stand in two files, which is how a file of another run is noticed.

Not compared, only read: ``mechanism_state.parquet`` and the two log files.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ambagai.availability.files import AVAILABILITY_FILE, TIERS_FILE
from ambagai.config.loader import (
    RESOLVED_FILENAME,
    ConfigError,
    load_resolved_config,
    stored_config_hash,
)
from ambagai.config.schema import ResolvedConfig
from ambagai.experiments.planner import Job
from ambagai.logging.final_model import FINAL_MODEL_FILE, read_final_model
from ambagai.logging.log_files import EVENTS_FILE, LOG_FILE
from ambagai.logging.provenance import PROVENANCE_FILE
from ambagai.logging.run_folder import expected_files, missing_files
from ambagai.logging.runlog import (
    ROUNDS_FILE,
    STATION_ROUNDS_FILE,
    TRAINING_FAILURES_FILE,
)
from ambagai.logging.summary import SUMMARY_FILE
from ambagai.models.params import params_hash
from ambagai.timing.round_noise_files import ROUND_NOISE_FILE, ROUND_TIMES_FILE
from ambagai.timing.timing_file import TIMING_FILENAME


def read_json_file(path: Path) -> dict[str, Any]:
    """Read one of a run's JSON files."""
    return json.loads(path.read_text(encoding="utf-8"))


class RunFiles:
    """The files of one run that others are compared with, each read once.

    Attributes:
        job: what the folder should hold.
        folder: the run folder.
    """

    def __init__(self, job: Job) -> None:
        """Read nothing yet.

        Args:
            job: what the folder should hold.
        """
        self.job, self.folder = job, job.folder

    @cached_property
    def summary(self) -> dict[str, Any]:
        """The fields of ``summary.json``."""
        return read_json_file(self.folder / SUMMARY_FILE)

    @cached_property
    def rounds(self) -> pd.DataFrame:
        """All of ``rounds.parquet``. A table that is cut off fails only while it is read."""
        return pd.read_parquet(self.folder / ROUNDS_FILE)


# ----------------------------------------------------------------------------- one check per file
def _first_difference(found: Mapping[str, Any], expected: Mapping[str, object]) -> str:
    """Name the first field that is not as expected, or nothing."""
    for name, value in expected.items():
        if found[name] != value:
            return f"{name} is {found[name]}, expected {value}"
    return ""


def _check_summary(run: RunFiles) -> str:
    """Compare the summary with the job, and look for the measures that its experiment needs."""
    config = run.job.config
    expected = {"config_hash": config.config_hash(), "seed": run.job.seed, "T": config.fl.T}
    lacking = [name for name in run.job.measures if run.summary.get(name) is None]
    without = f"it has no value for {', '.join(lacking)}" if lacking else ""
    return _first_difference(run.summary, expected) or without


def _check_provenance(run: RunFiles) -> str:
    """Compare the provenance record with the summary."""
    same = {name: run.summary[name] for name in ("config_hash", "seed")}
    return _first_difference(read_json_file(run.folder / PROVENANCE_FILE), same)


def _check_settings(run: RunFiles) -> str:
    """Work out the hash of the saved settings again."""
    found = stored_config_hash(run.folder / RESOLVED_FILENAME)
    return "" if found == run.summary["config_hash"] else "its settings have another config hash"


def _check_rounds(run: RunFiles) -> str:
    """Look for every round, and compare the last score with the summary's."""
    if run.rounds["round"].tolist() != list(range(1, run.summary["T"] + 1)):
        return f"it does not hold rounds 1 to {run.summary['T']}"
    if run.rounds["val_ba"].iloc[-1] != run.summary["overall_val_ba_final"]:
        return f"its last score is not the final score in {SUMMARY_FILE}"
    return ""


def _check_station_rounds(run: RunFiles) -> str:
    """Compare who returned in each round with ``rounds.parquet``."""
    table = pd.read_parquet(run.folder / STATION_ROUNDS_FILE)
    answered = table[table["returned"]]
    returned = {
        number: sorted(rows["station"].tolist()) for number, rows in answered.groupby("round")
    }
    listed = zip(run.rounds["round"], run.rounds["returned"], strict=True)
    same = all(returned.get(number, []) == sorted(stations) for number, stations in listed)
    return "" if same else f"other stations returned than in {ROUNDS_FILE}"


def _check_failures(run: RunFiles) -> str:
    """Compare the number of failed tries with the summary's."""
    found = len(pd.read_parquet(run.folder / TRAINING_FAILURES_FILE))
    expected = run.summary["n_failed_attempts"]
    return "" if found == expected else f"it lists {found} failed tries, expected {expected}"


def _check_availability(run: RunFiles) -> str:
    """Compare who was online in each round with ``rounds.parquet``."""
    online = np.load(run.folder / AVAILABILITY_FILE, allow_pickle=False)
    listed = run.rounds["available_all"]
    same = len(online) == len(listed) and all(
        np.flatnonzero(row).tolist() == sorted(stations)
        for row, stations in zip(online, listed, strict=True)
    )
    return "" if same else f"other stations were online than in {ROUNDS_FILE}"


def _check_tiers(run: RunFiles) -> str:
    """Compare the scenario and the number of stations with the job."""
    record, config = read_json_file(run.folder / TIERS_FILE), run.job.config
    expected = {"scenario": config.availability.scenario, "stations": config.fl.n_clients}
    return _first_difference(record | {"stations": len(record["stations"])}, expected)


def _check_timing(run: RunFiles) -> str:
    """Compare the deadline and the number of slow stations with the summary."""
    same = {name: run.summary[name] for name in ("D", "n_stations_d_gt_D")}
    return _first_difference(read_json_file(run.folder / TIMING_FILENAME), same)


def _check_model(run: RunFiles) -> str:
    """Work out the hash of the final model again."""
    found = params_hash([values.numpy() for values in read_final_model(run.folder).values()])
    return "" if found == run.summary["final_model_hash"] else "it is not the model of this run"


def _check_text(name: str) -> Callable[[RunFiles], str]:
    """Make the check of a log file: its last line has to be whole.

    What the lines say depends on ``log.level``, so nothing is compared. Whether the file may be
    empty is decided before, with the missing files.
    """

    def check(run: RunFiles) -> str:
        content = (run.folder / name).read_bytes()
        whole = not content or content.endswith(b"\n")
        return "" if whole else "it ends in the middle of a line"

    return check


def _check_readable(name: str) -> Callable[[RunFiles], str]:
    """Make the check of a file that has no second place to compare it with: read all of it."""
    readers: dict[str, Callable[[Path], object]] = {
        ".parquet": pd.read_parquet,
        ".json": read_json_file,
        ".npy": lambda path: np.load(path, allow_pickle=False),
    }

    def check(run: RunFiles) -> str:
        readers[Path(name).suffix](run.folder / name)
        return ""

    return check


# The summary comes first, because the others are compared with it.
_CHECKS: dict[str, Callable[[RunFiles], str]] = {
    SUMMARY_FILE: _check_summary,
    ROUNDS_FILE: _check_rounds,
    PROVENANCE_FILE: _check_provenance,
    RESOLVED_FILENAME: _check_settings,
    STATION_ROUNDS_FILE: _check_station_rounds,
    TRAINING_FAILURES_FILE: _check_failures,
    AVAILABILITY_FILE: _check_availability,
    TIERS_FILE: _check_tiers,
    TIMING_FILENAME: _check_timing,
    ROUND_TIMES_FILE: _check_readable(ROUND_TIMES_FILE),
    ROUND_NOISE_FILE: _check_readable(ROUND_NOISE_FILE),
    FINAL_MODEL_FILE: _check_model,
    LOG_FILE: _check_text(LOG_FILE),
    EVENTS_FILE: _check_text(EVENTS_FILE),
}


# --------------------------------------------------------------------------------- the whole folder
def _problem_with(name: str, run: RunFiles) -> str:
    """Check one file.

    Args:
        name: the file.
        run: the run's files.

    Returns:
        What is wrong, starting with the file's name, or nothing.
    """
    check = _CHECKS.get(name, _check_readable(name))
    try:
        problem = check(run)
    # Whatever a damaged file makes its reader raise. The folder is kept, so nothing is lost.
    except Exception as error:  # noqa: BLE001
        return f"{name} cannot be read ({type(error).__name__})"
    return f"{name}: {problem}" if problem else ""


def _with_own_log_level(job: Job) -> ResolvedConfig:
    """Return the job's config with the ``log.level`` that the run itself had.

    The level is not part of a run's id, so a finished run can have another one than the plan. It
    says whether an empty log is as it should be.

    Args:
        job: the run.

    Returns:
        The config. When the run's settings cannot be read it is the job's own, and their check
        names the damage.
    """
    try:
        level = load_resolved_config(job.folder / RESOLVED_FILENAME).log.level
    except ConfigError:
        return job.config
    return job.config.model_copy(update={"log": job.config.log.model_copy(update={"level": level})})


def find_damage(job: Job) -> str:
    """Look for missing, unreadable and contradicting files in a run folder.

    Args:
        job: what the folder should hold.

    Returns:
        The first damage in a few words, with the name of the file, or nothing.
    """
    if not job.folder.is_dir():
        return "a file has the name of the run folder"
    missing = missing_files(job.folder, _with_own_log_level(job))
    if missing:
        return f"missing or empty: {', '.join(missing)}"
    run, expected = RunFiles(job), expected_files(job.config)
    in_order = sorted(expected, key=lambda name: [*_CHECKS, name].index(name))
    return next(filter(None, (_problem_with(name, run) for name in in_order)), "")
