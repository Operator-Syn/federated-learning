"""Read finished run folders back, for everything that comes after the runs.

Tuning, the pilot, the validation checks and the result tables all start here, so each of them
reads the same numbers and refuses the same broken folders::

    for run in find_runs(root / "runs/exp1"):
        run.summary["overall_val_ba_final"]    # the score of the final model
        run.rounds(["round", "val_ba"])        # the validation curve

A folder is a finished run only under its final name (:mod:`ambagai.logging.run_folder`). Opening
one checks that its files belong together, also when only a score is read afterwards: a run that was
copied, cut off or changed would give a number like any other. Stations are positions here as
everywhere: the station ids in ``tiers.json`` are not handed on.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import pandas as pd
from pyarrow import ArrowException, parquet

from ambagai.availability.files import TIERS_FILE
from ambagai.config.loader import (
    RESOLVED_FILENAME,
    ConfigError,
    load_resolved_config,
    stored_config_hash,
)
from ambagai.config.schema import ResolvedConfig
from ambagai.logging.events import log_event
from ambagai.logging.provenance import PROVENANCE_FILE
from ambagai.logging.run_folder import UNFINISHED_PREFIX
from ambagai.logging.runlog import ROUNDS_FILE
from ambagai.logging.summary import SummaryError, read_summary

_LOG = logging.getLogger(__name__)

_SEED_FOLDER = re.compile(r"seed_(\d+)")


class FinishedRunError(ValueError):
    """A folder is not a usable finished run. The message names the folder and the problem."""


@dataclass(frozen=True)
class FinishedRun:
    """One finished run.

    Attributes:
        folder: its run folder.
        summary: the fields of ``summary.json``.
    """

    folder: Path
    summary: dict[str, Any]

    @property
    def condition_id(self) -> str:
        """The condition's readable name."""
        return self.summary["condition_id"]

    @property
    def config_hash(self) -> str:
        """The hash of the settings."""
        return self.summary["config_hash"]

    @property
    def seed(self) -> int:
        """The run's seed."""
        return self.summary["seed"]

    @cached_property
    def config(self) -> ResolvedConfig:
        """The run's settings. A setting that is newer than the run has its default value."""
        return load_resolved_config(self.folder / RESOLVED_FILENAME)

    def rounds(self, columns: Sequence[str] | None = None) -> pd.DataFrame:
        """Read ``rounds.parquet``.

        Args:
            columns: the columns to read; None reads all of them.

        Returns:
            One row per round, from 1 to T.

        Raises:
            FinishedRunError: when the table does not have the rounds 1 to T, each once and in
                order. The time to a threshold adds the rounds up from the top.
        """
        path = self.folder / ROUNDS_FILE
        read = None if columns is None else [*dict.fromkeys(["round", *columns])]
        table = pd.read_parquet(path, columns=read)
        if table["round"].tolist() != list(range(1, self.summary["T"] + 1)):
            raise FinishedRunError(f"{path} does not hold the rounds 1 to {self.summary['T']}")
        return table if columns is None else table[list(columns)]

    @cached_property
    def tiers(self) -> list[str]:
        """The tier of every station, by position."""
        text = (self.folder / TIERS_FILE).read_text(encoding="utf-8")
        return [station["tier"] for station in json.loads(text)["stations"]]

    @cached_property
    def provenance(self) -> dict[str, Any]:
        """The fields of ``provenance.json``: the code, the packages and the computer of the run."""
        return json.loads((self.folder / PROVENANCE_FILE).read_text(encoding="utf-8"))

    @property
    def data_hashes(self) -> dict[str, str]:
        """The hashes of the prepared data the run read; equal for two runs on the same data."""
        return self.provenance["data_manifests"]


def _count_rounds(path: Path) -> int:
    """Read from the end of a parquet file how many rows it has, without reading the rows.

    Args:
        path: ``rounds.parquet`` of a run.

    Returns:
        The number of rows.

    Raises:
        FinishedRunError: when the file is missing or cut off.
    """
    try:
        return parquet.read_metadata(path).num_rows
    except (OSError, ArrowException) as error:
        raise FinishedRunError(f"{path} is missing or damaged ({type(error).__name__})") from error


def _check_belongs_together(run: FinishedRun) -> None:
    """Compare a run's summary with its settings and its rounds.

    Args:
        run: the run.

    Raises:
        FinishedRunError: when one of the files is missing, damaged or from another run.
    """
    try:
        settings = stored_config_hash(run.folder / RESOLVED_FILENAME)
    except ConfigError as error:
        raise FinishedRunError(f"{run.folder}: {error}") from error
    if settings != run.config_hash:
        raise FinishedRunError(
            f"{run.folder}: {RESOLVED_FILENAME} does not have the config hash of the summary, so "
            "one of the two was changed after the run"
        )
    n_rounds = _count_rounds(run.folder / ROUNDS_FILE)
    if n_rounds != run.summary["T"]:
        raise FinishedRunError(
            f"{run.folder / ROUNDS_FILE} has {n_rounds} rounds, but the summary says "
            f"{run.summary['T']}"
        )


def open_run(folder: Path) -> FinishedRun:
    """Open one finished run and check that its files belong together.

    Args:
        folder: its run folder.

    Returns:
        The run.

    Raises:
        FinishedRunError: when the folder belongs to a run that was stopped or is still going, or
            its summary, settings and rounds are damaged or do not fit each other.
    """
    if folder.name.startswith(UNFINISHED_PREFIX):
        raise FinishedRunError(f"{folder} is a run that was stopped or is still going")
    try:
        run = FinishedRun(folder, read_summary(folder))
    except SummaryError as error:
        raise FinishedRunError(f"{folder}: {error}") from error
    _check_belongs_together(run)
    return run


def open_in_place(folder: Path) -> FinishedRun:
    """Open a finished run in an experiment's folder, and check that it is its own place.

    Args:
        folder: its run folder, ``<experiment>/<condition_id>/seed_<k>``.

    Returns:
        The run.

    Raises:
        FinishedRunError: when the run cannot be used, or was copied or moved there.
    """
    run = open_run(folder)
    _check_place(run)
    return run


def _check_place(run: FinishedRun) -> None:
    """Check that a run lies in the folder of its own condition and seed.

    Args:
        run: a run in the folder of an experiment.

    Raises:
        FinishedRunError: when it was copied or moved there. A mean would then count one run twice,
            or count it for another condition.
    """
    place = f"{run.folder.parent.name}/{run.folder.name}"
    own = f"{run.condition_id}/seed_{run.seed}"
    if place != own:
        raise FinishedRunError(
            f"{run.folder} holds the run {own}, so it was copied or renamed; remove it or move it "
            "back"
        )


def _seed_of(folder: Path) -> int | None:
    """Return k for a folder named ``seed_<k>`` with something in it, otherwise None."""
    match = _SEED_FOLDER.fullmatch(folder.name)
    return int(match[1]) if match and folder.is_dir() and any(folder.iterdir()) else None


def run_folders(experiment_dir: Path) -> list[Path]:
    """List the folders with a finished run's name, by condition and then by seed.

    Args:
        experiment_dir: the experiment's folder, for example ``runs/exp1``.

    Returns:
        The folders; whether they can be used is not looked at.
    """
    found = [(folder, _seed_of(folder)) for folder in experiment_dir.glob("*/*")]
    places = [(folder.parent.name, seed, folder) for folder, seed in found if seed is not None]
    return [folder for _, _, folder in sorted(places)]


def unfinished_runs(experiment_dir: Path) -> list[str]:
    """Name the runs under an experiment's folder that have no finished folder yet.

    Args:
        experiment_dir: the experiment's folder.

    Returns:
        ``<condition_id>/seed_<k>`` of each.
    """
    folders = experiment_dir.glob(f"*/{UNFINISHED_PREFIX}*")
    return sorted(
        f"{folder.parent.name}/{folder.name.removeprefix(UNFINISHED_PREFIX)}"
        for folder in folders
        if folder.is_dir()
    )


def find_runs(experiment_dir: Path) -> list[FinishedRun]:
    """Open every finished run of an experiment.

    Runs that were stopped or are still going are left out, and the log names them.

    Args:
        experiment_dir: the experiment's folder, for example ``runs/exp1``.

    Returns:
        The runs by condition and then by seed; empty when there is none.

    Raises:
        FinishedRunError: when a folder with a final name cannot be used. It is not left out,
            because a mean over fewer seeds would look like any other mean. The same for a run
            that lies in the folder of another one.
    """
    runs = [open_in_place(folder) for folder in run_folders(experiment_dir)]
    unfinished = unfinished_runs(experiment_dir)
    log_event(
        _LOG,
        "runs_found",
        f"found {len(runs)} finished runs in {experiment_dir.name}"
        + (f"; left out {len(unfinished)} that are not finished" if unfinished else ""),
        level=logging.WARNING if unfinished else logging.INFO,
        finished=[f"{run.condition_id}/seed_{run.seed}" for run in runs],
        unfinished=unfinished,
    )
    return runs


def require_fields(runs: Sequence[FinishedRun], names: Sequence[str]) -> None:
    """Stop when a run has no value for a field that is about to be used.

    A table or figure calls this before it uses a field that every run should have. Otherwise a run
    without the value, most likely from an older version, would show up as an empty cell or drop
    out of a mean without a word.

    Args:
        runs: the runs behind the table or figure.
        names: the fields of ``summary.json`` it needs.

    Raises:
        FinishedRunError: naming every such field and its runs.
    """
    lacking = {
        name: [f"{run.condition_id}/seed_{run.seed}" for run in runs if run.summary[name] is None]
        for name in names
    }
    problems = [f"{name} in {', '.join(who)}" for name, who in lacking.items() if who]
    if problems:
        raise FinishedRunError(
            f"these runs lack a value that is needed here: {'; '.join(problems)}. Do them again "
            "with this version"
        )
