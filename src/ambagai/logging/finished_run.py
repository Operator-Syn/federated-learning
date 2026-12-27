"""Read finished run folders back, for everything that comes after the runs.

Tuning, the pilot, the validation checks and the result tables all start here, so each of them
reads the same numbers and refuses the same broken folders::

    for run in find_runs(root / "runs/exp1"):
        run.summary["overall_val_ba_final"]    # the score of the final model
        run.rounds(["round", "val_ba"])        # the validation curve

A folder is a finished run only under its final name (:mod:`ambagai.logging.run_folder`). Stations
are positions here as everywhere: the station ids in ``tiers.json`` are not handed on.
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

from ambagai.availability.files import TIERS_FILE
from ambagai.config.loader import RESOLVED_FILENAME, load_resolved_config
from ambagai.config.schema import ResolvedConfig
from ambagai.logging.events import log_event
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
        """The run's settings.

        Raises:
            FinishedRunError: when they are not the ones the summary was made with.
        """
        config = load_resolved_config(self.folder / RESOLVED_FILENAME)
        if config.config_hash() != self.config_hash:
            raise FinishedRunError(
                f"{self.folder}: {RESOLVED_FILENAME} does not have the config hash of the summary, "
                "so one of the two was changed after the run or another version wrote it"
            )
        return config

    def rounds(self, columns: Sequence[str] | None = None) -> pd.DataFrame:
        """Read ``rounds.parquet``.

        Args:
            columns: the columns to read; None reads all of them.

        Returns:
            One row per round, from 1 to T.

        Raises:
            FinishedRunError: when the table does not have the T rounds of the summary.
        """
        path = self.folder / ROUNDS_FILE
        table = pd.read_parquet(path, columns=None if columns is None else list(columns))
        if len(table) != self.summary["T"]:
            raise FinishedRunError(
                f"{path} has {len(table)} rounds, but the summary says {self.summary['T']}"
            )
        return table

    @cached_property
    def tiers(self) -> list[str]:
        """The tier of every station, by position."""
        text = (self.folder / TIERS_FILE).read_text(encoding="utf-8")
        return [station["tier"] for station in json.loads(text)["stations"]]


def open_run(folder: Path) -> FinishedRun:
    """Open one finished run.

    Args:
        folder: its run folder.

    Returns:
        The run.

    Raises:
        FinishedRunError: when the folder belongs to a run that was stopped or is still going, or
            its summary cannot be used.
    """
    if folder.name.startswith(UNFINISHED_PREFIX):
        raise FinishedRunError(f"{folder} is a run that was stopped or is still going")
    try:
        return FinishedRun(folder, read_summary(folder))
    except SummaryError as error:
        raise FinishedRunError(f"{folder}: {error}") from error


def _seed_of(folder: Path) -> int | None:
    """Return k for a folder named ``seed_<k>``, otherwise None."""
    match = _SEED_FOLDER.fullmatch(folder.name)
    return int(match[1]) if match and folder.is_dir() else None


def _unfinished(experiment_dir: Path) -> list[str]:
    """Name the runs under an experiment's folder that have no finished folder yet."""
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
            because a mean over fewer seeds would look like any other mean.
    """
    found = [(folder, _seed_of(folder)) for folder in experiment_dir.glob("*/*")]
    places = [(folder.parent.name, seed, folder) for folder, seed in found if seed is not None]
    runs = [open_run(folder) for _, _, folder in sorted(places)]
    unfinished = _unfinished(experiment_dir)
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
