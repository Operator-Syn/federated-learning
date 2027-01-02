"""Find the run that a table names, in the run folders or in the lists of archived runs."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from ambagai.logging.summary import SUMMARY_FILE
from ambagai.trace.outputs import NamedRun, RunName
from ambagai.trace.run_lists import ListedRun, RunList

_SEED_FOLDER = re.compile(r"seed_(\d+)")


class Whereabouts(StrEnum):
    """Where a named run was found."""

    here = "its folder is here"
    listed = "in the list of archived runs"
    nowhere = "neither its folder nor a list has it"
    another = "another run has its name"


@dataclass(frozen=True)
class Traced:
    """What became of looking for one run.

    Attributes:
        run: the run as the output names it.
        where: where it was found.
        folders: its folders, when it is here. Two experiments can have the same run, and then each
            has a folder of its own.
        differs: what is not the same in another run that has its name. Such a run can be here while
            a list has the right one.
    """

    run: NamedRun
    where: Whereabouts
    folders: Sequence[Path] = ()
    differs: str = ""

    @property
    def is_found(self) -> bool:
        """Whether the run is known, with the settings and the model that the output names."""
        return self.where in (Whereabouts.here, Whereabouts.listed)


def _hash_differences(run: NamedRun, found: Mapping[str, Any]) -> str:
    """Say which hash of a run is not the one that an output names."""
    wanted = {"config_hash": run.config_hash, "final_model_hash": run.final_model_hash}
    wrong = [name for name, value in wanted.items() if value and found.get(name) != value]
    return " and ".join(wrong)


class RunIndex:
    """Every run that is known here."""

    def __init__(self, runs: Path, lists: Sequence[RunList]) -> None:
        """Look once at which runs there are.

        Args:
            runs: the folder of all runs.
            lists: the lists of archived runs.
        """
        self._folders = _finished_folders(runs)
        self._listed = {run.name: run for one in lists for run in one.runs}
        self._looked_up: dict[NamedRun, Traced] = {}

    def find(self, run: NamedRun) -> Traced:
        """Look for a run.

        Args:
            run: the run as an output names it.

        Returns:
            Where it is.
        """
        if run not in self._looked_up:
            self._looked_up[run] = self._find(run)
        return self._looked_up[run]

    def _find(self, run: NamedRun) -> Traced:
        """Look in the run folders first, because they have everything about the run."""
        looked_at = {
            folder: _hash_differences(run, summary_of(folder))
            for folder in self._folders.get(run.name, [])
        }
        if same := [folder for folder, differs in looked_at.items() if not differs]:
            return Traced(run, Whereabouts.here, same)
        differences = [
            f"{differs} of the run in {folder.parents[1].name}"
            for folder, differs in looked_at.items()
        ]
        listed = self._listed.get(run.name)
        if listed is not None:
            differs = _hash_differences(run, _hashes_of(listed))
            if not differs:
                return Traced(run, Whereabouts.listed, differs=", ".join(differences))
            differences.append(f"{differs} in the list of archived runs")
        if differences:
            return Traced(run, Whereabouts.another, differs=", ".join(differences))
        return Traced(run, Whereabouts.nowhere)


def _hashes_of(listed: ListedRun) -> dict[str, str]:
    """Return the two hashes of an archived run under their names."""
    return {"config_hash": listed.config_hash, "final_model_hash": listed.final_model_hash}


def summary_of(folder: Path) -> Mapping[str, Any]:
    """Read a run's summary.

    Args:
        folder: the run folder.

    Returns:
        Its fields. A damaged one has none, so no hash fits it.
    """
    try:
        summary = json.loads((folder / SUMMARY_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return summary if isinstance(summary, dict) else {}


def _finished_folders(runs: Path) -> dict[RunName, list[Path]]:
    """List every finished run by its name; two experiments can have the same one."""
    found: dict[RunName, list[Path]] = {}
    for folder in sorted(runs.glob("*/*/seed_*")):
        seed = _SEED_FOLDER.fullmatch(folder.name)
        if seed and (folder / SUMMARY_FILE).is_file():
            found.setdefault(RunName(folder.parent.name, int(seed[1])), []).append(folder)
    return found
