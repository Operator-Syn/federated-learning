"""The committed list of archived runs, one file per experiment (M9, T-M9-01).

The run folders stay on the computer that made them, and their summaries go into one archive per
experiment, which is not in the repository either. What is in the repository is the list: every run
with the hash of its settings, of its model and of its summary, and the hash of the archive. So a
number can be followed to its run from any clone, and nobody can exchange a summary unnoticed.

The list names stations nowhere. The summaries have one value per station, in the order of the
stations, which is why they stay out.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from ambagai.logging.whole_files import write_whole
from ambagai.reporting.origin import META_SUFFIX
from ambagai.reporting.trial import TRIAL_FOLDER
from ambagai.trace.outputs import RunName

# Inside ``results/``.
LISTS_FOLDER = "run-summaries"


class RunListError(ValueError):
    """A list of archived runs cannot be read. The message names it."""


@dataclass(frozen=True)
class ListedRun:
    """One archived run.

    Attributes:
        condition_id: its condition.
        seed: its seed.
        config_hash: the hash of its settings.
        final_model_hash: the hash of its model.
        commit: the code it was made with.
        summary_sha256: the hash of its ``summary.json``.
    """

    condition_id: str
    seed: int
    config_hash: str
    final_model_hash: str
    commit: str
    summary_sha256: str

    @property
    def name(self) -> RunName:
        """Its condition and seed."""
        return RunName(self.condition_id, self.seed)


@dataclass(frozen=True)
class RunList:
    """The archived runs of one experiment.

    Attributes:
        folder: where the list and the archive belong.
        experiment: whose run folder they lie in.
        runs: the runs.
        archive_sha256: the hash of the archive.
    """

    folder: Path
    experiment: str
    runs: Sequence[ListedRun]
    archive_sha256: str

    @property
    def archive(self) -> Path:
        """The archive, which need not be on this computer."""
        return self.folder / f"{self.experiment}.zip"


def lists_folder(results: Path, trials: bool = False) -> Path:
    """Return where the lists and the archives are.

    Args:
        results: the folder ``results/``.
        trials: for the archive of a small version, which has a folder of its own.

    Returns:
        The folder.
    """
    folder = results / LISTS_FOLDER
    return folder / TRIAL_FOLDER if trials else folder


def _as_csv(runs: Sequence[ListedRun]) -> str:
    """Write runs as CSV, with the same bytes on every system."""
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer, fieldnames=[one.name for one in fields(ListedRun)], lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(asdict(run) for run in runs)
    return buffer.getvalue()


def write_list(one: RunList, about: Mapping[str, object]) -> Path:
    """Write ``<experiment>.csv`` and ``<experiment>.meta.json`` into the list's folder.

    Args:
        one: the list.
        about: what else the second file says.

    Returns:
        The path of the CSV.
    """
    path = one.folder / f"{one.experiment}.csv"
    write_whole(path, _as_csv(one.runs).encode("utf-8"))
    record = {
        "experiment": one.experiment,
        "runs": len(one.runs),
        "archive": one.archive.name,
        "archive_sha256": one.archive_sha256,
        **about,
    }
    text = json.dumps(record, indent=2, allow_nan=False) + "\n"
    write_whole(path.with_suffix(META_SUFFIX), text.encode("utf-8"))
    return path


def _as_listed(row: Mapping[str, Any]) -> ListedRun:
    """Read one row of the CSV."""
    return ListedRun(**{**row, "seed": int(row["seed"])})


def read_list(path: Path) -> RunList:
    """Read the list of one experiment.

    Args:
        path: its CSV.

    Returns:
        The list.

    Raises:
        RunListError: when one of its two files is missing or damaged, or they do not belong
            together.
    """
    try:
        with path.open(encoding="utf-8", newline="") as file:
            runs = [_as_listed(row) for row in csv.DictReader(file)]
        meta = json.loads(path.with_suffix(META_SUFFIX).read_text(encoding="utf-8"))
        found = RunList(path.parent, path.stem, runs, meta["archive_sha256"])
        expected = meta["runs"]
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise RunListError(
            f"the list of archived runs {path} cannot be read ({error!r})"
        ) from error
    if len(runs) != expected:
        raise RunListError(f"{path} has {len(runs)} runs, and its {META_SUFFIX} says {expected}")
    return found


def read_lists(folder: Path) -> list[RunList]:
    """Read every list of one folder.

    Args:
        folder: where they are, from :func:`lists_folder`.

    Returns:
        The lists, by experiment; none when there is no folder yet.

    Raises:
        RunListError: when one cannot be read.
    """
    return [read_list(path) for path in sorted(folder.glob("*.csv"))]
