"""Keep the summaries of every run behind the results (M9, T-M9-01): ``ambagai results archive``.

Which runs count is not decided here: they are the ones that the ``.meta.json`` files in
``results/`` name. For each experiment that made some of them there is one archive with three small
files per run, and one committed list (:mod:`ambagai.trace.run_lists`)::

    runs/exp1/<condition>/seed_0/summary.json           its measures, except the time to threshold
    runs/exp1/<condition>/seed_0/config.resolved.yaml   its settings
    runs/exp1/<condition>/seed_0/provenance.json        its code, packages and data

A run that two experiments have is in the archive and the list of both. The time to threshold needs
tau and the single rounds, which stay in the run folders with the models; the raw data is not among
them either. The same runs give
the same archive on one computer, because no time and no owner goes in.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ambagai.config.loader import RESOLVED_FILENAME
from ambagai.logging.provenance import PROVENANCE_FILE, code_version
from ambagai.logging.summary import SUMMARY_FILE
from ambagai.trace import events
from ambagai.trace.outputs import NamedRun, Output, find_outputs
from ambagai.trace.run_index import RunIndex, Traced
from ambagai.trace.run_lists import ListedRun, RunList, lists_folder, read_lists, write_list

ARCHIVED = (SUMMARY_FILE, RESOLVED_FILENAME, PROVENANCE_FILE)
# The oldest time that a zip file can hold. The real one is in the run's own files.
_NO_TIME = (1980, 1, 1, 0, 0, 0)
_READABLE = 0o644 << 16
_UNIX = 3


@dataclass(frozen=True)
class Archived:
    """What became of the runs of one experiment.

    Attributes:
        experiment: whose run folder they lie in.
        runs: how many runs are in the archive.
        files: the archive and its list; none when the one from before was left.
        left: why the archive from before was left as it is; empty when a new one was written.
    """

    experiment: str
    runs: int
    files: list[Path] = field(default_factory=list)
    left: str = ""


@dataclass(frozen=True)
class ArchiveResult:
    """What ``ambagai results archive`` did.

    Attributes:
        archived: every experiment with runs behind the results.
        lost: the runs that the results name and nobody has, or has as another run.
        outputs: how many tables, figures and other files were read.
    """

    archived: list[Archived]
    lost: list[Traced]
    outputs: int


def named_runs(outputs: Sequence[Output]) -> list[NamedRun]:
    """List every run that some outputs name, each once.

    Args:
        outputs: the outputs.

    Returns:
        The runs, by condition and seed.
    """
    runs = dict.fromkeys(run for one in outputs for run in one.runs)
    return sorted(runs, key=lambda run: (run.name, run.config_hash, run.final_model_hash))


# ------------------------------------------------------------------------------- writing one file
def _packed(name: str) -> zipfile.ZipInfo:
    """Describe a file in the archive without its time and owner."""
    info = zipfile.ZipInfo(name, _NO_TIME)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = _UNIX
    info.external_attr = _READABLE
    return info


def _write_archive(path: Path, folders: Sequence[Path], runs: Path) -> None:
    """Pack the three files of every run, completely or not at all.

    Args:
        path: the archive.
        folders: the run folders.
        runs: the folder of all runs, whose name the paths in the archive begin with.
    """
    temporary = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(temporary, "w") as archive:
        for folder in folders:
            for name in ARCHIVED:
                inside = (Path(runs.name) / folder.relative_to(runs) / name).as_posix()
                archive.writestr(_packed(inside), (folder / name).read_bytes())
    temporary.replace(path)


def sha256_of_file(path: Path) -> str:
    """Return the SHA-256 of a file.

    Args:
        path: the file.

    Returns:
        The hash as hexadecimal text.
    """
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _listed(folder: Path) -> ListedRun:
    """Describe one run folder for the list."""
    summary = json.loads((folder / SUMMARY_FILE).read_text(encoding="utf-8"))
    provenance = json.loads((folder / PROVENANCE_FILE).read_text(encoding="utf-8"))
    return ListedRun(
        condition_id=summary["condition_id"],
        seed=summary["seed"],
        config_hash=summary["config_hash"],
        final_model_hash=summary["final_model_hash"],
        commit=str(provenance["git"]["commit"]),
        summary_sha256=sha256_of_file(folder / SUMMARY_FILE),
    )


def _archive_one(experiment: str, folders: Sequence[Path], runs: Path, place: Path) -> Archived:
    """Write the archive and the list of one experiment.

    Args:
        experiment: whose run folder the runs lie in.
        folders: the run folders.
        runs: the folder of all runs.
        place: where both files go.

    Returns:
        What was written.
    """
    place.mkdir(parents=True, exist_ok=True)
    archive = place / f"{experiment}.zip"
    _write_archive(archive, folders, runs)
    listed = RunList(place, experiment, [_listed(one) for one in folders], sha256_of_file(archive))
    about = {
        "archive_bytes": archive.stat().st_size,
        "files_of_a_run": list(ARCHIVED),
        "code": code_version(Path(__file__).resolve()),
    }
    return Archived(experiment, len(folders), [archive, write_list(listed, about)])


# --------------------------------------------------------------------------- which ones are written
def _by_experiment(traced: Sequence[Traced]) -> dict[str, list[Path]]:
    """Group the run folders that are here by the experiment they lie in.

    Args:
        traced: every named run. One that two experiments have is in the group of both.

    Returns:
        Experiment to run folders.
    """
    groups: dict[str, list[Path]] = {}
    for folder in (folder for one in traced for folder in one.folders):
        groups.setdefault(folder.parents[1].name, []).append(folder)
    return {name: sorted(set(folders)) for name, folders in sorted(groups.items())}


def _only_listed(lists: Sequence[RunList], traced: Sequence[Traced]) -> dict[str, int]:
    """Count for each list the named runs whose folder its experiment does not have here.

    A folder of the same run in another experiment does not count, because the archive of this
    experiment would be written without the run.

    Args:
        lists: the lists from before.
        traced: every named run.

    Returns:
        Experiment to number, for those with at least one.
    """
    known = {one.run.name for one in traced if one.is_found}
    here = {(folder.parents[1].name, one.run.name) for one in traced for folder in one.folders}
    counts = {
        one.experiment: sum(
            run.name in known and (one.experiment, run.name) not in here for run in one.runs
        )
        for one in lists
    }
    return {name: count for name, count in counts.items() if count}


def _left(experiment: str, lists: Sequence[RunList], count: int) -> Archived:
    """Say that an archive from before stays, because a new one would lose runs."""
    [before] = [one for one in lists if one.experiment == experiment]
    why = f"{count} of its {len(before.runs)} runs are not on this computer"
    return Archived(experiment, len(before.runs), left=why)


def archive_runs(root: Path, results: Path, trials: bool = False) -> ArchiveResult:
    """Keep the summaries of every run that the results name.

    Args:
        root: the repository root, where ``runs/`` is.
        results: the folder ``results/``.
        trials: for a small version: read the outputs of trials, and keep their runs apart.

    Returns:
        What was written, what was left, and which runs nobody has.

    Raises:
        RunListError: when a list from before cannot be read.
    """
    runs = root / "runs"
    outputs = [one for one in find_outputs(results, trials) if one.is_trial == trials]
    place = lists_folder(results, trials)
    lists = read_lists(place)
    index = RunIndex(runs, lists)
    traced = [index.find(run) for run in named_runs(outputs)]
    elsewhere = _only_listed(lists, traced)
    archived = [
        _archive_one(name, folders, runs, place)
        for name, folders in _by_experiment(traced).items()
        if name not in elsewhere
    ]
    archived += [_left(name, lists, count) for name, count in elsewhere.items()]
    lost = [one for one in traced if not one.is_found]
    result = ArchiveResult(sorted(archived, key=lambda one: one.experiment), lost, len(outputs))
    events.log_archived(result)
    return result
