"""Find every table, figure and handed-on file in ``results/``, with the runs it names.

An *output* is what a reader calls one thing: T-exp1 is three files (``.csv``, ``.md`` and
``.meta.json``), a figure is three as well, and ``tau.json`` is one. Its ``.meta.json`` names the
runs behind it. ``tau.json`` and ``exp2_choice.json`` are read by later experiments and name their
runs themselves.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any

from ambagai.experiments.exp2.choice_file import CHOICE_FILE
from ambagai.metrics.tau_file import TAU_FILE
from ambagai.reporting.origin import META_SUFFIX, content_hash
from ambagai.reporting.trial import TRIAL_FOLDER

HANDED_ON = (TAU_FILE, CHOICE_FILE)
# The tables about the data, which lie directly in ``results/tables``.
DATA_TABLES = "tables"
FIGURES = "figures"
# The reports of ``ambagai validate``.
VALIDATION = "validation"
# In these folders every file belongs to a table, a figure or a report of a check.
OUTPUT_FOLDERS = (DATA_TABLES, FIGURES, VALIDATION)
LOGS = "logs"
# The files that one output has beside its ``.meta.json``, by the folder it lies in.
_SIBLINGS = {DATA_TABLES: (".csv", ".md"), FIGURES: (".png", ".pdf")}
_TRIAL_STEM = f"_{TRIAL_FOLDER}"


@dataclass(frozen=True, order=True)
class RunName:
    """What names one run: its condition and its seed."""

    condition_id: str
    seed: int

    def __str__(self) -> str:
        """Write it as its folder is called."""
        return f"{self.condition_id}/seed_{self.seed}"


# What is wrong with a file from before January 2, 2027. It is no sign that a number changed.
NO_HASHES = "has no hash of its files, so a changed number would go unnoticed; make it again"


@dataclass(frozen=True)
class NamedRun:
    """A run as an output names it.

    Attributes:
        name: its condition and seed.
        config_hash: the hash of its settings.
        final_model_hash: the hash of its model; empty where the file does not say it.
    """

    name: RunName
    config_hash: str
    final_model_hash: str = ""


@dataclass(frozen=True)
class Output:
    """One table, figure, report or handed-on file.

    Attributes:
        name: its file name without an ending, for example ``T-exp1``.
        folder: where it lies, from ``results/`` on; ``.`` for the folder itself.
        files: its files, without the ``.meta.json``.
        title: what it shows.
        runs: every run it names.
        without_runs: what it was made from when it names no run; empty when it does.
        is_trial: whether it says that its numbers are no results.
        problems: what keeps its origin from being read.
    """

    name: str
    folder: str
    files: tuple[str, ...]
    title: str = ""
    runs: tuple[NamedRun, ...] = ()
    without_runs: str = ""
    is_trial: bool = False
    problems: tuple[str, ...] = ()

    @property
    def place(self) -> str:
        """Its path from ``results/`` on, without an ending."""
        return (PurePosixPath(self.folder) / self.name).as_posix()

    @property
    def meant_folder(self) -> str:
        """The folder that the same output of a full set has."""
        handed_on = any(name in HANDED_ON for name in self.files)
        # A trial's choice lies in its experiment's folder; the real one is for all experiments.
        return "." if handed_on else _meant_folder(self.folder)

    @property
    def meant_name(self) -> str:
        """The name that the same output of a full set has."""
        return self.name.removesuffix(_TRIAL_STEM)


def _meant_folder(folder: str) -> str:
    """Take the trial's own folders out of a path: ``exp3/trial/x/tables`` is ``exp3/tables``."""
    parts = PurePosixPath(folder).parts
    if TRIAL_FOLDER not in parts:
        return folder
    at = parts.index(TRIAL_FOLDER)
    kept = [part for part in parts[at + 1 :] if part in OUTPUT_FOLDERS]
    return PurePosixPath(*parts[:at], *kept).as_posix()


# ------------------------------------------------------------------------------- reading one file
def _runs_of_table(record: Mapping[str, Any]) -> tuple[NamedRun, ...]:
    """Read the runs of a ``.meta.json``."""
    return tuple(
        NamedRun(
            RunName(run["condition_id"], run["seed"]), run["config_hash"], run["final_model_hash"]
        )
        for run in record["runs"]
    )


def _conditions_in(value: Any) -> Iterator[Mapping[str, Any]]:
    """Find every part of a handed-on file that names a condition with its seeds."""
    if isinstance(value, Mapping):
        if "condition_id" in value and "seeds" in value:
            yield value
        for inner in value.values():
            yield from _conditions_in(inner)
    elif isinstance(value, list):
        for inner in value:
            yield from _conditions_in(inner)


def _runs_of_handed_on(record: Mapping[str, Any]) -> tuple[NamedRun, ...]:
    """Read the runs of ``tau.json`` or ``exp2_choice.json``, each once."""
    named = (
        NamedRun(RunName(one["condition_id"], seed), one["config_hash"])
        for one in _conditions_in(record)
        for seed in one["seeds"]
    )
    return tuple(dict.fromkeys(named))


def _read_json(path: Path) -> Mapping[str, Any]:
    """Read a JSON file.

    Args:
        path: the file.

    Returns:
        Its content.

    Raises:
        ValueError: when it is not a JSON object.
    """
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise ValueError("is no record")
    return record


def _made_from(record: Mapping[str, Any]) -> str:
    """Say what an output without runs was made from; empty when nothing says so."""
    if "data" in record:
        return "the prepared data"
    return "a drawing of its own" if "drawn" in record else ""


def _missing_siblings(path: Path, name: str) -> list[str]:
    """Name the files that belong to a table or a figure and are not there."""
    endings = _SIBLINGS.get(path.parent.name, ())
    return [
        f"{name}{one} is missing" for one in endings if not (path.parent / f"{name}{one}").is_file()
    ]


def _changed_files(folder: Path, record: Mapping[str, Any]) -> list[str]:
    """Name the files that are not the ones the record was written for.

    Args:
        folder: where they lie.
        record: the ``.meta.json``.

    Returns:
        One sentence for each. A file that is gone is named too.
    """
    if "files" not in record:
        return [NO_HASHES]
    return [
        f"{name} was changed after it was written"
        if (folder / name).is_file()
        else f"{name} is missing"
        for name, code in record["files"].items()
        if not (folder / name).is_file() or content_hash(folder / name) != code
    ]


def _read_output(path: Path, results: Path) -> Output:
    """Read one output from its ``.meta.json``."""
    name, folder = path.name.removesuffix(META_SUFFIX), path.parent
    files = tuple(
        sorted(
            one.name
            for one in folder.iterdir()
            if one.is_file() and one != path and one.name.startswith(f"{name}.")
        )
    )
    where = folder.relative_to(results).as_posix()
    try:
        record = _read_json(path)
        runs = _runs_of_table(record)
        title, is_trial = str(record["title"]), bool(record["trial"])
        changed = _changed_files(folder, record)
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        return Output(name, where, files, problems=(f"{path.name} cannot be read ({error!r})",))
    without = "" if runs else _made_from(record)
    nothing = [] if runs or without else ["names neither a run nor the data it was made from"]
    return Output(
        name=name,
        folder=where,
        files=files,
        title=title,
        runs=runs,
        without_runs=without,
        is_trial=is_trial,
        # A missing file can be named by both.
        problems=tuple(dict.fromkeys([*_missing_siblings(path, name), *changed, *nothing])),
    )


def _read_handed_on(path: Path, results: Path) -> Output:
    """Read ``tau.json`` or ``exp2_choice.json``, which name their runs themselves."""
    where = path.parent.relative_to(results).as_posix()
    title = f"{path.name}, read by later experiments"
    try:
        record = _read_json(path)
        runs = _runs_of_handed_on(record)
    except (ValueError, KeyError, TypeError) as error:
        problem = f"cannot be read ({error!r})"
        return Output(path.stem, where, (path.name,), title, problems=(problem,))
    return Output(
        name=path.stem,
        folder=where,
        files=(path.name,),
        title=title,
        runs=runs,
        is_trial=bool(record.get("trial")) or bool(record.get("missing_seeds")),
        problems=() if runs else ("names no run",),
    )


# ---------------------------------------------------------------------------------- finding them
def _output_folders(results: Path) -> list[Path]:
    """List every folder in which tables, figures or reports lie."""
    return sorted(
        path
        for name in OUTPUT_FOLDERS
        for path in results.rglob(name)
        if path.is_dir() and LOGS not in path.relative_to(results).parts
    )


def _without_record(folder: Path, results: Path, names: Sequence[str]) -> list[Output]:
    """List the outputs of a folder that have no ``.meta.json``.

    A file belongs to a recorded output when it starts with its name: ``check1_curves.csv`` is a
    file of ``check1``.

    Args:
        folder: the folder.
        results: the folder ``results/``.
        names: the recorded outputs in it.

    Returns:
        One output for every other name, with that as its problem.
    """
    own = [
        path
        for path in sorted(folder.iterdir())
        if path.is_file() and not any(path.name.startswith((f"{one}.", f"{one}_")) for one in names)
    ]
    by_name: dict[str, list[str]] = {}
    for path in own:
        by_name.setdefault(path.stem, []).append(path.name)
    where = folder.relative_to(results).as_posix()
    problem = (f"has no {META_SUFFIX} beside it, so nothing says which runs it comes from",)
    return [
        Output(name, where, tuple(files), is_trial=_says_trial(where, name), problems=problem)
        for name, files in by_name.items()
    ]


def _says_trial(folder: str, name: str) -> bool:
    """Whether a path is that of a trial."""
    return TRIAL_FOLDER in PurePosixPath(folder).parts or name.endswith(_TRIAL_STEM)


def _misplaced(one: Output) -> tuple[str, ...]:
    """Say when a trial lies where results lie, because a reader goes by the place."""
    if one.problems or not one.is_trial or _says_trial(one.folder, one.name):
        return ()
    return ("says that it is a trial, and lies among the results",)


def _with_problems(one: Output, more: tuple[str, ...]) -> Output:
    """Add problems to an output."""
    return replace(one, problems=(*one.problems, *more)) if more else one


def find_outputs(results: Path, trials: bool = False) -> list[Output]:
    """Find every output in ``results/``.

    Args:
        results: the folder ``results/``.
        trials: also those of trials.

    Returns:
        The outputs, in the order of their places.
    """
    found: list[Output] = []
    for folder in _output_folders(results):
        recorded = [_read_output(path, results) for path in sorted(folder.glob(f"*{META_SUFFIX}"))]
        found += recorded
        found += _without_record(folder, results, [one.name for one in recorded])
    found += [
        _read_handed_on(path, results) for name in HANDED_ON for path in sorted(results.rglob(name))
    ]
    checked = [_with_problems(one, _misplaced(one)) for one in found]
    wanted = [one for one in checked if trials or not _says_trial(one.folder, one.name)]
    return sorted(wanted, key=lambda one: one.place)
