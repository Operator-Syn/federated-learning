"""Check that ``results/`` says what the runs say (M7, checkpoint CP7).

``ambagai results verify`` is this module. It changes nothing in ``results/``. Three questions:

1. Made again from the runs, in a folder that is thrown away, is every file the same?
2. Do the main numbers also come out when they are averaged straight from the run folders?
3. Do the runs come from a clean checkout with the frozen settings?

An experiment whose runs are not all here cannot be checked, and is named.
"""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

from ambagai.experiments.catalog import find_experiment
from ambagai.experiments.planner import Job
from ambagai.logging.finished_run import open_run
from ambagai.metrics.tau_file import TAU_FILE
from ambagai.reporting.robustness import FOLDER
from ambagai.reporting.robustness_tables import RunSet
from ambagai.study import events
from ambagai.study.compare import ONLY_FROM_REPORTS, Difference, FileCheck, compare_folders
from ambagai.study.origin_check import Origin, check_origin
from ambagai.study.remake import STUDY, Remade, State, remake_study
from ambagai.study.robustness import RobustnessMade, make_robustness
from ambagai.study.robustness_count import count_robustness_again
from ambagai.study.second_count import count_again, count_tau_again


@dataclass(frozen=True)
class Verified:
    """What the check found.

    Attributes:
        remade: every experiment of the study, made again in another folder.
        files: every file that was compared.
        counted: every table whose numbers were worked out again from the summaries.
        origin: where the runs come from.
        not_looked_at: files of full sets that are there, while only a small version was checked.
        robustness: the robustness tables, made again as well; None while no sensitivity run is
            there.
    """

    remade: list[Remade]
    files: list[FileCheck]
    counted: list[FileCheck]
    origin: Origin
    not_looked_at: list[str] = field(default_factory=list)
    robustness: RobustnessMade | None = None

    @property
    def differences(self) -> list[Difference]:
        """Every place where a stored file does not say what the runs say."""
        return [one for check in [*self.files, *self.counted] for one in check.differences]

    @property
    def not_checked(self) -> list[Remade]:
        """The experiments whose runs are not all here."""
        return [one for one in self.remade if not one.is_whole]

    @property
    def robustness_open(self) -> list[RunSet]:
        """The columns without numbers, which keep the robustness tables from being checked."""
        return self.robustness.open if self.robustness else []

    @property
    def is_small(self) -> bool:
        """Whether only small versions were checked, whose numbers are no results."""
        return any(one.state is State.small for one in self.remade)

    @property
    def numbers_match(self) -> bool:
        """Whether every experiment was compared, and every number is the one of the runs."""
        return not (self.differences or self.not_checked or self.robustness_open)

    @property
    def passed(self) -> bool:
        """Whether everything was checked and nothing speaks against the results."""
        return self.numbers_match and self.origin.is_clean


def _jobs_of(one: Remade) -> list[Job]:
    """List the runs behind an experiment that is whole."""
    return one.result.finished if one.result else []


def _lend_handed_on(results: Path, place: Path) -> None:
    """Copy tau and the choice, for the case that the runs they come from are not here.

    An experiment whose runs are here writes its own over the copy.

    Args:
        results: the folder ``results/``.
        place: the folder the results are made again in.
    """
    for name in STUDY:
        file = find_experiment(name).hands_on
        if file and (results / file).is_file():
            shutil.copyfile(results / file, place / file)


def _files_of(one: Remade, place: Path) -> list[str]:
    """List every file that an experiment wrote, from the results folder on."""
    own = [path for path in sorted((place / one.name).rglob("*")) if path.is_file()]
    handed = [path for path in one.files if path.parent == place]
    return [path.relative_to(place).as_posix() for path in [*handed, *own]]


def _count_one(one: Remade, place: Path, results: Path) -> list[FileCheck]:
    """Work the main numbers of one experiment out again and hold them against ``results/``."""
    jobs = _jobs_of(one)
    tables = {path.parent for path in one.files if path.parent.name == "tables"}
    counted = [
        check
        for folder in sorted(tables)
        for check in count_again(one.name, jobs, results / folder.relative_to(place), results)
    ]
    if place / TAU_FILE in one.files:
        counted.append(count_tau_again(jobs, results / TAU_FILE))
    return counted


def _stored_tables(folder: Path, results: Path) -> list[str]:
    """List the tables and figures of a full set that are stored in a folder of ``results/``."""
    there = (path for kind in ONLY_FROM_REPORTS for path in (folder / kind).rglob("*"))
    return sorted(path.relative_to(results).as_posix() for path in there if path.is_file())


def _check_robustness(
    made: RobustnessMade | None, place: Path, results: Path
) -> tuple[list[str], list[FileCheck]]:
    """List the files of the robustness tables and work their main numbers out again.

    Args:
        made: the tables that were made again.
        place: the folder they were made in.
        results: the folder ``results/``.

    Returns:
        The files to compare and the second count; nothing while a column has no numbers, because
        the stored table can then be a complete one from another computer.
    """
    if made is None or not made.is_whole:
        return [], []
    [folder] = {path.parent for path in made.files}
    files = [path.relative_to(place).as_posix() for path in sorted(folder.iterdir())]
    stored = results / folder.relative_to(place)
    return files, [count_robustness_again(made.jobs, stored, results)]


def _full_files(one: Remade, results: Path) -> list[str]:
    """List the files of an experiment's full set that are stored beside its small version.

    They look like results, and a check of the small version says nothing about them.

    Args:
        one: an experiment whose small version was checked.
        results: the folder ``results/``.

    Returns:
        What it hands on, its tables and its figures, from the results folder on.
    """
    handed = find_experiment(one.name).hands_on
    first = [handed] if handed and (results / handed).is_file() else []
    return sorted([*first, *_stored_tables(results / one.name, results)])


def verify_study(
    root: Path, results: Path, overrides: Sequence[str] = (), config: Path | None = None
) -> Verified:
    """Check the results of the study against their runs.

    Args:
        root: the repository root, where the runs are.
        results: the folder with the results to check.
        overrides: the ``--set`` values that were used for the runs.
        config: an extra YAML file that was used for them.

    Returns:
        What was found.
    """
    with TemporaryDirectory(prefix="ambagai_verify_") as folder:
        place = Path(folder)
        _lend_handed_on(results, place)
        remade = remake_study(root, place, overrides, config)
        whole = [one for one in remade if one.is_whole]
        files = [file for one in whole for file in _files_of(one, place)]
        checks = compare_folders(results, place, files)
        counted = [check for one in whole for check in _count_one(one, place, results)]
        robustness = make_robustness(remade, place, overrides, config)
        its_files, its_count = _check_robustness(robustness, place, results)
        checks += compare_folders(results, place, its_files)
        counted += its_count
    # Experiment 3 counts runs of Experiment 1, and no run is looked at twice.
    folders = dict.fromkeys(job.folder for one in whole for job in _jobs_of(one))
    origin = check_origin([open_run(one) for one in folders], root)
    small = [one for one in remade if one.state is State.small]
    not_looked_at = [file for one in small for file in _full_files(one, results)]
    if small and robustness:
        not_looked_at += _stored_tables(results / FOLDER, results)
    found = Verified(remade, checks, counted, origin, not_looked_at, robustness)
    events.log_verified(found)
    return found
