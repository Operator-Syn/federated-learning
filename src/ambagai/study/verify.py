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
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from ambagai.experiments.catalog import find_experiment
from ambagai.experiments.planner import Job
from ambagai.logging.finished_run import open_run
from ambagai.metrics.tau_file import TAU_FILE
from ambagai.study import events
from ambagai.study.compare import Difference, FileCheck, compare_folders
from ambagai.study.origin_check import Origin, check_origin
from ambagai.study.remake import STUDY, Remade, State, remake_study
from ambagai.study.second_count import count_again, count_tau_again


@dataclass(frozen=True)
class Verified:
    """What the check found.

    Attributes:
        remade: the three experiments, made again in another folder.
        files: every file that was compared.
        counted: every table whose numbers were worked out again from the summaries.
        origin: where the runs come from.
    """

    remade: list[Remade]
    files: list[FileCheck]
    counted: list[FileCheck]
    origin: Origin

    @property
    def differences(self) -> list[Difference]:
        """Every place where a stored file does not say what the runs say."""
        return [one for check in [*self.files, *self.counted] for one in check.differences]

    @property
    def not_checked(self) -> list[Remade]:
        """The experiments whose runs are not all here."""
        return [one for one in self.remade if not one.is_whole]

    @property
    def is_small(self) -> bool:
        """Whether only small versions were checked, whose numbers are no results."""
        return any(one.state is State.small for one in self.remade)

    @property
    def passed(self) -> bool:
        """Whether everything was checked and nothing speaks against the results."""
        return not (self.differences or self.not_checked) and self.origin.is_clean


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


def verify_study(
    root: Path, results: Path, overrides: Sequence[str] = (), config: Path | None = None
) -> Verified:
    """Check the results of Experiments 1 to 3 against their runs.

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
    # Experiment 3 counts runs of Experiment 1, and no run is looked at twice.
    folders = dict.fromkeys(job.folder for one in whole for job in _jobs_of(one))
    origin = check_origin([open_run(one) for one in folders], root)
    found = Verified(remade, checks, counted, origin)
    events.log_verified(found)
    return found
