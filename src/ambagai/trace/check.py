"""Does every result lead back to its runs? (M9, checkpoint CP9): ``ambagai results trace``.

Four questions about every table, figure and handed-on file in ``results/``:

1. Does a ``.meta.json`` beside it say where it comes from, and are all of its files there?
2. Does the guide, ``results/README.md``, say what it is for?
3. Is every run that it names known, with the same settings and the same model?
4. Is every archive that is here the one that the list was made with, and every summary in a run
   folder the one that was listed?

The record also has the hash of every file, so a number that was changed by hand is noticed in any
table. Whether the numbers are those of the runs is not asked here: ``ambagai results verify``
compares them for Experiments 1 to 3 and the sensitivity runs.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ambagai.logging.summary import SUMMARY_FILE
from ambagai.metrics.tau_file import TAU_FILE
from ambagai.trace.archive import sha256_of_file
from ambagai.trace.guide import GuideRow, find_row, read_guide, rows_without_output
from ambagai.trace.outputs import NO_HASHES, Output, find_outputs
from ambagai.trace.run_index import RunIndex, Traced, Whereabouts, summary_of
from ambagai.trace.run_lists import ListedRun, RunList, lists_folder, read_lists

# A small version has no tau, because tau needs every seed (chapter 13 of the plan).
_ONLY_FULL = Path(TAU_FILE).stem


@dataclass(frozen=True)
class TracedOutput:
    """One output with everything that was found out about it.

    Attributes:
        output: the output.
        row: its row in the guide; None when the guide does not have it.
        runs: every run it names, looked up.
    """

    output: Output
    row: GuideRow | None
    runs: Sequence[Traced] = ()

    @property
    def problems(self) -> list[str]:
        """Why it does not lead back to its runs; empty when it does."""
        lost = [one for one in self.runs if not one.is_found]
        return [
            *self.output.problems,
            *([] if self.row else ["the guide, results/README.md, has no row for it"]),
            *(f"{one.run.name}: {one.where.value}{_different(one)}" for one in lost),
        ]


def _different(one: Traced) -> str:
    """Say in brackets what differs, when another run has the name."""
    return f" ({one.differs} is not the same)" if one.differs else ""


@dataclass(frozen=True)
class TraceResult:
    """What the trace check found.

    Attributes:
        outputs: every output.
        waiting: the rows of the guide whose output is not there.
        only_full: those among the missing ones that a small version never has.
        damaged_archives: the archives that are not the ones their lists were made with.
        changed_summaries: the run folders whose summary is not the one that was listed.
    """

    outputs: Sequence[TracedOutput]
    waiting: Sequence[GuideRow] = ()
    only_full: Sequence[GuideRow] = ()
    damaged_archives: Sequence[str] = field(default_factory=list)
    changed_summaries: Sequence[str] = field(default_factory=list)

    @property
    def broken(self) -> list[TracedOutput]:
        """The outputs that do not lead back to their runs."""
        return [one for one in self.outputs if one.problems]

    @property
    def made_before(self) -> list[TracedOutput]:
        """The outputs from before their files had hashes, which have to be made again."""
        return [one for one in self.outputs if NO_HASHES in one.output.problems]

    @property
    def is_small(self) -> bool:
        """Whether trials are among the outputs, whose numbers are no results."""
        return any(one.output.is_trial for one in self.outputs)

    @property
    def is_sound(self) -> bool:
        """Whether everything that is there leads back to its runs."""
        return not (self.broken or self.damaged_archives or self.changed_summaries)

    @property
    def passed(self) -> bool:
        """Whether everything that the guide names is there too."""
        return bool(self.outputs) and self.is_sound and not self.waiting

    @property
    def different_runs(self) -> list[Traced]:
        """Every run behind the outputs, once, also when only some of them give its model hash."""
        every = {one.run: one for of in self.outputs for one in of.runs}
        with_model = {(run.name, run.config_hash) for run in every if run.final_model_hash}
        return [
            one
            for run, one in every.items()
            if run.final_model_hash or (run.name, run.config_hash) not in with_model
        ]

    @property
    def runs(self) -> Counter[Whereabouts]:
        """How many different runs are behind the outputs, by where they were found."""
        return Counter(one.where for one in self.different_runs)

    @property
    def doubles(self) -> list[Traced]:
        """The runs that a list has, while a folder here with the same name has another one."""
        return [one for one in self.different_runs if one.is_found and one.differs]


def _damaged_archives(lists: Sequence[RunList]) -> list[str]:
    """Name every archive on this computer that is not the one its list was made with.

    Args:
        lists: the lists.

    Returns:
        Their names. An archive that is not here is no problem: the list has what identifies a run.
    """
    return [
        one.archive.name
        for one in lists
        if one.archive.is_file() and one.archive_sha256 != sha256_of_file(one.archive)
    ]


def _is_changed(path: Path, run: ListedRun) -> bool:
    """Whether a summary is that of a listed run with something in it changed.

    Args:
        path: the ``summary.json``.
        run: the run in the list.

    Returns:
        False for the summary that was listed, and for that of another run with the same name.
    """
    if not path.is_file() or sha256_of_file(path) == run.summary_sha256:
        return False
    return summary_of(path.parent).get("final_model_hash") == run.final_model_hash


def _changed_summaries(lists: Sequence[RunList], runs: Path) -> list[str]:
    """Name every run folder whose summary is not the one that was listed.

    Args:
        lists: the lists.
        runs: the folder of all runs.

    Returns:
        Their names, with the experiment. A run that is not here is no problem.
    """
    listed = ((runs / one.experiment / str(run.name), run) for one in lists for run in one.runs)
    return [
        folder.relative_to(runs).as_posix()
        for folder, run in listed
        if _is_changed(folder / SUMMARY_FILE, run)
    ]


def _known_lists(results: Path, trials: bool) -> list[RunList]:
    """Read the lists of archived runs; those of small versions only when trials are looked at."""
    folders = [lists_folder(results), *([lists_folder(results, trials=True)] if trials else [])]
    return [one for folder in folders for one in read_lists(folder)]


def trace_results(root: Path, results: Path, trials: bool = False) -> TraceResult:
    """Follow every output in ``results/`` back to its runs.

    Args:
        root: the repository root, where ``runs/`` is.
        results: the folder ``results/``.
        trials: also those of small versions.

    Returns:
        What was found.

    Raises:
        GuideError: when the guide cannot be read.
        RunListError: when a list of archived runs cannot be read.
    """
    guide, lists = read_guide(results), _known_lists(results, trials)
    index = RunIndex(root / "runs", lists)
    outputs = find_outputs(results, trials)
    traced = [
        TracedOutput(one, find_row(guide, one), [index.find(run) for run in one.runs])
        for one in outputs
    ]
    missing = rows_without_output(guide, outputs)
    only_full = [row for row in missing if trials and row.output == _ONLY_FULL]
    return TraceResult(
        outputs=traced,
        waiting=[row for row in missing if row not in only_full],
        only_full=only_full,
        damaged_archives=_damaged_archives(lists),
        changed_summaries=_changed_summaries(lists, root / "runs"),
    )
