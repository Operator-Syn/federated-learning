"""Were all runs made by one version of the code? (M7, T-M7-01)

M7 asks for Experiments 1 to 3 from *a* clean checkout, and the full sets take days. A ``git pull``
in between can change the program, so that the experiments no longer come from the same one. Each
run wrote its commit down, and git knows which files differ between two commits.

Not every commit matters: storing the results of Experiment 1 makes one too. Only the files that can
change a run count, which are the package, its settings and the versions of its libraries.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

from ambagai.logging.finished_run import FinishedRun
from ambagai.logging.provenance import changed_code

_HERE = Path(__file__).resolve()
# So much of a commit's name is enough for a reader and for git; the log has all of it.
_SHORT = 8


@dataclass(frozen=True)
class CodeVersions:
    """The commits that the runs come from, and what differs between them.

    Attributes:
        runs: for every commit, how many runs of each experiment it made.
        changed: the files that can change a run and are not the same in all of these commits;
            None when this clone does not have all of them, so that nobody can say.
    """

    runs: Mapping[str, Mapping[str, int]] = field(default_factory=dict)
    changed: list[str] | None = field(default_factory=list)

    @property
    def is_one(self) -> bool:
        """Whether every run comes from the same code, as far as a run can notice."""
        return self.changed == []

    @property
    def doubt(self) -> str:
        """Why the runs do not come from one checkout; empty when they do."""
        if self.is_one:
            return ""
        start = f"the runs come from {len(self.runs)} versions of the code"
        if self.changed is None:
            return f"{start}, and this clone does not have all of them, so they cannot be compared"
        return f"{start}. Files that can change a run and differ between them: {len(self.changed)}"

    @property
    def remark(self) -> str:
        """What to know about several commits with the same code; empty for a single one."""
        if len(self.runs) < 2 or not self.is_one:
            return ""
        return (
            f"the runs come from {len(self.runs)} commits, and no file that can change a run "
            "differs between them"
        )

    @property
    def by_commit(self) -> list[str]:
        """Name every commit with the experiments that it ran."""
        return [
            f"{commit[:_SHORT]} ran "
            + ", ".join(f"{name} ({count} runs)" for name, count in sorted(counts.items()))
            for commit, counts in self.runs.items()
        ]


def _experiment_of(run: FinishedRun) -> str:
    """Name the experiment that made a run, from ``runs/<experiment>/<condition>/seed_<n>``."""
    return run.folder.parent.parent.name


def _changed_between(commits: Sequence[str]) -> list[str] | None:
    """List the files that can change a run and differ between any of some commits.

    Args:
        commits: the commits. What is the same in every pair of neighbours is the same in all.

    Returns:
        Their paths, sorted; None when git does not know one of the commits.
    """
    changed: set[str] = set()
    for one, other in pairwise(commits):
        files = changed_code(_HERE, one, other)
        if files is None:
            return None
        changed |= set(files)
    return sorted(changed)


def read_versions(runs: Sequence[FinishedRun]) -> CodeVersions:
    """Find out which versions of the code made some runs.

    Args:
        runs: the runs. One that does not say its commit is left out; that is a doubt of its own.

    Returns:
        The commits with their runs, and the files that differ.
    """
    counts: dict[str, dict[str, int]] = {}
    for run in runs:
        if (commit := run.provenance["git"]["commit"]) is not None:
            of_commit = counts.setdefault(commit, {})
            name = _experiment_of(run)
            of_commit[name] = of_commit.get(name, 0) + 1
    return CodeVersions(runs=counts, changed=_changed_between(list(counts)))
