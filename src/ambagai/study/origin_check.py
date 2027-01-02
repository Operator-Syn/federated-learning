"""Do the runs come from a clean checkout with the frozen settings? (M7, T-M7-01)

Everything here is read from what the runs wrote down when they started (``provenance.json``) and
from the repository of today. A *doubt* keeps the results from being the final ones. A *remark* is
something that a reader should know and that the tables already warn of.

The settings of the runs need no second look: a run is found by the hash of all its settings, so
every run behind a table has the settings that ``configs/`` gives today. What is left to ask is
whether ``configs/`` still has what the tuning and the pilot fixed, and whether it is in a commit.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

from ambagai.config.changes import flat_settings
from ambagai.config.loader import config_dir, load_config
from ambagai.experiments.catalog import find_experiment
from ambagai.experiments.freeze import DECISIONS_FILE, recorded_settings
from ambagai.logging.finished_run import FinishedRun
from ambagai.logging.provenance import changed_code, code_version
from ambagai.reporting.sources import differing_sources

# The experiments that fixed settings for all others.
_FROZE = ("tuning", "pilot")
# So many runs are named in a message; the log has all of them.
_NAMED = 3
_HERE = Path(__file__).resolve()
# The settings that are in the commit, unless AMBAGAI_CONFIG_DIR names other ones.
_OWN_CONFIGS = _HERE.parents[3] / "configs"


@dataclass(frozen=True)
class Origin:
    """Where the runs come from.

    Attributes:
        runs: how many runs were looked at, each once.
        doubts: why the results are not from a clean checkout with the frozen settings.
        remarks: what differs between the runs and is no reason against them.
        commits: how many runs come from each commit.
        frozen: the settings that were compared with the record of their choice.
    """

    runs: int
    doubts: list[str] = field(default_factory=list)
    remarks: list[str] = field(default_factory=list)
    commits: Mapping[str, int] = field(default_factory=dict)
    frozen: Mapping[str, object] = field(default_factory=dict)

    @property
    def is_clean(self) -> bool:
        """Whether nothing speaks against the runs."""
        return not self.doubts


def _named(runs: Sequence[FinishedRun]) -> str:
    """Name a few runs and say how many more there are."""
    names = [f"{run.condition_id}/seed_{run.seed}" for run in runs[:_NAMED]]
    more = f" and {len(runs) - _NAMED} more" if len(runs) > _NAMED else ""
    return f"{', '.join(names)}{more}"


# ----------------------------------------------------------------------------------- the checkout
def _unclean_runs(runs: Sequence[FinishedRun]) -> list[str]:
    """Say which runs were not made from a commit alone."""
    questions: dict[str, Callable[[Mapping[str, Any]], bool]] = {
        "were made while files were changed that are in no commit": lambda git: bool(git["dirty"]),
        "do not say which commit they come from": lambda git: git["commit"] is None,
    }
    found = {
        text: [run for run in runs if is_so(run.provenance["git"])]
        for text, is_so in questions.items()
    }
    return [f"{len(which)} runs {text}: {_named(which)}" for text, which in found.items() if which]


def _unclean_today() -> list[str]:
    """Say why the settings of today are not the ones of a commit."""
    if config_dir().resolve() != _OWN_CONFIGS:
        return [f"the settings come from {config_dir()} and not from the repository's configs/"]
    if code_version(_HERE)["dirty"] is not False:
        return [
            "the code or the settings of this checkout are not those of a commit; `git status` "
            "names the files"
        ]
    return []


# ------------------------------------------------------------------------------ the frozen settings
def _frozen(root: Path) -> dict[str, object]:
    """Read which settings the tuning and the pilot fixed, from the decision log."""
    path = root / DECISIONS_FILE
    log = path.read_text(encoding="utf-8") if path.is_file() else ""
    settings: dict[str, object] = {}
    for name in _FROZE:
        settings |= recorded_settings(log, find_experiment(name).decision_title)
    return settings


def _not_frozen(frozen: Mapping[str, object]) -> list[str]:
    """Say which settings of today are not the ones that were fixed."""
    if not frozen:
        return [f"{DECISIONS_FILE.as_posix()} does not say which settings were fixed"]
    today = flat_settings(load_config().to_dict())
    return [
        f"{key} is {today.get(key)}, and {DECISIONS_FILE.as_posix()} has it fixed at {value}"
        for key, value in frozen.items()
        if today.get(key) != value
    ]


# ---------------------------------------------------------------------------- what is not the same
def _between_commits(commits: Sequence[str]) -> str:
    """Say whether the commits of the runs differ in a file that can change a run."""
    changed: set[str] = set()
    for one, other in pairwise(commits):
        files = changed_code(_HERE, one, other)
        if files is None:
            return "this clone does not have all of these commits, so they cannot be compared"
        changed |= set(files)
    if not changed:
        return "no file that can change a run differs between them"
    return f"{len(changed)} files that can change a run differ between them"


def _remarks(runs: Sequence[FinishedRun], commits: Sequence[str]) -> list[str]:
    """Say what is not the same in all runs."""
    remarks = [
        f"the runs come from {len(values)} {name} ({' and '.join(map(str, values.values()))} runs)"
        for name, values in differing_sources(runs).items()
    ]
    return [*remarks, *([_between_commits(commits)] if len(commits) > 1 else [])]


def check_origin(runs: Sequence[FinishedRun], root: Path) -> Origin:
    """Check where the runs behind the results come from.

    Args:
        runs: every run behind them, each once.
        root: the repository root, with the decision log.

    Returns:
        What speaks against them, and what a reader should know.
    """
    counts: dict[str, int] = {}
    for run in runs:
        commit = run.provenance["git"]["commit"]
        counts[str(commit)] = counts.get(str(commit), 0) + 1
    frozen = _frozen(root)
    return Origin(
        runs=len(runs),
        doubts=[*_unclean_runs(runs), *_unclean_today(), *_not_frozen(frozen)],
        remarks=_remarks(runs, [one for one in counts if one != "None"]),
        commits=counts,
        frozen=frozen,
    )
