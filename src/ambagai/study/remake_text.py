"""Say what became of each experiment when all results were made again, in a few lines."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ambagai.experiments.completeness_text import next_steps
from ambagai.study.extent import covered, not_started
from ambagai.study.remake import Remade, State
from ambagai.study.robustness import RobustnessMade

_HEADLINES = {
    State.complete: "made again from all {runs} runs",
    State.small: "made again from {runs} runs, as a small version and no result",
    State.unfinished: "made from the {runs} runs there are, as a trial and no result",
    State.waiting: "not made",
    State.unusable: "NOT made, its runs cannot be used",
}
# What these are made for, and only on the screen when they say more than the headline.
_EXPLAINED = (State.unfinished, State.waiting, State.unusable)


def _place(path: Path, root: Path) -> str:
    """Name a file from the repository root, or in full when it is elsewhere."""
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)


def _describe_one(one: Remade, root: Path) -> list[str]:
    """Say what became of one experiment.

    Args:
        one: the experiment.
        root: the repository root.

    Returns:
        A headline, and indented lines with the reason, what it leaves open, what to do and the
        files.
    """
    runs = len(one.result.finished) if one.result else 0
    details = []
    if one.state in _EXPLAINED:
        details.append(f"why: {one.why}")
        details.append(f"left open: {one.leaves_open}")
        details += [f"to do: {step}" for step in (next_steps(one.result) if one.result else [])]
    details += [f"wrote {_place(path, root)}" for path in one.files]
    return [
        f"{one.name}: {_HEADLINES[one.state].format(runs=runs)}",
        *(f"  {line}" for line in details),
    ]


def _verdict(remade: Sequence[Remade]) -> str:
    """Say in one line how much of the study was made again."""
    open_ones = [one.name for one in remade if not one.is_whole]
    if open_ones:
        return (
            f"not everything was made again: {', '.join(open_ones)}. Results of theirs from before "
            "were left as they are; only a trial from before is written over"
        )
    if any(one.state is State.small for one in remade):
        return "everything was made again as a small version; its numbers are no results"
    names = covered([one.name for one in remade])
    return f"every table and figure of {names} was made again from the full sets"


def _describe_robustness(made: RobustnessMade | None, root: Path) -> list[str]:
    """Say what became of the robustness tables; nothing while no sensitivity run is there."""
    if made is None:
        return []
    done = len(made.sets) - len(made.open)
    return [
        f"robustness: {done} of {len(made.sets)} sets of runs have numbers"
        + ("" if made.is_whole else ", so the tables are NOT complete"),
        *(f"  {one.name}, {one.progress.value}: {one.why_open}" for one in made.open),
        *(f"  wrote {_place(path, root)}" for path in made.files),
    ]


def describe_remade(
    remade: Sequence[Remade], root: Path, robustness: RobustnessMade | None = None
) -> list[str]:
    """Say what became of every experiment and of the robustness tables.

    Args:
        remade: the experiments, in the order of the study.
        root: the repository root.
        robustness: what became of the robustness tables; None while no sensitivity run is there.

    Returns:
        The lines for the screen.
    """
    return [
        *(line for one in remade for line in _describe_one(one, root)),
        *_describe_robustness(robustness, root),
        *not_started([one.name for one in remade]),
        _verdict(remade),
    ]
