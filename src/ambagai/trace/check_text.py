"""Say in a few lines what the archive and the trace check found."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ambagai.trace.archive import ArchiveResult
from ambagai.trace.chapter import ChapterResult, TracedNumber
from ambagai.trace.check import TraceResult
from ambagai.trace.guide import GuideRow, commands_of
from ambagai.trace.outputs import NO_HASHES
from ambagai.trace.run_index import Whereabouts

# So many of each kind are on the screen; the log has all of them.
_ON_SCREEN = 10
_PLACES_ON_SCREEN = 2


def _some(lines: Sequence[str], mark: str = "  ") -> list[str]:
    """Show the first few lines and say how many more there are."""
    more = len(lines) - _ON_SCREEN
    return [
        *(f"{mark}{line}" for line in lines[:_ON_SCREEN]),
        *([f"{mark}and {more} more, all in the log"] if more > 0 else []),
    ]


def describe_archive(result: ArchiveResult, root: Path) -> list[str]:
    """Say what ``ambagai results archive`` wrote, and what it could not find.

    Args:
        result: what it did.
        root: the repository root, which the names of the files start from.

    Returns:
        The lines.
    """
    if not result.outputs:
        return ["nothing to archive: there are no results yet"]
    lines = []
    for one in result.archived:
        if one.left:
            lines.append(f"{one.experiment}: the archive from before stays, because {one.left}")
            continue
        lines.append(f"{one.experiment}: {one.runs} runs archived")
        lines += [f"  wrote {path.relative_to(root).as_posix()}" for path in one.files]
    if result.lost:
        lines.append(f"{len(result.lost)} runs that the results name could NOT be archived:")
        lines += _some([f"{one.run.name}: {one.where.value}" for one in result.lost])
    return lines


def _about_runs(result: TraceResult) -> str:
    """Say how many runs are behind the outputs and where they were found."""
    counts = result.runs
    parts = {
        "with their folders here": counts[Whereabouts.here],
        "in the lists of archived runs": counts[Whereabouts.listed],
        "not found": counts[Whereabouts.nowhere] + counts[Whereabouts.another],
    }
    shown = ", ".join(f"{count} {where}" for where, count in parts.items() if count)
    return f"{sum(counts.values())} runs behind them" + (f": {shown}" if shown else "")


def _about_waiting(rows: Sequence[GuideRow]) -> list[str]:
    """Name what the guide has and the results do not, with the command that makes it."""
    if not rows:
        return []
    return [
        f"{len(rows)} outputs of the guide are not there:",
        *(f"  {row.folder}/{row.output}: {row.command}" for row in rows),
    ]


def describe_made_before(rows: Sequence[GuideRow | None]) -> list[str]:
    """Say how the outputs from before the hashes are made again, in one line for all of them.

    Args:
        rows: the row of each in the guide; None for one that the guide does not have.

    Returns:
        The line, or nothing when there are none.
    """
    if not rows:
        return []
    commands = commands_of([row for row in rows if row])
    return [
        f"{len(rows)} outputs are from before the files had hashes, which does not mean that a "
        f"number is wrong. Make them again: {', '.join(commands)}. A small version needs its --set "
        "values again"
    ]


def _verdict(result: TraceResult) -> str:
    """Say in one line what follows."""
    if not result.is_sound:
        return "the trace check did NOT pass"
    if result.waiting:
        return "what is there leads back to its runs, and something is missing: NOT complete"
    if result.is_small:
        return (
            "passed as a small version only: every output leads back to its runs, and is no result"
        )
    return "passed: every table and figure leads back to its runs"


def describe_trace(result: TraceResult) -> list[str]:
    """Say what ``ambagai results trace`` found.

    Args:
        result: what it found.

    Returns:
        The lines, with the verdict last.
    """
    if not result.outputs:
        return ["there are no results yet", *_about_waiting(result.waiting), _verdict(result)]
    lines = [f"looked at {len(result.outputs)} outputs, with {_about_runs(result)}"]
    for one in result.broken:
        # Those from before the hashes get one line together, further down.
        if problems := [problem for problem in one.problems if problem != NO_HASHES]:
            lines.append(f"{one.output.place}: {len(problems)} problems")
            lines += _some(problems)
    lines += [
        f"{name} is not the archive that its list was made with" for name in result.damaged_archives
    ]
    if result.changed_summaries:
        lines.append(
            f"{len(result.changed_summaries)} summaries are not the ones that were listed:"
        )
        lines += _some(result.changed_summaries)
    if result.doubles:
        lines.append(
            f"to know: {len(result.doubles)} runs count as listed; the folder here is another:"
        )
        lines += _some([f"{one.run.name}: {one.differs} is not the same" for one in result.doubles])
    lines += [f"to know: only the full runs give {row.output}" for row in result.only_full]
    return [
        *lines,
        *_about_waiting(result.waiting),
        *describe_made_before([one.row for one in result.made_before]),
        _verdict(result),
    ]


def _about_number(one: TracedNumber) -> str:
    """Write one number with the words around it and the first places that have it."""
    places = [place.text for place in one.places[:_PLACES_ON_SCREEN]]
    more = len(one.places) - _PLACES_ON_SCREEN
    found = "; ".join(places) + (f"; and {more} more places" if more > 0 else "")
    where = f"line {one.number.line}, {one.number.text}"
    return f"{where}: {found}" if found else f'{where}: "{one.number.around}"'


def describe_chapter(result: ChapterResult) -> list[str]:
    """Say where the numbers of a text come from.

    Args:
        result: what was found out about it.

    Returns:
        The lines, with the verdict last.
    """
    left_out = ", ".join(f"{count} {kind}" for kind, count in result.left_out.items())
    lines = [f"{result.file}: {len(result.numbers)} numbers that can be results"]
    if left_out:
        lines.append(f"  not looked for: {left_out}")
    lines += [f"  {_about_number(one)}" for one in result.found]
    if result.by_hand:
        lines.append(
            f"{len(result.by_hand)} whole numbers are in no result; look at them yourself:"
        )
        lines += [f"  {_about_number(one)}" for one in result.by_hand]
    if result.not_found:
        lines.append(f"{len(result.not_found)} numbers are in NO result:")
        lines += [f"  {_about_number(one)}" for one in result.not_found]
    return [*lines, *_how_much_it_says(result), _chapter_verdict(result)]


def _how_much_it_says(result: ChapterResult) -> list[str]:
    """Warn that a number can be wrong and found all the same, with how easily that happens here."""
    if not result.found:
        return []
    return [
        "CAREFUL: a number that is found can still be wrong. "
        f"{result.by_chance:.0%} of all numbers from 0.000 to 0.999 are in some result, and about "
        "as many typing mistakes stay unnoticed. Compare each place with its sentence"
    ]


def _chapter_verdict(result: ChapterResult) -> str:
    """Say in one line what follows from the numbers of a text."""
    if not result.numbers:
        return "the text has no number that can be a result"
    if result.not_found:
        return "not every number of the text leads back to a result"
    return (
        "every number with decimals is in some result or setting; whether it is the right one is "
        "for a person to compare"
    )
