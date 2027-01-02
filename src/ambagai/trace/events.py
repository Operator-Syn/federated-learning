"""What the log tells about the archive of the runs and about tracing the results."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from ambagai.logging.events import log_event

if TYPE_CHECKING:
    from ambagai.trace.archive import ArchiveResult
    from ambagai.trace.chapter import ChapterResult, TracedNumber
    from ambagai.trace.check import TraceResult

_LOG = logging.getLogger(__name__)


def log_archived(result: ArchiveResult) -> None:
    """Log what became of the runs of every experiment, and every run that nobody has.

    Args:
        result: what the archive command did.
    """
    for one in result.archived:
        log_event(
            _LOG,
            "runs_archived" if one.files else "archive_left",
            f"{one.experiment}: {one.runs} runs "
            + ("archived" if one.files else f"stay in the archive from before, because {one.left}"),
            experiment=one.experiment,
            runs=one.runs,
            files=[path.name for path in one.files],
            why_left=one.left,
        )
    if result.lost:
        log_event(
            _LOG,
            "runs_not_found",
            f"{len(result.lost)} runs that the results name could not be archived",
            level=logging.WARNING,
            runs={str(one.run.name): one.where.value for one in result.lost},
        )


def _in_words(result: TraceResult) -> str:
    """Say in one sentence what the trace check found."""
    wrong = {
        "results do not lead back to their runs": len(result.broken),
        "archives are not the ones that were listed": len(result.damaged_archives),
        "run folders have another summary than was listed": len(result.changed_summaries),
    }
    if not result.is_sound:
        return "; ".join(f"{count} {what}" for what, count in wrong.items() if count)
    if not result.passed:
        return f"{len(result.waiting)} outputs of the guide are not there"
    return "every result leads back to its runs"


def log_traced(result: TraceResult) -> None:
    """Log every output with the number of its runs, each problem, and the verdict.

    Args:
        result: what the trace check found.
    """
    for one in result.outputs:
        log_event(
            _LOG,
            "output_traced",
            f"{one.output.place}: {len(one.runs)} runs"
            + (f"; {len(one.problems)} problems" if one.problems else ""),
            level=logging.WARNING if one.problems else logging.INFO,
            output=one.output.place,
            files=list(one.output.files),
            runs=len(one.runs),
            made_from=one.output.without_runs or "runs",
            is_trial=one.output.is_trial,
            question=one.row.question if one.row else None,
            problems=one.problems,
        )
    log_event(
        _LOG,
        "results_traced",
        _in_words(result),
        level=logging.INFO if result.passed else logging.WARNING,
        passed=result.passed,
        small_version=result.is_small,
        outputs=len(result.outputs),
        broken=[one.output.place for one in result.broken],
        runs={where.name: count for where, count in result.runs.items()},
        waiting=[f"{row.folder}/{row.output}" for row in result.waiting],
        damaged_archives=list(result.damaged_archives),
        changed_summaries=list(result.changed_summaries),
        other_run_in_the_folder=[str(one.run.name) for one in result.doubles],
    )


def _log_number(one: TracedNumber) -> None:
    """Log one number of a text with every place that has it."""
    log_event(
        _LOG,
        "number_traced",
        f"line {one.number.line}: {one.number.text} is in {len(one.places)} places"
        if one.places
        else f"line {one.number.line}: {one.number.text} is in no result",
        level=logging.INFO if one.places or one.number.is_whole else logging.WARNING,
        number=one.number.text,
        line=one.number.line,
        around=one.number.around,
        places=[place.text for place in one.places],
    )


def log_chapter(result: ChapterResult) -> None:
    """Log every number of a text, and how many of them lead back to a result.

    Args:
        result: what was found out about the text.
    """
    for one in result.numbers:
        _log_number(one)
    log_event(
        _LOG,
        "chapter_traced",
        f"{result.file}: {len(result.found)} numbers found, {len(result.not_found)} not found, "
        f"{len(result.by_hand)} whole numbers to look at by hand",
        level=logging.WARNING if result.not_found else logging.INFO,
        file=result.file,
        found=len(result.found),
        not_found=[one.number.text for one in result.not_found],
        whole_numbers_to_look_at=[one.number.text for one in result.by_hand],
        left_out=dict(result.left_out),
        found_by_chance=result.by_chance,
    )
