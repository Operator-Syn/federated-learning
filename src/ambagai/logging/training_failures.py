"""What a run records about a station whose training failed (plan chapters 09 and 12).

A station that fails tries once more in the same round and is skipped when that fails too. Every
failed try is kept as one :class:`FailedAttempt`, whichever engine ran it, so that a problem can be
understood after the run and never hides in the results.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from traceback import format_exception
from typing import Literal

from ambagai.logging.events import log_event
from ambagai.logging.plain_values import hide_home

_LOG = logging.getLogger(__name__)

# What went wrong: the training raised an error, its worker process ended, or it never finished.
FailureKind = Literal["error", "worker_died", "no_answer"]
# What followed: the second try worked, or both failed and the round went on without the station.
Outcome = Literal["recovered", "skipped"]


@dataclass(frozen=True)
class FailedAttempt:
    """One failed try of a station to train.

    Attributes:
        attempt: which try it was, from 1.
        kind: what went wrong.
        message: the error's own text without folder names, or a fixed sentence for the other
            kinds. The same failure gives the same message on every engine and computer.
        error: the class of the error; empty for the other kinds.
        details: the traceback without folder names. It is for ``log.txt`` only, because it
            differs between engines.
        epochs_kept: how many finished epochs the next try took over instead of repeating them; 0
            when it started from the beginning or no try followed.
        point_problem: why a saved point could not be used, in a few words; empty when nothing went
            wrong with it.
    """

    attempt: int
    kind: FailureKind
    message: str
    error: str = ""
    details: str = ""
    epochs_kept: int = 0
    point_problem: str = ""


@dataclass(frozen=True)
class FailureCounts:
    """How often stations failed in a run.

    Attributes:
        attempts: tries that failed.
        recovered: trainings whose second try worked.
        skipped: trainings whose tries all failed, so that a round went on without the station.
    """

    attempts: int = 0
    recovered: int = 0
    skipped: int = 0


# A path in a text, up to its last part. In quotes a folder name may have spaces. "~" stands for the
# home folder.
_FOLDERS = re.compile(
    r"""(?<=['"])(?:~[\\/]+|(?:[A-Za-z]:)?[\\/]+[^\\/'"\n]+[\\/]+)(?:[^\\/'"\n]+[\\/]+)*"""
    r"""|(?<![\w.'"\\/:~])(?:~[\\/]+|(?:[A-Za-z]:)?[\\/]+[^\\/'"\s]+[\\/]+)(?:[^\\/'"\s]+[\\/]+)*"""
)


def without_folders(text: str) -> str:
    """Cut every file path in a text down to the file's name.

    A folder name can hold the name of a person or a computer, and it differs between computers.

    Args:
        text: any text, for example an error message.

    Returns:
        The text with ``/home/someone/data/x.parquet`` as ``x.parquet``. The home folder itself,
        which ends in a person's name, becomes ``~``.
    """
    return _FOLDERS.sub("", hide_home(text))


def describe_error(attempt: int, error: Exception) -> FailedAttempt:
    """Record a try that ended in an error.

    Args:
        attempt: which try it was.
        error: what was raised, with its traceback.

    Returns:
        The record.
    """
    return FailedAttempt(
        attempt=attempt,
        kind="error",
        message=without_folders(str(error)),
        error=type(error).__name__,
        details=without_folders("".join(format_exception(error))),
    )


# ------------------------------------------------------------------------------- what the log says
def _start_of_the_next(failure: FailedAttempt) -> str:
    """Say where the try after a failed one began, when that needs saying.

    Args:
        failure: the failed try.

    Returns:
        A short text in brackets, or nothing.
    """
    if failure.epochs_kept:
        return f" (continued after epoch {failure.epochs_kept})"
    if failure.point_problem:
        return f" (started again, the saved point was not used: {failure.point_problem})"
    return ""


def warn_failures(
    round_number: int,
    failures: Mapping[int, Sequence[FailedAttempt]],
    skipped: Collection[int],
) -> None:
    """Warn about every try that failed in a round, and say what followed.

    The log also gets the traceback, so that the cause can be found after the run.

    Args:
        round_number: t.
        failures: the failed tries by station position.
        skipped: the stations whose tries all failed.
    """
    for station in sorted(failures):
        last = "skipped in this round" if station in skipped else "the next try worked"
        ends = ["trying again"] * (len(failures[station]) - 1) + [last]
        for failure, end in zip(failures[station], ends, strict=True):
            reason = ": ".join(filter(None, [failure.error, failure.message]))
            log_event(
                _LOG,
                "training_failed",
                f"round {round_number}: station {station}, try {failure.attempt} failed "
                f"({reason}); {end}{_start_of_the_next(failure)}",
                level=logging.WARNING,
                round=round_number,
                station=station,
                attempt=failure.attempt,
                kind=failure.kind,
                error_type=failure.error,
                followed_by=end,
                epochs_kept=failure.epochs_kept,
                point_problem=failure.point_problem,
                details=failure.details,
            )


def warn_skipped(counts: FailureCounts) -> None:
    """Warn at the end of a run that stations were skipped.

    Args:
        counts: how often stations failed.
    """
    if counts.skipped == 0:
        return
    log_event(
        _LOG,
        "stations_were_skipped",
        f"{counts.skipped} times a round went on without a station whose training failed twice "
        "(see training_failures.parquet); find the cause and repeat this run before its numbers "
        "are used",
        level=logging.WARNING,
        failed_attempts=counts.attempts,
        recovered=counts.recovered,
        skipped=counts.skipped,
    )
