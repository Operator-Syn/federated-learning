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
from pathlib import Path
from traceback import format_exception
from typing import Literal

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
    """

    attempt: int
    kind: FailureKind
    message: str
    error: str = ""
    details: str = ""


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


def _home_spellings() -> tuple[str, ...]:
    """List the ways a message can write the home folder.

    Windows writes a path with backslashes, a program may write it with forward slashes, and an
    error message in quotes doubles each backslash. Elsewhere all three are the same.

    Returns:
        The spellings.
    """
    home = Path.home()
    return (str(home).replace("\\", "\\\\"), str(home), home.as_posix())


def without_folders(text: str) -> str:
    """Cut every file path in a text down to the file's name.

    A folder name can hold the name of a person or a computer, and it differs between computers.

    Args:
        text: any text, for example an error message.

    Returns:
        The text with ``/home/someone/data/x.parquet`` as ``x.parquet``. The home folder itself,
        which ends in a person's name, becomes ``~``.
    """
    for home in _home_spellings():
        text = text.replace(home, "~")
    return _FOLDERS.sub("", text)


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
def warn_failures(
    log: logging.Logger,
    round_number: int,
    failures: Mapping[int, Sequence[FailedAttempt]],
    skipped: Collection[int],
) -> None:
    """Say in the run's log and on the screen what failed in a round and what followed.

    The log also gets the details, so that the cause can be found after the run.

    Args:
        log: the run's own log.
        round_number: t.
        failures: the failed tries by station position.
        skipped: the stations whose tries all failed.
    """
    for station in sorted(failures):
        last = "skipped in this round" if station in skipped else "the next try worked"
        ends = ["trying again"] * (len(failures[station]) - 1) + [last]
        for failure, end in zip(failures[station], ends, strict=True):
            reason = ": ".join(filter(None, [failure.error, failure.message]))
            line = (
                f"round {round_number}: station {station}, try {failure.attempt} failed "
                f"({reason}); {end}"
            )
            log.warning("%s", "\n".join(filter(None, [line, failure.details.rstrip()])))
            _LOG.warning("%s", line)


def warn_skipped(log: logging.Logger, counts: FailureCounts) -> None:
    """Say at the end of a run that stations were skipped, in its log and on the screen.

    Args:
        log: the run's own log.
        counts: how often stations failed.
    """
    if counts.skipped == 0:
        return
    line = (
        f"{counts.skipped} times a round went on without a station whose training failed twice "
        "(see training_failures.parquet); find the cause and repeat this run before its numbers "
        "are used"
    )
    log.warning(line)
    _LOG.warning(line)
