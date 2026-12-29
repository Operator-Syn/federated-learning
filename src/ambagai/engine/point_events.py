"""What a run logs about its saved points: each one written, refused or gone on from."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from ambagai.logging.events import log_event
from ambagai.logging.training_failures import without_folders

_LOG = logging.getLogger(__name__)


def log_saved(after_round: int, reason: str, size: int, seconds: float) -> None:
    """Log a point that was written.

    Args:
        after_round: the last round in it.
        reason: why it was written now.
        size: bytes of the file. It is a compressed file, so the size belongs to this computer.
        seconds: how long it took.
    """
    log_event(
        _LOG,
        "point_saved",
        f"saved a point after round {after_round}",
        clock={"seconds": seconds, "bytes": size},
        after_round=after_round,
        reason=reason,
    )


def warn_not_saved(after_round: int, error: OSError) -> None:
    """Warn that the disk refused a point. The run goes on.

    Args:
        after_round: the last round it would have held.
        error: what the system said.
    """
    log_event(
        _LOG,
        "point_not_saved",
        f"could not save a point after round {after_round} ({without_folders(str(error))}); the "
        "run goes on, but if it is stopped it has to do more rounds again",
        level=logging.WARNING,
        after_round=after_round,
        error_type=type(error).__name__,
    )


def warn_refused(name: str, reason: str) -> None:
    """Warn that a saved point of an earlier try is not used, and is deleted.

    Args:
        name: the file, which names the round.
        reason: why, in a few words.
    """
    log_event(
        _LOG,
        "point_refused",
        f"did not go on from the saved point {name}: {reason}",
        level=logging.WARNING,
        file=name,
        reason=reason,
    )


def log_continued(this_time: Mapping[str, Any], n_rounds: int) -> None:
    """Log that the run goes on from a saved point.

    Args:
        this_time: the round it goes on after, and which try saved it when.
        n_rounds: T.
    """
    after_round, saved_by = this_time["after_round"], this_time["saved_by_try"]
    log_event(
        _LOG,
        "run_continued",
        f"goes on after round {after_round} of {n_rounds}, saved by try {saved_by}; the log of the "
        "rounds before is in earlier_tries",
        clock={"saved_at": this_time["saved_at"]},
        after_round=after_round,
        rounds=n_rounds,
        saved_by_try=saved_by,
    )
