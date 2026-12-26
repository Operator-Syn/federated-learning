"""Give a station that fails a second try, and let the round go on without it after that.

Yash, Dec 26, 2026: "retry once then skip then log". Every engine trains a station through
:func:`train_station`, so a failure means the same everywhere. The second try starts from the same
model, rows, seed and round number as the first. A passing problem, such as a moment without free
memory, therefore leaves the result exactly as if nothing had happened.

Only what goes wrong at a station is handled here. A mistake in the server's own part still stops
the run, and so does Ctrl+C, which Python does not count as an ordinary error.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from ambagai.logging.training_failures import FailedAttempt, describe_error
from ambagai.training.local import LocalUpdate

MAX_ATTEMPTS = 2


class RowCountError(ValueError):
    """A station trained on another number of rows than the server counted."""


@dataclass(frozen=True)
class StationTraining:
    """What became of one station's training in one round.

    Attributes:
        update: what the station sends back; None when every try failed.
        failures: the tries that failed, empty in a normal round.
    """

    update: LocalUpdate | None
    failures: tuple[FailedAttempt, ...] = ()


class AttemptLog:
    """The tries of one station in one round, kept in memory.

    An engine whose worker processes can die keeps them somewhere safer and overrides the methods.

    Attributes:
        failures: the tries that failed so far.
    """

    def __init__(self, failures: Iterable[FailedAttempt] = ()) -> None:
        """Start with the tries that already failed.

        Args:
            failures: earlier tries of the same station in the same round.
        """
        self.failures = list(failures)

    def begin(self) -> None:
        """Take note that a try starts."""

    def fail(self, failure: FailedAttempt) -> None:
        """Keep a failed try.

        Args:
            failure: the try.
        """
        self.failures.append(failure)

    def close(self) -> None:
        """Take note that no try follows."""


def _train_once(train: Callable[[], LocalUpdate], n_rows: int) -> LocalUpdate:
    """Train and check that the station used the rows the server counted.

    The averaging weights come from the server's counts, so an update from other rows would get
    the wrong weight.

    Args:
        train: trains the station from its starting point.
        n_rows: n(s) as the server knows it.

    Returns:
        The update.

    Raises:
        RowCountError: when the counts differ.
    """
    update = train()
    if update.n_rows != n_rows:
        raise RowCountError(
            f"trained on {update.n_rows} rows instead of {n_rows}; the prepared data changed "
            "during the run"
        )
    return update


def train_station(
    train: Callable[[], LocalUpdate], n_rows: int, attempts: AttemptLog | None = None
) -> StationTraining:
    """Train a station, once more when that fails.

    Args:
        train: trains the station. Every call must start from the same model, rows and random
            stream, because the second try has to give what the first would have given.
        n_rows: n(s) as the server knows it.
        attempts: where the tries are kept; in memory by default. Tries it already holds count.

    Returns:
        The update with the tries that failed before it, or no update when all of them failed.
    """
    attempts = attempts or AttemptLog()
    update = None
    while update is None and len(attempts.failures) < MAX_ATTEMPTS:
        attempts.begin()
        try:
            update = _train_once(train, n_rows)
        except Exception as error:  # noqa: BLE001 (whatever it is, the run has to go on)
            attempts.fail(describe_error(len(attempts.failures) + 1, error))
    attempts.close()
    return StationTraining(update, tuple(attempts.failures))
