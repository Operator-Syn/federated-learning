"""What a round loop reports about one round, and the checks on it before it is kept.

The loop reports each fact once. Everything that follows from the facts (who was unreachable, who
was late, whose update was averaged) is worked out here, so the tables cannot disagree with each
other.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import NoReturn

import numpy as np

from ambagai.logging.schemas import STATE_COLUMNS
from ambagai.logging.training_failures import FailedAttempt
from ambagai.selection.base import SelectorState
from ambagai.timing.round_time import slower_than_deadline


class RoundRecordError(ValueError):
    """A round's facts contradict each other or the run. The message names the round."""


@dataclass(frozen=True)
class RunFacts:
    """What holds for every round of a run and each round is checked against.

    Attributes:
        n_stations: how many stations the run has (47).
        n_rounds: T.
        deadline: D.
        sees_availability: the mechanism's flag of the same name.
        timeout_reachable: ``timing.timeout_reachable``; True drops the updates of late stations.
    """

    n_stations: int
    n_rounds: int
    deadline: float
    sees_availability: bool
    timeout_reachable: bool


@dataclass(frozen=True)
class ValidationScores:
    """Scores of the new global model on the pooled validation records. None means not computed.

    Attributes:
        ba: balanced accuracy (Eq 3.18).
        recall_below: share of the below-usual months found.
        recall_usual: share of the usual months found.
        recall_surge: share of the surge months found.
        loss: mean loss, every record counting the same.
        loss_weighted: mean loss with the class weights.
    """

    ba: float | None = None
    recall_below: float | None = None
    recall_usual: float | None = None
    recall_surge: float | None = None
    loss: float | None = None
    loss_weighted: float | None = None


@dataclass(frozen=True)
class RoundRecord:
    """The facts of round t. Stations are positions in the run's station order.

    Attributes:
        round: t, from 1.
        available: V(t), every station that was online, whether or not the mechanism may know.
        selected: S(t).
        returned: the selected stations that answered with a model, late ones included when late
            updates count.
        duration: RD(t), Eq 3.20.
        round_times: d(s, t) of every station.
        rejected: returned stations whose model held a value that is not a finite number, and was
            therefore left out of the average. Empty in a normal round.
        failures: the failed tries of every station that had one, in the order they happened.
        failed: stations that should have answered and were skipped, because every try failed. A
            station in ``failures`` and not here recovered. Empty in a normal round.
        train_loss: mean training loss per station that trained. NaN is allowed and stored as
            missing: a station without training rows has no loss.
        epoch_losses: the same for each local epoch, in order.
        update_sizes: how far the returned model of each station is from w(t), as one number
            (:func:`ambagai.models.params.distance`). Not a finite number for a rejected one.
        model_change: how far w(t + 1) is from w(t), measured the same way.
        state: what the mechanism reported (``Selector.state_for_log``).
        validation: scores of w(t + 1).
    """

    round: int
    available: Sequence[int]
    selected: Sequence[int]
    returned: Sequence[int]
    duration: float
    round_times: np.ndarray
    rejected: Sequence[int] = ()
    failures: Mapping[int, Sequence[FailedAttempt]] = field(default_factory=dict)
    failed: Sequence[int] = ()
    train_loss: Mapping[int, float] = field(default_factory=dict)
    epoch_losses: Mapping[int, Sequence[float]] = field(default_factory=dict)
    update_sizes: Mapping[int, float] = field(default_factory=dict)
    model_change: float = 0.0
    state: SelectorState = field(default_factory=SelectorState)
    validation: ValidationScores = field(default_factory=ValidationScores)


# ------------------------------------------------------------------------- what follows from it
def _within(stations: Sequence[int], allowed: set[int]) -> list[int]:
    """The stations that are also in ``allowed``, in ascending order."""
    return sorted(int(station) for station in stations if station in allowed)


def aggregated_stations(record: RoundRecord) -> list[int]:
    """Return A(t), the stations whose update was averaged: returned minus rejected.

    The participation rate (Eq 3.17) counts these.
    """
    return sorted(int(s) for s in set(record.returned) - set(record.rejected))


def unreachable_stations(record: RoundRecord) -> list[int]:
    """Return the selected stations that were offline, so their slot was wasted."""
    return sorted(int(s) for s in set(record.selected) - set(record.available))


def late_stations(record: RoundRecord, facts: RunFacts) -> list[int]:
    """Return the selected stations that were online but needed longer than D."""
    late = set(np.flatnonzero(slower_than_deadline(record.round_times, facts.deadline)).tolist())
    return _within(record.selected, set(record.available) & late)


# --------------------------------------------------------------------------------------- checks
def _refuse(record: RoundRecord, problem: str) -> NoReturn:
    """Raise :class:`RoundRecordError` for this round."""
    raise RoundRecordError(f"round {record.round}: {problem}")


def _check_stations(record: RoundRecord, facts: RunFacts) -> None:
    """Check that every station list holds different stations of this run."""
    lists = {
        "available": record.available,
        "selected": record.selected,
        "returned": record.returned,
        "rejected": record.rejected,
        "failures": list(record.failures),
        "failed": record.failed,
        "train_loss": list(record.train_loss),
        "epoch_losses": list(record.epoch_losses),
        "update_sizes": list(record.update_sizes),
        "weights": list(record.state.get("weights", {})),
        "floor_picks": record.state.get("floor_picks", ()),
    }
    for name, stations in lists.items():
        if len(set(stations)) != len(stations):
            _refuse(record, f"{name} lists a station twice: {list(stations)}")
        if not set(stations) <= set(range(facts.n_stations)):
            _refuse(record, f"{name} has a station outside 0 to {facts.n_stations - 1}")


def _check_who_answered(record: RoundRecord, facts: RunFacts) -> None:
    """Check returned, failed and rejected against who was selected, online and late.

    A station answers when it was selected and online, except that a late one does not when late
    updates are dropped (Ch3 3.4.1), and one whose training failed does not either.
    """
    answering = set(record.selected) & set(record.available)
    if facts.timeout_reachable:
        answering -= set(late_stations(record, facts))
    if not set(record.failures) <= answering:
        _refuse(record, f"stations {sorted(record.failures)} failed, but not all of them trained")
    if not set(record.failed) <= set(record.failures):
        _refuse(record, f"stations {sorted(record.failed)} were skipped without a failed try")
    answering -= set(record.failed)
    if set(record.returned) != answering:
        _refuse(
            record,
            f"stations {sorted(record.returned)} are recorded as returned, but the selected "
            f"stations that could answer are {sorted(answering)}",
        )
    if not set(record.rejected) <= set(record.returned):
        _refuse(record, f"rejected stations {sorted(record.rejected)} did not all return")


def _check_mechanism(record: RoundRecord, facts: RunFacts) -> None:
    """Check whose weights and floor picks these are, and that arrays cover every station."""
    selected = set(record.selected)
    if not set(record.state.get("weights", {})) <= selected:
        _refuse(record, "a station that was not selected has an aggregation weight")
    if not set(record.state.get("floor_picks", ())) <= selected:
        _refuse(record, "a floor pick was not selected")
    for name in STATE_COLUMNS:
        values = record.state.get(name)
        if values is not None and np.shape(values) != (facts.n_stations,):
            _refuse(record, f"{name} needs one value for each of {facts.n_stations} stations")


def _check_times(record: RoundRecord, facts: RunFacts) -> None:
    """Check the round times and that the round lasted from 0 to D."""
    if np.shape(record.round_times) != (facts.n_stations,):
        _refuse(record, f"round_times needs one time for each of {facts.n_stations} stations")
    if not np.isfinite(record.round_times).all():
        _refuse(record, "round_times holds a value that is not a finite number")
    if not (math.isfinite(record.duration) and 0 <= record.duration <= facts.deadline):
        _refuse(record, f"duration {record.duration} is not between 0 and D = {facts.deadline}")


def check_round(record: RoundRecord, facts: RunFacts) -> None:
    """Stop when a round cannot have happened as reported.

    A wrong row found after the experiments would mean running them again, so it is found here.

    Args:
        record: the round.
        facts: the run it belongs to.

    Raises:
        RoundRecordError: on the first contradiction.
    """
    _check_stations(record, facts)
    _check_times(record, facts)
    _check_who_answered(record, facts)
    _check_mechanism(record, facts)
