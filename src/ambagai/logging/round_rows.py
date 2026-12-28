"""Turn one round's record into rows of the four tables in :mod:`ambagai.logging.schemas`."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

from ambagai.logging.round_record import (
    RoundRecord,
    RunFacts,
    ValidationScores,
    aggregated_stations,
    late_stations,
    unreachable_stations,
)
from ambagai.logging.schemas import STATE_COLUMNS
from ambagai.logging.training_failures import Outcome

Row = dict[str, object]

# What can become of a selected station's update, see _reason.
REASONS = ("ok", "unavailable", "timeout", "failed", "rejected")


def _number(value: float | None) -> float | None:
    """Return a plain float, or None for a missing value or one that is not a finite number."""
    if value is None or not math.isfinite(value):
        return None
    return float(value)


def _stations(stations: Iterable[int]) -> list[int]:
    """Return stations as plain integers in ascending order."""
    return sorted(int(station) for station in stations)


def _weight_sum(record: RoundRecord) -> float:
    """Add up the aggregation weights: 1 for FedAvg, 0 when nothing was averaged."""
    return math.fsum(record.state.get("weights", {}).values())


# --------------------------------------------------------------------------------- rounds.parquet
def _score_columns(scores: ValidationScores) -> Row:
    """The validation columns; null where a score was not computed."""
    return {
        "val_ba": _number(scores.ba),
        "val_recall_below": _number(scores.recall_below),
        "val_recall_usual": _number(scores.recall_usual),
        "val_recall_surge": _number(scores.recall_surge),
        "val_loss": _number(scores.loss),
        "val_loss_weighted": _number(scores.loss_weighted),
    }


def round_row(record: RoundRecord, facts: RunFacts, cum_time: float) -> Row:
    """Build the round's row of ``rounds.parquet``.

    Args:
        record: the round.
        facts: the run it belongs to.
        cum_time: simulated time from the start of the run to the end of this round.

    Returns:
        One value per column.
    """
    available = _stations(record.available)
    return {
        "round": record.round,
        "n_checked_in": len(available),
        # What the mechanism could see, beside who was really online.
        "checked_in": available if facts.sees_availability else [],
        "available_all": available,
        "selected": _stations(record.selected),
        "floor_set_size": int(record.state.get("floor_set_size", 0)),
        "floor_picks": _stations(record.state.get("floor_picks", ())),
        "returned": _stations(record.returned),
        "rejected": _stations(record.rejected),
        "aggregated": aggregated_stations(record),
        "timeouts": late_stations(record, facts),
        "unreachable": unreachable_stations(record),
        "failed": _stations(record.failed),
        "duration": float(record.duration),
        "cum_time": cum_time,
        **_score_columns(record.validation),
        "h_r": _number(record.state.get("h_r")),
        "floor_deficit": _number(record.state.get("floor_deficit")),
        "weight_sum": _weight_sum(record),
        "model_change": float(record.model_change),
    }


# ------------------------------------------------------------------------- station_rounds.parquet
def _reason(station: int, record: RoundRecord) -> str:
    """Say what became of a selected station's update.

    Args:
        station: a selected station.
        record: the round.

    Returns:
        ``ok`` (averaged), ``rejected`` (came back unusable), ``failed`` (could not train),
        ``unavailable`` (offline) or ``timeout`` (online but too late, only when late updates are
        dropped).
    """
    if station in record.failed:
        return "failed"
    if station in record.rejected:
        return "rejected"
    if station in record.returned:
        return "ok"
    return "timeout" if station in record.available else "unavailable"


def station_rows(record: RoundRecord) -> list[Row]:
    """Build one row of ``station_rounds.parquet`` per selected station.

    Args:
        record: the round.

    Returns:
        The rows in ascending station order; none when nobody was selected. A station whose update
        was not averaged has weight 0.
    """
    weights = record.state.get("weights", {})
    return [
        {
            "round": record.round,
            "station": station,
            "returned": station in record.returned,
            "reason": _reason(station, record),
            "round_time": float(record.round_times[station]),
            "train_loss": _number(record.train_loss.get(station)),
            "epoch_losses": [_number(loss) for loss in record.epoch_losses.get(station, ())],
            "update_size": _number(record.update_sizes.get(station)),
            "weight": float(weights.get(station, 0.0)),
        }
        for station in _stations(record.selected)
    ]


# ---------------------------------------------------------------------- training_failures.parquet
def failure_outcome(record: RoundRecord, station: int) -> Outcome:
    """Say what followed after a station's training failed.

    Args:
        record: the round.
        station: a station with at least one failed try.

    Returns:
        ``skipped`` when every try failed, otherwise ``recovered``.
    """
    return "skipped" if station in record.failed else "recovered"


def failure_rows(record: RoundRecord) -> list[Row]:
    """Build one row of ``training_failures.parquet`` per failed try.

    Args:
        record: the round.

    Returns:
        The rows by station and try; none in a normal round.
    """
    return [
        {
            "round": record.round,
            "station": station,
            "attempt": failure.attempt,
            "kind": failure.kind,
            "error": failure.error,
            "message": failure.message,
            "outcome": failure_outcome(record, station),
            "epochs_kept": failure.epochs_kept,
        }
        for station in _stations(record.failures)
        for failure in record.failures[station]
    ]


# ------------------------------------------------------------------------ mechanism_state.parquet
def _state_value(record: RoundRecord, column: str, station: int) -> float | None:
    """One station's value of one state column, or None when the mechanism has no such value."""
    values: np.ndarray | None = record.state.get(column)
    return None if values is None else _number(values[station])


def state_rows(record: RoundRecord, facts: RunFacts) -> list[Row]:
    """Build one row of ``mechanism_state.parquet`` per station.

    Args:
        record: the round.
        facts: the run it belongs to.

    Returns:
        The rows in station order. The baseline keeps no state, so only its weight sum is filled.
    """
    weight_sum = _weight_sum(record)
    return [
        {
            "round": record.round,
            "station": station,
            **{column: _state_value(record, column, station) for column in STATE_COLUMNS},
            "weight_sum": weight_sum,
        }
        for station in range(facts.n_stations)
    ]
