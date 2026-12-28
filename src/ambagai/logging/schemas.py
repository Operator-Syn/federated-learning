"""The columns of the four per-round tables of a run folder (plan chapter 12).

================================ ====================================
file                             one row per
================================ ====================================
``rounds.parquet``               round
``station_rounds.parquet``       round and selected station
``mechanism_state.parquet``      round and station, all 47 of them
``training_failures.parquet``    failed try of a station to train
================================ ====================================

Stations are positions 0 to 46, the order of ``tiers.json``. A column marked ``nullable=False`` has
a value in every row; the others are empty where a run has nothing to say, for example the F3AST
columns in a baseline run. Missing numbers are stored as null, never as NaN, so they read back as
missing and repeat runs give the same bytes.
"""

from __future__ import annotations

import pyarrow as pa


def _always(name: str, kind: pa.DataType) -> pa.Field:
    """A column with a value in every row."""
    return pa.field(name, kind, nullable=False)


def _sometimes(name: str) -> pa.Field:
    """A number that is null where it does not apply or is not known."""
    return pa.field(name, pa.float64())


STATION_LIST = pa.list_(pa.int32())

# Filled in by every run, the baseline included.
_ROUND_FACTS = [
    _always("round", pa.int32()),
    _always("n_checked_in", pa.int32()),
    _always("checked_in", STATION_LIST),
    _always("available_all", STATION_LIST),
    _always("selected", STATION_LIST),
    _always("floor_set_size", pa.int32()),
    _always("floor_picks", STATION_LIST),
    _always("returned", STATION_LIST),
    _always("rejected", STATION_LIST),
    _always("aggregated", STATION_LIST),
    _always("timeouts", STATION_LIST),
    _always("unreachable", STATION_LIST),
    _always("failed", STATION_LIST),
    _always("duration", pa.float64()),
    _always("cum_time", pa.float64()),
]
# Null in a round whose validation score was not computed.
_VALIDATION_SCORES = [
    _sometimes("val_ba"),
    _sometimes("val_recall_below"),
    _sometimes("val_recall_usual"),
    _sometimes("val_recall_surge"),
    _sometimes("val_loss"),
    _sometimes("val_loss_weighted"),
]
ROUNDS = pa.schema(
    [
        *_ROUND_FACTS,
        *_VALIDATION_SCORES,
        _sometimes("h_r"),
        _sometimes("floor_deficit"),
        _always("weight_sum", pa.float64()),
        _always("model_change", pa.float64()),
    ]
)

STATION_ROUNDS = pa.schema(
    [
        _always("round", pa.int32()),
        _always("station", pa.int32()),
        _always("returned", pa.bool_()),
        _always("reason", pa.string()),
        _always("round_time", pa.float64()),
        _sometimes("train_loss"),
        _always("epoch_losses", pa.list_(pa.float64())),
        _sometimes("update_size"),
        _always("weight", pa.float64()),
    ]
)

# No rows in a run without failures. The text columns are empty, not null, where nothing applies.
TRAINING_FAILURES = pa.schema(
    [
        _always("round", pa.int32()),
        _always("station", pa.int32()),
        _always("attempt", pa.int32()),
        _always("kind", pa.string()),
        _always("error", pa.string()),
        _always("message", pa.string()),
        _always("outcome", pa.string()),
        _always("epochs_kept", pa.int32()),
    ]
)

# Per-station values a mechanism may report, in column order (SelectorState has the same names).
STATE_COLUMNS = ("rate", "queue", "probability", "score", "time_expected", "time_lowest")

MECHANISM_STATE = pa.schema(
    [
        _always("round", pa.int32()),
        _always("station", pa.int32()),
        *[_sometimes(name) for name in STATE_COLUMNS],
        _always("weight_sum", pa.float64()),
    ]
)
