"""What a run logs about its data and about pooled training.

Stations are positions here, never ids: position 0 is the first station id in sorted order. The
rules are in ``docs/plan/12-logging-outputs-reporting.md``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from ambagai.config import registry as reg
from ambagai.config.schema import TrainConfig
from ambagai.data.labels import CLASS_NAMES
from ambagai.logging.events import log_event
from ambagai.logging.fingerprint import fingerprint
from ambagai.logging.summaries import spread
from ambagai.models.params import params_hash
from ambagai.training.examples import Examples

if TYPE_CHECKING:
    from ambagai.models.inputs import InputKind
    from ambagai.training.centralized import CentralizedRun, EpochRecord
    from ambagai.training.prepared import PreparedFiles
    from ambagai.training.stations import RunData

_LOG = logging.getLogger(__name__)


# ------------------------------------------------------------------------------------ small helpers
def level_counts(labels: np.ndarray) -> list[int]:
    """Count the rows of each demand level, in the order of ``CLASS_NAMES``."""
    return np.bincount(labels, minlength=len(CLASS_NAMES)).tolist()


def _fingerprint_of(examples: Examples) -> str:
    """Return one code for the inputs and the labels of a set of records."""
    return fingerprint(*examples.inputs, examples.labels)


# ---------------------------------------------------------------------------------- the run's data
def log_prepared_data(files: PreparedFiles) -> None:
    """Log which finished build the run reads.

    Args:
        files: the prepared files, after every check on them passed.
    """
    log_event(
        _LOG,
        "prepared_data_checked",
        f"the prepared data {files.feature_hash} is complete and unchanged since its build",
        feature_hash=files.feature_hash,
        checked=[manifest.name for manifest in files.stage_manifests],
    )


def _stations_lacking(levels: np.ndarray) -> dict[str, list[int]]:
    """List, for each level, the stations without a training row of it.

    Such a station cannot teach the model that level, which matters when few others are online.

    Args:
        levels: rows per station and level.

    Returns:
        Level name to station positions.
    """
    return {
        name: np.flatnonzero(levels[:, code] == 0).tolist() for code, name in enumerate(CLASS_NAMES)
    }


def _warn_without_rows(n_train: np.ndarray) -> None:
    """Warn about stations without training rows, whose updates count for nothing."""
    empty = np.flatnonzero(n_train == 0)
    if empty.size:
        log_event(
            _LOG,
            "stations_without_training_rows",
            f"{empty.size} stations have no training rows, so their updates have no weight",
            level=logging.WARNING,
            stations=empty,
        )


def log_run_data(data: RunData, input_kind: InputKind) -> None:
    """Log what the run trains on and is scored on, station by station.

    Args:
        data: the run's data. It is only read.
        input_kind: how the model takes its inputs.
    """
    levels = np.array([level_counts(station.labels) for station in data.train])
    log_event(
        _LOG,
        "run_data_loaded",
        f"{len(data.train)} stations with {data.n_train.sum():,} training rows; "
        f"{data.validation.examples.n_rows:,} validation and {data.test.examples.n_rows:,} "
        "test rows",
        input_kind=input_kind,
        stations=len(data.train),
        level_names=CLASS_NAMES,
        training_rows=spread(data.n_train),
        training_levels=levels.sum(axis=0),
        training_levels_by_station=levels,
        stations_lacking_a_level=_stations_lacking(levels),
        validation_levels=level_counts(data.validation.examples.labels),
        test_levels=level_counts(data.test.examples.labels),
        fingerprints={
            "training": fingerprint(
                *(array for station in data.train for array in (*station.inputs, station.labels))
            ),
            "validation": _fingerprint_of(data.validation.examples),
            "test": _fingerprint_of(data.test.examples),
        },
    )
    _warn_without_rows(data.n_train)


def log_class_weights(data: RunData, config: TrainConfig) -> None:
    """Log how much each demand level counts in the loss of every station.

    A station works its weights out by itself while it trains, from its own labels. They are worked
    out here once more, the same way, because a very large weight explains a jumpy station.

    Args:
        data: the run's data. It is only read.
        config: the ``train`` section.
    """
    weigh = reg.CLASS_WEIGHTINGS[config.class_weights].resolve()
    weights = np.array([weigh(station.labels) for station in data.train])
    largest = np.unravel_index(weights.argmax(), weights.shape)
    log_event(
        _LOG,
        "class_weights_set",
        f"class weights ({config.class_weights}); the largest is {weights[largest]:.1f}, for "
        f"{CLASS_NAMES[int(largest[1])]} at station {largest[0]}",
        option=config.class_weights,
        loss_divided_by=config.loss_reduction,
        level_names=CLASS_NAMES,
        weights_by_station=weights,
    )


# --------------------------------------------------------------------------------- pooled training
def log_pooled_start(pooled: Examples, config: TrainConfig, epochs: int) -> None:
    """Log what the pooled reference training starts with.

    Args:
        pooled: the training records of all stations together.
        config: the ``train`` section.
        epochs: how many epochs it trains.
    """
    log_event(
        _LOG,
        "pooled_training_started",
        f"training on {pooled.n_rows:,} pooled rows for {epochs} epochs",
        rows=pooled.n_rows,
        level_names=CLASS_NAMES,
        levels=level_counts(pooled.labels),
        epochs=epochs,
        settings=config.model_dump(),
        fingerprint=_fingerprint_of(pooled),
    )


def log_pooled_epoch(record: EpochRecord, seconds: float) -> None:
    """Log one epoch of the pooled reference training.

    Args:
        record: the epoch's loss and scores.
        seconds: how long the epoch and its scoring took.
    """
    log_event(
        _LOG,
        "pooled_epoch_finished",
        f"epoch {record.epoch}: loss {record.train_loss:.4f}, "
        f"balanced accuracy {record.train_ba:.3f} in training, {record.val_ba:.3f} in validation",
        clock={"seconds": seconds},
        epoch=record.epoch,
        train_loss=record.train_loss,
        train_ba=record.train_ba,
        val_ba=record.val_ba,
    )


def log_pooled_end(run: CentralizedRun, seconds: float) -> None:
    """Log how the pooled reference training ended.

    Args:
        run: its last weights and its curve.
        seconds: how long all epochs took.
    """
    best = max(run.epochs, key=lambda record: record.val_ba, default=None)
    log_event(
        _LOG,
        "pooled_training_finished",
        f"pooled training finished after {len(run.epochs)} epochs",
        clock={"seconds": seconds},
        epochs=len(run.epochs),
        best_epoch=best.epoch if best else None,
        best_val_ba=best.val_ba if best else None,
        weights_sha256=params_hash(run.params),
    )
