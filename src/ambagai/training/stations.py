"""Read the prepared data into what a run trains and scores on (plan chapters 02 and 05).

A run needs each station's training rows, the pooled validation rows and the pooled test rows. The
model decides the view: ``flat`` is one row of features (MLP) and ``sequence`` is one table of
months plus the features that do not change by month (LSTM). Both views have the same rows in the
same order, tied together by ``row_id``.

Stations are positions everywhere: 0 is the first station id in sorted order, the same order as the
columns of the availability matrix.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ambagai.availability.tiers import zero_allocation_shares
from ambagai.models.inputs import InputKind, InputShape
from ambagai.training.events import log_run_data
from ambagai.training.examples import Examples
from ambagai.training.prepared import PreparedDataError, PreparedFiles, read_json

# Turns a table of prepared rows into the arrays of one input view.
View = Callable[[pd.DataFrame], tuple[NDArray[np.float32], ...]]


@dataclass(frozen=True)
class PooledExamples:
    """Rows of all stations in one table, with the station each row belongs to.

    Attributes:
        examples: the rows.
        stations: the station's position per row.
    """

    examples: Examples
    stations: NDArray[np.int64]


@dataclass(frozen=True)
class RunData:
    """Everything a run reads from the prepared data.

    Attributes:
        station_ids: every station, sorted; its index is the station's position.
        train: training rows per station, in position order.
        validation: pooled validation rows, scored every round.
        test: pooled test rows, scored once after the last round.
        shares: zero-allocation share per station, for the tiers.
    """

    station_ids: tuple[str, ...]
    train: tuple[Examples, ...]
    validation: PooledExamples
    test: PooledExamples
    shares: pd.DataFrame

    @property
    def n_train(self) -> NDArray[np.int64]:
        """n(s), training rows per station, in position order."""
        return np.array([station.n_rows for station in self.train], dtype=np.int64)


# ------------------------------------------------------------------------------------ the two views
def flat_view(files: PreparedFiles) -> View:
    """Build the function that takes the flat features out of a table of rows.

    Args:
        files: the prepared files.

    Returns:
        A function giving ``(features,)``, one row per example.
    """
    columns = read_json(files.meta)["flat_features"]
    return lambda rows: (rows[columns].to_numpy(dtype=np.float32),)


def _positions_of(row_ids: NDArray[np.int64], wanted: NDArray[np.int64]) -> NDArray[np.intp]:
    """Find where each wanted row id stands in a list of unique row ids.

    Args:
        row_ids: the ids to search, each appearing once, in any order.
        wanted: the ids to find.

    Returns:
        One index into ``row_ids`` per wanted id.

    Raises:
        PreparedDataError: when an id is not there.
    """
    found = pd.Index(row_ids).get_indexer(pd.Index(wanted))
    if (found < 0).any():
        raise PreparedDataError(
            f"{int((found < 0).sum())} rows have no entry in the sequence file; "
            "run `ambagai data build --force`"
        )
    return found


def sequence_view(files: PreparedFiles) -> View:
    """Build the function that looks up the months and the fixed features of a table of rows.

    Args:
        files: the prepared files.

    Returns:
        A function giving ``(sequence, static)``, one entry per example.
    """
    with np.load(files.sequence, allow_pickle=False) as stored:
        sequence, static, row_ids = stored["sequence"], stored["static"], stored["row_id"]

    def view(rows: pd.DataFrame) -> tuple[NDArray[np.float32], ...]:
        """Pick the entries of ``rows`` by their row id."""
        at = _positions_of(row_ids, rows["row_id"].to_numpy())
        return sequence[at], static[at]

    return view


# Model input kind -> how to get that view. A new kind of input is one more entry here.
_VIEWS: dict[InputKind, Callable[[PreparedFiles], View]] = {
    "flat": flat_view,
    "sequence": sequence_view,
}


# --------------------------------------------------------------------------------------- the tables
def read_input_shape(files: PreparedFiles) -> InputShape:
    """Read how wide the model's inputs are, which is all a model needs to be built.

    Args:
        files: the prepared files.

    Returns:
        The input sizes of both views.
    """
    return InputShape.from_feature_meta(read_json(files.meta))


def _examples(name: str, rows: pd.DataFrame, view: View) -> Examples:
    """Turn a table of prepared rows into examples.

    Args:
        name: what the rows are, used in error messages.
        rows: the table, with ``y`` and the feature columns.
        view: how the model takes its inputs.

    Returns:
        The inputs and labels.
    """
    return Examples(name, view(rows), rows["y"].to_numpy(dtype=np.int64))


def _pooled(name: str, path: Path, station_ids: Sequence[str], view: View) -> PooledExamples:
    """Read one pooled table.

    Args:
        name: what the rows are, for messages.
        path: the Parquet file.
        station_ids: every station, sorted.
        view: how the model takes its inputs.

    Returns:
        The rows with the station position of each.

    Raises:
        PreparedDataError: when a row belongs to a station that is not in the list.
    """
    rows = pd.read_parquet(path)
    stations = pd.Index(station_ids).get_indexer(pd.Index(rows["station_id"]))
    if (stations < 0).any():
        raise PreparedDataError(f"{path} has rows of a station that has no training data")
    return PooledExamples(_examples(name, rows, view), stations.astype(np.int64))


def _without_id(error: Exception, station_id: str, position: int) -> str:
    """Say what is wrong with a station's rows by its position, as everywhere in a run's log.

    Args:
        error: what went wrong; its text can hold the id, also as a part of a file's path.
        station_id: the station.
        position: its place among all stations, counted from 0.

    Returns:
        The text without the id.
    """
    return (
        f"the training rows of station {position} (counted from 0 in the order of their folders) "
        f"cannot be used: {str(error).replace(station_id, f'station {position}')}; "
        "run `ambagai data build --force`"
    )


def _station_rows(
    files: PreparedFiles, view: View, station_ids: Sequence[str], position: int
) -> Examples:
    """Read the training rows of one station through a view that is already built.

    Args:
        files: the prepared files.
        view: how the model takes its inputs.
        station_ids: every station, sorted.
        position: which of them.

    Returns:
        Its training rows.

    Raises:
        PreparedDataError: when they are missing, damaged or cannot be trained on.
    """
    station_id = station_ids[position]
    try:
        rows = pd.read_parquet(files.clients / station_id / "train.parquet")
        return _examples(station_id, rows, view)
    except (OSError, ValueError) as error:
        # Without the first error, whose text and traceback name the station's id.
        raise PreparedDataError(_without_id(error, station_id, position)) from None


def read_station_ids(files: PreparedFiles) -> tuple[str, ...]:
    """Read which stations the prepared data holds.

    Args:
        files: the prepared files, already checked.

    Returns:
        Every station id, sorted; the index of an id is the station's position. They are sorted
        here and not taken as stored, because the availability matrix is sorted too.
    """
    return tuple(sorted(read_json(files.client_manifest)["n_train"]))


def read_zero_shares(files: PreparedFiles) -> pd.DataFrame:
    """Read how often each station got no allocation, which decides its tier (Ch3 3.3.4).

    Args:
        files: the prepared files, already checked.

    Returns:
        One row per station, from ``zero_allocation_shares``.
    """
    window = pd.read_parquet(files.window, columns=["station_id", "is_zero_allocation"])
    return zero_allocation_shares(window)


def load_station(files: PreparedFiles, input_kind: InputKind, position: int) -> Examples:
    """Read one station's own training rows and nothing of any other station.

    Args:
        files: the prepared files, already checked.
        input_kind: the model's ``input_kind``, ``flat`` or ``sequence``.
        position: the station's place among all stations, counted from 0.

    Returns:
        Its training rows in the view the model takes.

    Raises:
        PreparedDataError: when the files do not belong together, or the rows cannot be used.
    """
    return _station_rows(files, _VIEWS[input_kind](files), read_station_ids(files), position)


def load_run_data(files: PreparedFiles, input_kind: InputKind) -> RunData:
    """Read the training, validation and test rows in the view the model takes.

    Args:
        files: the prepared files, already checked.
        input_kind: the model's ``input_kind``, ``flat`` or ``sequence``.

    Returns:
        The run's data, with the stations in sorted order.

    Raises:
        PreparedDataError: when the files do not belong together, or the rows of a station cannot be
            used.
        ExamplesError: when a pooled validation or test row cannot be used.
    """
    view = _VIEWS[input_kind](files)
    station_ids = read_station_ids(files)
    train = tuple(_station_rows(files, view, station_ids, i) for i in range(len(station_ids)))
    data = RunData(
        station_ids=station_ids,
        train=train,
        validation=_pooled("validation", files.clients / "pooled_val.parquet", station_ids, view),
        test=_pooled("pooled test", files.clients / "pooled_test.parquet", station_ids, view),
        shares=read_zero_shares(files),
    )
    log_run_data(data, input_kind)
    return data
