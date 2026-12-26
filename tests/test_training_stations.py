"""Reading the prepared data into training, validation and test rows (T-ENG-02)."""

from __future__ import annotations

import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ambagai.training.prepared import (
    PreparedDataError,
    PreparedFiles,
    find_prepared_data,
    read_json,
)
from ambagai.training.stations import (
    flat_view,
    load_run_data,
    load_station,
    read_input_shape,
    sequence_view,
)
from tests.small_dataset import small_config


@pytest.fixture
def files(small_dataset: Path) -> PreparedFiles:
    """The checked files of the small dataset."""
    return find_prepared_data(small_config(small_dataset), small_dataset)


def test_stations_are_sorted_and_hold_their_own_rows(files: PreparedFiles) -> None:
    """Position s is the s-th station id, with that station's rows and labels in file order."""
    data = load_run_data(files, "flat")
    assert data.station_ids == tuple(sorted(data.station_ids)) and len(data.train) == 47
    features = read_json(files.meta)["flat_features"]
    for station, examples in zip(data.station_ids, data.train, strict=True):
        rows = pd.read_parquet(files.clients / station / "train.parquet")
        assert examples.name == station
        np.testing.assert_array_equal(examples.labels, rows["y"].to_numpy(dtype=np.int64))
        np.testing.assert_array_equal(examples.inputs[0], rows[features].astype(np.float32))
    assert data.n_train.tolist() == list(read_json(files.client_manifest)["n_train"].values())
    assert sorted(data.shares["station_id"]) == list(data.station_ids)


def test_pooled_rows_know_their_station(files: PreparedFiles) -> None:
    """The station position of every validation and test row matches its station id."""
    data = load_run_data(files, "flat")
    for split, rows in (("val", data.validation), ("test", data.test)):
        stored = pd.read_parquet(files.clients / f"pooled_{split}.parquet")
        assert [data.station_ids[s] for s in rows.stations] == stored["station_id"].tolist()
        assert rows.examples.n_rows == len(stored)


@pytest.mark.parametrize("kind", ["flat", "sequence"])
def test_validation_and_test_rows_come_from_their_own_file(files: PreparedFiles, kind: str) -> None:
    """Labels and inputs are those of the named months. Validation read from the test months would
    let the tuning of M4 look at the answers."""
    data = load_run_data(files, kind)  # type: ignore[arg-type]
    view = {"flat": flat_view, "sequence": sequence_view}[kind](files)
    for split, rows in (("val", data.validation), ("test", data.test)):
        stored = pd.read_parquet(files.clients / f"pooled_{split}.parquet")
        assert set(stored["split"]) == {split}
        np.testing.assert_array_equal(rows.examples.labels, stored["y"].to_numpy(dtype=np.int64))
        for found, expected in zip(rows.examples.inputs, view(stored), strict=True):
            np.testing.assert_array_equal(found, expected)


def test_both_views_hold_the_same_records(files: PreparedFiles) -> None:
    """The labels agree row by row, and so do the features that are in both views."""
    flat, sequence = load_run_data(files, "flat"), load_run_data(files, "sequence")
    shape, meta = read_input_shape(files), read_json(files.meta)
    columns = [meta["flat_features"].index(name) for name in meta["static_features"]]
    for a, b in zip(flat.train, sequence.train, strict=True):
        months, static = b.inputs
        assert a.inputs[0].shape[1] == shape.flat
        assert months.shape[1:] == (meta["input_window"], shape.step)
        np.testing.assert_array_equal(a.labels, b.labels)
        np.testing.assert_array_equal(a.inputs[0][:, columns], static)


def test_a_row_without_a_sequence_is_refused(files: PreparedFiles) -> None:
    """A row id that the sequence file does not have cannot be trained on."""
    with pytest.raises(PreparedDataError, match="1 rows have no entry"):
        sequence_view(files)(pd.DataFrame({"row_id": [0, 10**6]}))


def test_a_pooled_row_of_an_unknown_station_is_refused(
    files: PreparedFiles, tmp_path: Path
) -> None:
    """A station that is only in the pooled file has no position."""
    clients = tmp_path / "clients"
    clients.mkdir()
    for station in read_json(files.client_manifest)["n_train"]:
        (clients / station).symlink_to(files.clients / station)
    for split in ("val", "test"):
        rows = pd.read_parquet(files.clients / f"pooled_{split}.parquet")
        rows["station_id"] = "BHS99"
        rows.to_parquet(clients / f"pooled_{split}.parquet")
    with pytest.raises(PreparedDataError, match="no training data"):
        load_run_data(replace(files, clients=clients), "flat")


@pytest.mark.parametrize("damage", ["not a number", "not a table", "missing"])
def test_rows_that_cannot_be_used_name_the_position_and_not_the_id(
    files: PreparedFiles, tmp_path: Path, damage: str
) -> None:
    """The message ends up in the log of a run, also when a Flower worker reads the file."""
    clients = tmp_path / "clients"
    (clients / "BHS01").mkdir(parents=True)
    file = clients / "BHS01/train.parquet"
    if damage == "not a number":
        rows = pd.read_parquet(files.clients / "BHS01/train.parquet").astype({"y": float})
        rows.loc[rows.index[0], "y"] = np.nan
        rows.to_parquet(file)
    elif damage == "not a table":
        file.write_bytes(b"cut off")
    with pytest.raises(PreparedDataError, match="station 0 .*counted from 0") as stopped:
        load_station(replace(files, clients=clients), "flat", 0)
    assert "BHS" not in "".join(traceback.format_exception(stopped.value))
