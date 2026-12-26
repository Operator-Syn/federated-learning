"""The logs of the data commands: they explain every count, name no person and change nothing."""

from __future__ import annotations

import dataclasses
import json
import logging
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from ambagai.cli import app
from ambagai.config.changes import changed_settings
from ambagai.config.loader import load_config
from ambagai.data import manifests, stage_events
from ambagai.data.ingest import sha256_of
from ambagai.data.pipeline import build
from ambagai.logging.command_log import LogFolderError, new_log_folder
from ambagai.logging.log_files import EVENTS_FILE, LOG_FILE, LogFiles
from ambagai.logging.outputs import PACKAGE_LOGGER, ScreenHandler, detach
from ambagai.logging.read_events import Event, read_events, without_clock
from tests.small_dataset import MEDICINES, data_overrides, small_config
from tests.synthetic_workbooks import fake_stations

runner = CliRunner()
STAGES = ["ingest", "clean", "window", "labels", "features", "clients"]
DATA_ERROR = 3


@pytest.fixture
def root(small_dataset: Path, tmp_path: Path) -> Path:
    """Copy the built made-up dataset, so that a test may change it."""
    copy = tmp_path / "project"
    shutil.copytree(small_dataset, copy)
    # The list of workbooks was added after the build and does not name the made-up ones.
    (copy / "data/lrd-manifest.json").unlink()
    return copy


def logged_build(root: Path, *overrides: str, force: bool = False) -> list[Event]:
    """Run ``data build`` with a log and return its events."""
    folder = new_log_folder(root / "data/processed", "data-build")
    with LogFiles(folder):
        build(small_config(root, *overrides), root, force=force, strict=False)
    return read_events(folder / EVENTS_FILE)


def data_of(events: list[Event], name: str) -> Event:
    """The values of the one event with this name."""
    [event] = [event for event in events if event["event"] == name]
    return event["data"]


def values_of(record: logging.LogRecord) -> dict[str, Any]:
    """The values of an event that was not written to a file."""
    return record.event_data  # pyright: ignore[reportAttributeAccessIssue]


def command(root: Path, *arguments: str) -> tuple[int, str]:
    """Run ``ambagai data ...`` on the made-up dataset."""
    sets = [part for item in data_overrides(root) for part in ("--set", item)]
    result = runner.invoke(app, ["data", *arguments, *sets])
    return result.exit_code, result.output


def newest_log(output: Path) -> Path:
    """The log folder of the last command that wrote to an output folder."""
    return max((output / "logs").iterdir(), key=lambda folder: folder.stat().st_mtime_ns)


# -------------------------------------------------------------------------------------- the counts
def test_the_log_accounts_for_every_row(root: Path) -> None:
    """Rows in, rows out and the rows left out add up from the workbooks to the stations."""
    events = logged_build(root, force=True)
    cells, window = data_of(events, "cells_read"), data_of(events, "window_applied")
    labels, features = data_of(events, "months_labelled"), data_of(events, "features_built")
    stations = data_of(events, "stations_written")

    assert cells["cells"] == sum(cells["cells_by_medicine"].values()) == window["rows_in"]
    assert window["rows_in"] == window["rows_kept"] + window["rows_left_out"]
    assert labels["rows"] == window["rows_kept"]
    reasons = labels["reasons_by_split"]
    assert labels["rows"] == labels["outside_every_split"] + sum(
        count for split in reasons.values() for count in split.values()
    )
    assert labels["labelled"] == sum(split.get("labelled", 0) for split in reasons.values())
    targets = sum(
        sum(labels["levels_by_split"][name].values()) for name in ("train", "val", "test")
    )
    assert targets == features["rows"] == sum(stations["rows_by_split"].values())
    per_station = stations["rows_by_station"].values()
    assert [sum(column) for column in zip(*per_station, strict=True)] == [
        stations["rows_by_split"][name] for name in ("train", "val", "test")
    ]


def test_the_levels_in_the_log_are_those_of_the_tables(root: Path) -> None:
    """Counted here from the tables with the codes written out, so swapped names are noticed."""
    events = logged_build(root, force=True)
    labelled = pd.read_parquet(root / "data/processed/labelled.parquet")
    codes = {"below_usual": 0, "usual": 1, "surge": 2}
    logged = data_of(events, "months_labelled")["levels_by_split"]
    for split in ("train", "val", "test"):
        rows = labelled[labelled["split"] == split]
        assert logged[split] == {name: (rows["y"] == code).sum() for name, code in codes.items()}
    # The three counts differ, or a swap would go unseen.
    assert len(set(logged["train"].values())) == 3
    train = labelled[(labelled["split"] == "train") & labelled["y"].notna()]
    lacking = data_of(events, "stations_written")["without_all_levels_in_training"]
    for name, code in codes.items():
        have = set(train.loc[train["y"] == code, "station_id"])
        assert lacking[name] == len(set(train["station_id"]) - have)
    assert sum(lacking.values()) > 0


def test_the_log_says_why_a_station_or_a_medicine_has_few_rows(root: Path) -> None:
    """One count per reason, which add up to the months of that station or medicine."""
    events = logged_build(root, force=True)
    why = data_of(events, "labels_by_station_and_medicine")
    labelled = pd.read_parquet(root / "data/processed/labelled.parquet")
    rows_by_station = data_of(events, "stations_written")["rows_by_station"]
    assert why["reasons"][0] == "labelled"
    for place, split in enumerate(("train", "val", "test")):
        rows = labelled[labelled["split"] == split]
        for column, logged in (("station_id", "by_station"), ("medicine", "by_medicine")):
            assert set(why[logged][split]) == set(rows[column])
            for value, counts in why[logged][split].items():
                found = rows.loc[rows[column] == value, "label_reason"]
                assert counts == [(found == reason).sum() for reason in why["reasons"]]
        assert {station: counts[0] for station, counts in why["by_station"][split].items()} == {
            station: counts[place] for station, counts in rows_by_station.items()
        }


def content_of(value: object) -> object:
    """Write down everything a log function is given, down to the last value of every table."""
    if isinstance(value, (pd.DataFrame, pd.Series)):
        kinds = value.dtypes if isinstance(value, pd.DataFrame) else (value.name, value.dtype)
        return str(kinds), pd.util.hash_pandas_object(value).tolist()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return [
            (field.name, content_of(getattr(value, field.name)))
            for field in dataclasses.fields(value)
        ]
    if isinstance(value, Mapping):
        return [(key, content_of(item)) for key, item in value.items()]
    if isinstance(value, (list, tuple)):
        return [content_of(item) for item in value]
    # An object of our own is read through its attributes, because its text can leave some out.
    return content_of(vars(value)) if hasattr(value, "__dict__") else repr(value)


def test_no_log_function_changes_what_it_is_given(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A build goes on with the same tables. ``stage_events.py`` is left out of the hash of the data
    code, so a change it made to them would keep the names of the feature files."""
    functions = {name: f for name, f in vars(stage_events).items() if name.startswith("log_")}
    del functions["log_event"]
    called = set()

    def watched(name: str, function: Callable[..., None]) -> Callable[..., None]:
        """Compare what a function is given before and after its call."""

        def call(*given: object) -> None:
            """Log, and look at the tables again."""
            before = content_of(given)
            function(*given)
            assert content_of(given) == before, name
            called.add(name)

        return call

    for name, function in functions.items():
        monkeypatch.setattr(stage_events, name, watched(name, function))
    logged_build(root, force=True)
    assert called == set(functions)


def test_the_middle_number_of_rows_is_the_median(caplog: pytest.LogCaptureFixture) -> None:
    """Three stations with 1, 2 and 9 training rows: the middle one has 2, and the mean is 4."""
    stations = ["BHS01", "BHS02", "BHS03"]
    flat = pd.DataFrame({"station_id": stations, "split": "train", "y": 1})
    sizes = pd.DataFrame({"train": [9, 1, 2], "val": 1, "test": 1}, index=stations)
    with caplog.at_level(logging.INFO):
        stage_events.log_clients(flat, sizes)
    logged = values_of(caplog.records[-1])
    assert logged["training_rows"] == {"min": 1, "median": 2, "max": 9}
    assert logged["rows_by_station"]["BHS01"] == [9, 1, 1]


def test_the_reasons_keep_their_names(caplog: pytest.LogCaptureFixture) -> None:
    """A hand-made station with 1 labelled, 2 empty, 3 not supplied and 4 new months, whatever the
    order of the rows."""
    reasons = ["no_history"] * 4 + ["blank_current"] * 2 + ["labelled"] + ["zero_excluded"] * 3
    rows = pd.DataFrame(
        {"station_id": "BHS01", "medicine": "A", "label_reason": reasons, "split": "val"}
    )
    rows["y"] = pd.array([1 if reason == "labelled" else None for reason in reasons], "Int64")
    with caplog.at_level(logging.INFO):
        stage_events.log_labels(rows, load_config())
    why = values_of(caplog.records[-1])
    order = ["labelled", "blank_current", "zero_excluded", "no_history"]
    assert dict(zip(why["reasons"], why["by_station"]["val"]["BHS01"], strict=True)) == dict(
        zip(order, [1, 2, 3, 4], strict=True)
    )
    assert why["by_medicine"]["val"]["A"] == why["by_station"]["val"]["BHS01"]


def test_blanks_words_and_zeros_are_told_apart(caplog: pytest.LogCaptureFixture) -> None:
    """Hand-made cells with another number of each kind in every field."""
    fields = ("allocation", "distributed", "registered", "stock_balance")
    rows = pd.DataFrame({"medicine": ["A"] * 20, "year_relabelled": [True] * 3 + [False] * 17})
    expected = {}
    for step, field in enumerate(fields):
        expected[field] = {"blank": 1 + step, "text": 5 + step, "zero": 9 + step}
        for kind, count in expected[field].items():
            rows[f"is_{kind}_{field}"] = np.arange(20) < count
    marks = {
        "out_of_stock": 1,
        "refused": 2,
        "header_misspelled": 3,
        "month_header_mismatch": 4,
        "artefact_distributed_copy": 5,
        "artefact_registered_blank": 6,
    }
    for mark, count in marks.items():
        rows[mark] = np.arange(20) < count
    with caplog.at_level(logging.INFO):
        stage_events.log_cleaned(rows)
    logged = values_of(caplog.records[-1])
    assert logged["readings"] == expected and logged["marks"] == marks
    assert logged["years_changed_by_medicine"] == {"A": 3}


def test_every_filled_in_input_is_counted(root: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Each mark of the real list of inputs gets another count, so a lost or swapped one shows."""
    [path] = (root / "data/processed").glob("features_????????????.json")
    meta = json.loads(path.read_text())
    marks = [name for name in meta["flat_features"] if name.startswith("missing_")]
    flat = pd.DataFrame({name: np.arange(20) < count for count, name in enumerate(marks, start=1)})
    with caplog.at_level(logging.INFO):
        stage_events.log_features(pd.DataFrame(index=range(50)), flat, meta)
    logged = values_of(caplog.records[-1])
    assert logged["filled_in"] == {name: count for count, name in enumerate(marks, start=1)}
    assert len(marks) == 7 and (logged["rows_in"], logged["rows"]) == (50, 20)


def test_rows_outside_the_window_are_counted_by_year(root: Path) -> None:
    """A shorter window leaves out rows, and the log says which."""
    events = logged_build(root, "data.window=[2024-02, 2025-12]")
    window = data_of(events, "window_applied")
    assert window["left_out_by_medicine_and_year"] == {f"{name} 2024": 47 for name in MEDICINES}


# -------------------------------------------------------------------------------------- the stages
def test_a_reused_stage_is_described_like_a_computed_one(root: Path) -> None:
    """The files on the disk are explained by the log of any build, also one that ran nothing."""
    computed, reused = logged_build(root, force=True), logged_build(root)
    assert [e["data"]["stage"] for e in reused if e["event"] == "stage_reused"] == STAGES
    assert [e["data"]["reason"] for e in computed if e["event"] == "stage_started"] == [
        "forced"
    ] * len(STAGES)
    about_stages = {"stage_started", "stage_finished", "stage_reused", "build_finished"}
    facts = [
        [event for event in without_clock(events) if event["event"] not in about_stages]
        for events in (computed, reused)
    ]
    assert facts[0] == facts[1] and len(facts[0]) > 8


def test_equal_builds_give_equal_logs(root: Path) -> None:
    """Only times differ."""
    first, second = (without_clock(logged_build(root, force=True)) for _ in range(2))
    assert first == second


def test_the_log_says_why_a_stage_ran_again(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Another setting, a changed output, a lost output and the inputs that follow from it."""

    def reasons(*overrides: str) -> dict[str, str]:
        """Stage to the reason it ran."""
        events = logged_build(root, *overrides)
        started = [event["data"] for event in events if event["event"] == "stage_started"]
        return {data["stage"]: data["reason"] for data in started}

    logged_build(root)
    changed = reasons("labels.upper_ratio=2.0")
    assert changed["labels"] == "its settings or the data code changed"
    assert "window" not in changed
    logged_build(root)
    with (root / "data/interim/window.parquet").open("ab") as stream:
        stream.write(b"x")
    assert reasons()["window"] == "an output was changed after it was written"
    (root / "data/processed/clients/pooled_val.parquet").unlink()
    assert reasons() == {"clients": "an output is missing"}
    monkeypatch.setattr("ambagai.data.pipeline.sha256_of", lambda path: "another file")
    assert reasons()["clean"].startswith("changed inputs: cells")


# ---------------------------------------------------------------------------------- safe to keep
def test_a_log_changes_no_output(root: Path) -> None:
    """Every table is byte for byte what a build without a log writes."""

    def tables() -> dict[str, str]:
        """Path to hash of every prepared file."""
        files = sorted((root / "data").rglob("*.parquet")) + sorted((root / "data").rglob("*.npz"))
        return {str(path.relative_to(root)): sha256_of(path) for path in files}

    build(small_config(root), root, force=True, strict=False)
    without = tables()
    logged_build(root, force=True)
    assert tables() == without and len(without) > 100


def test_the_log_names_no_workbook_file_and_no_station(root: Path) -> None:
    """A file name can hold a sender's name; stations appear by id only."""
    raw = root / "data/raw"
    (raw / f"{MEDICINES[0]}.xlsx").rename(raw / f"{MEDICINES[0]} Sir Somebody V2.xlsx")
    logged_build(root, force=True)
    folder = newest_log(root / "data/processed")
    text = (folder / EVENTS_FILE).read_text() + (folder / LOG_FILE).read_text()
    assert "Somebody" not in text and MEDICINES[0] in text and "BHS01" in text
    assert not [name for name in fake_stations() if name in text]


# ----------------------------------------------------------------------------------- the commands
def test_a_failed_build_leaves_a_log_that_says_why(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The made-up data fails the expected counts; the message names the log."""
    monkeypatch.chdir(root)
    code, output = command(root, "build")
    folder = newest_log(root / "data/processed")
    assert code == DATA_ERROR and f"log: {folder}" in output.replace("\n", "")
    events = read_events(folder / EVENTS_FILE)
    failed = [event for event in events if event["event"] == "check_failed"]
    assert len(failed) == data_of(events, "build_finished")["failed_checks"] > 0
    assert events[0]["event"] == "command_started" and events[-1]["event"] == "stopped"
    assert events[-1]["error"]["type"] == "DataCheckError"
    assert not [event for event in events if event["event"] == "command_finished"]


def test_verbose_shows_the_stages_on_the_screen(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without it the screen has only the result and the warnings."""
    monkeypatch.chdir(root)
    _, quiet = command(root, "report")
    _, verbose = command(root, "report", "--verbose")
    for handler in list(logging.getLogger(PACKAGE_LOGGER).handlers):
        if isinstance(handler, ScreenHandler):
            detach(handler)
    assert "ambagai: started data-report" in verbose
    assert "ambagai: started data-report" not in quiet


def test_an_output_folder_that_is_not_there_stops_the_command(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Such as a link to a drive that is not connected. It must say so and not wait for ever."""
    monkeypatch.chdir(root)
    shutil.rmtree(root / "data/processed")
    try:
        (root / "data/processed").symlink_to(root / "drive that is away")
    except OSError:
        pytest.skip("this computer does not let the test make a link")
    code, output = command(root, "build")
    assert code == DATA_ERROR and "cannot make the folder for the log" in output


def test_a_file_in_the_place_of_the_logs_stops_the_command(tmp_path: Path) -> None:
    """The next number would not help either."""
    (tmp_path / "logs").write_text("not a folder")
    with pytest.raises(LogFolderError, match="logs"):
        new_log_folder(tmp_path, "data-build")


def test_the_start_says_what_was_asked_for(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The settings that are not the usual ones, the code and the packages."""
    monkeypatch.chdir(root)
    code, output = command(root, "report", "--set", "tiers.sizes=[15, 16, 16]")
    assert code == 0, output
    events = read_events(newest_log(root / "results/tables") / EVENTS_FILE)
    start = data_of(events, "command_started")
    assert start["changed_settings"]["tiers.sizes"] == {
        "base": [16, 15, 16],
        "used": [15, 16, 16],
    }
    assert start["command"] == "data-report" and start["versions"]["numpy"]
    written = data_of(events, "tables_written")
    assert written["labelled_sha256"] == sha256_of(root / "data/processed/labelled.parquet")
    assert events[-1]["event"] == "command_finished" and events[-1]["clock"]["memory_mb"] > 0


def test_an_overwritten_decision_stays_in_the_log(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The corrections file keeps the newest decision per cell, the logs keep all of them."""
    monkeypatch.chdir(root)
    cells = pd.read_parquet(root / "data/interim/cells.parquet")
    workbook = cells["file"].iloc[0]
    for value, note in (("12", "first letter"), ("13", "second letter")):
        code, output = command(root, "correct", workbook, "G4", value, "--note", note)
        assert code == 0, output
    decision = data_of(
        read_events(newest_log(root / "data/processed") / EVENTS_FILE), "decision_recorded"
    )
    assert (decision["decision"]["value"], decision["replaced"]["value"]) == ("13", "12")
    assert decision["replaced"]["note"] == "first letter"
    build(small_config(root), root, strict=False)
    applied = data_of(logged_build(root), "corrections_applied")
    assert ".xlsx" not in str(applied) and applied["decisions"][0]["medicine"] in MEDICINES
    assert applied["cells_changed"] == 1 and applied["decisions"][0]["cell"] == "G4"


def test_two_uses_in_one_second_get_their_own_folders(tmp_path: Path) -> None:
    """No log is overwritten."""
    folders = {new_log_folder(tmp_path, "data-build") for _ in range(5)}
    assert len(folders) == 5 and all(folder.is_dir() for folder in folders)


def test_only_changed_settings_are_listed() -> None:
    """Nothing for the base config."""
    assert changed_settings(load_config()) == {}
    changed = changed_settings(load_config(overrides=["fl.K=5", "model.mlp.hidden=[8]"]))
    assert changed["fl.K"] == {"base": 10, "used": 5}
    assert changed["model.mlp.hidden"]["used"] == [8] and "fl.T" not in changed


def test_a_change_to_the_log_texts_builds_nothing_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The module that only writes the log is not part of the data code; the others are."""
    read: list[str] = []
    real_read = Path.read_bytes

    def note(path: Path) -> bytes:
        """Note which files are read."""
        read.append(path.name)
        return real_read(path)

    monkeypatch.setattr(Path, "read_bytes", note)
    manifests.code_hash()
    assert "stage_events.py" not in read
    assert {"pipeline.py", "labels.py", "features.py", "tiers.py"} <= set(read)
