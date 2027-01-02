"""The record beside each data table: which build of the prepared data it describes (T-REP-02)."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ambagai.cli import app
from ambagai.config.loader import load_config
from ambagai.logging.read_events import Event, read_events
from ambagai.reporting.data_tables import record_data_tables
from tests.small_dataset import data_overrides
from tests.small_plans import copy_dataset

TITLES = {
    "t_data_1_dataset_summary": "T-data-1 Prepared dataset summary",
    "t_data_2_class_shares": "T-data-2 Class shares and excluded months per split",
    "client_characterization": "T-data-3 Client characterization (47 stations)",
}


@pytest.fixture
def root(small_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A project root of the test's own with prepared data, and the working folder."""
    place = copy_dataset(small_dataset, tmp_path / "project")
    monkeypatch.chdir(place)
    return place


@pytest.fixture
def options(small_dataset: Path) -> list[str]:
    """The settings of the made-up data as they are typed."""
    return [part for one in data_overrides(small_dataset) for part in ("--set", one)]


def records(root: Path) -> dict[str, dict]:
    """The record of every table, by the table's name."""
    files = (root / "results/tables").glob("*.meta.json")
    return {path.name.removesuffix(".meta.json"): json.loads(path.read_text()) for path in files}


def recorded(root: Path) -> list[Event]:
    """What the log of the only command says about the records."""
    [log] = (root / "results/tables/logs").iterdir()
    events = read_events(log / "events.jsonl")
    return [event for event in events if event["event"] == "data_tables_recorded"]


def test_every_data_table_has_a_record_that_names_the_build(root: Path, options: list[str]) -> None:
    done = CliRunner().invoke(app, ["data", "report", *options])
    assert done.exit_code == 0, done.output
    found = records(root)
    assert {name: record["title"] for name, record in found.items()} == TITLES
    for name in TITLES:
        assert (root / f"results/tables/{name}.csv").is_file()
    labelled = (root / "data/processed/labelled.parquet").read_bytes()
    clients = json.loads((root / "data/processed/clients/manifest.json").read_text())
    for record in found.values():
        assert record["runs"] == [] and record["trial"] is False and record["why_trial"] == []
        assert set(record["code"]) == {"commit", "dirty"}
        assert record["data"]["feature_hash"] == clients["feature_hash"]
        assert record["data"]["files"]["labelled.parquet"] == hashlib.sha256(labelled).hexdigest()
        assert record["data"]["settings"]["labels"]["series"] == "registered"
        assert record["data"]["settings"]["tiers"]["sizes"] == [16, 15, 16]
    # A path of this computer or a station's name has no place in a record.
    text = "".join(path.read_text() for path in (root / "results/tables").glob("*.meta.json"))
    assert str(root) not in text and "BHS" not in text


def test_a_run_on_the_same_data_has_the_same_hashes(
    small_experiments: tuple[Path, list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """So a reader can tell whether a run trained on the data that the tables describe."""
    root = copy_dataset(small_experiments[0], tmp_path / "project")
    monkeypatch.chdir(root)
    options = [part for one in small_experiments[1] for part in ("--set", one)]
    assert CliRunner().invoke(app, ["data", "report", *options]).exit_code == 0
    run = next(root.glob("runs/exp1/*/seed_0/provenance.json"))
    of_the_run = json.loads(run.read_text())["data_manifests"]
    assert all(record["data"]["manifests"] == of_the_run for record in records(root).values())


def test_the_same_build_gives_the_same_bytes_and_another_one_does_not(
    root: Path, options: list[str]
) -> None:
    files = [root / f"results/tables/{name}.meta.json" for name in TITLES]
    CliRunner().invoke(app, ["data", "report", *options])
    first = [path.read_bytes() for path in files]
    CliRunner().invoke(app, ["data", "report", *options])
    assert [path.read_bytes() for path in files] == first
    with (root / "data/lrd-manifest.json").open("a") as file:
        file.write("\n")
    CliRunner().invoke(app, ["data", "report", *options])
    assert all(path.read_bytes() != old for path, old in zip(files, first, strict=True))


def test_other_settings_than_the_studys_own_are_named(root: Path, options: list[str]) -> None:
    """The label settings are those of the build, whatever the command is given."""
    path = root / "data/processed/label_settings.json"
    settings = json.loads(path.read_text())
    settings["labels"]["upper_ratio"] = 2.0
    path.write_text(json.dumps(settings))
    done = CliRunner().invoke(
        app, ["data", "report", *options, "--set", "tiers.sizes=[15, 16, 16]"]
    )
    assert done.exit_code == 0, done.output
    reasons = [
        "labels.upper_ratio is 2.0, and the study's own setting is 1.5",
        "tiers.sizes is [15, 16, 16], and the study's own setting is [16, 15, 16]",
    ]
    assert all(one["trial"] and one["why_trial"] == reasons for one in records(root).values())
    [event] = recorded(root)
    assert event["level"] == "WARNING" and event["data"]["why_trial"] == reasons


def test_a_missing_manifest_is_named_and_stops_nothing(root: Path, options: list[str]) -> None:
    """The tables read none of the manifests, so they are written and right without them."""
    shutil.rmtree(root / "data/processed/clients")
    done = CliRunner().invoke(app, ["data", "report", *options])
    assert done.exit_code == 0, done.output
    for record in records(root).values():
        assert record["data"]["feature_hash"] is None and record["data"]["manifests"]["raw"]
        assert record["data"]["manifests"]["clients"] is None
    [event] = recorded(root)
    assert event["level"] == "WARNING"
    assert event["data"]["missing_manifests"] == ["clients", "clients_stage"]


def test_it_returns_what_it_wrote(root: Path, small_dataset: Path) -> None:
    from ambagai.data.report import report

    config = load_config(overrides=data_overrides(small_dataset))
    written = record_data_tables(report(config, root), config, root)
    assert [path.name for path in written] == [f"{name}.meta.json" for name in TITLES]
