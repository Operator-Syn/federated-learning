"""The stage chain end to end on synthetic workbooks: outputs, manifests, checks, CLI.

The expected counts describe the partner workbooks, so on synthetic data the count checks fail
by design: that is how these tests see that a mismatch stops the build (agent rule 7).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from ambagai.cli import app
from ambagai.config.loader import load_config
from ambagai.config.schema import ResolvedConfig
from ambagai.data.checks import FAIL, PASS, SKIP, CheckLog, DataCheckError
from ambagai.data.pipeline import ReportError, build, report
from tests.synthetic_workbooks import write_workbook

MEDICINES = ("Med A 10mg", "Med B 5mg")


def values(station: int, band: int, month: int) -> tuple[object, object, object]:
    rng = np.random.default_rng(1000 * station + 100 * band + month)
    allocation = int(rng.integers(0, 8)) if station % 7 else int(rng.integers(1, 8))
    registered = int(rng.integers(1, 20)) if allocation else 0
    distributed: object = "Out of Stock" if rng.random() < 0.05 else allocation
    return allocation, distributed, registered


@pytest.fixture
def workspace(tmp_path: Path) -> tuple[Path, list[str]]:
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    for medicine in MEDICINES:
        write_workbook(raw / f"{medicine} V2.xlsx", medicine, [2024, 2025], values=values)
    groups = tmp_path / "groups.csv"
    groups.write_text(
        "medicine,display_name,group\n"
        f"{MEDICINES[0]},{MEDICINES[0]},Group one\n{MEDICINES[1]},{MEDICINES[1]},Group two\n"
    )
    overrides = [f"data.raw_dir={raw}", f"data.medicine_groups_file={groups}"]
    return tmp_path, overrides


def config(overrides: list[str]) -> ResolvedConfig:
    return load_config(overrides=overrides)


def test_build_writes_every_stage_and_skips_unchanged_ones(workspace) -> None:
    root, overrides = workspace
    first = build(config(overrides), root, strict=False)
    assert first.ran == ["ingest", "clean", "window", "labels", "features", "clients"]
    for path in (
        "data/interim/cells.parquet",
        "data/interim/clean.parquet",
        "data/interim/station_ids.csv",
        "data/interim/window.parquet",
        "data/processed/labelled.parquet",
        "data/processed/cleaning_log.md",
        "data/processed/clients/manifest.json",
        "data/processed/clients/pooled_test.parquet",
    ):
        assert (root / path).is_file(), path
    assert len(list((root / "data/processed/clients").glob("BHS*"))) == 47
    manifest = json.loads((root / "data/interim/cells.parquet.manifest.json").read_text())
    assert manifest["rows"] == 2 * 24 * 47 and len(manifest["inputs"]) == 2

    second = build(config(overrides), root, strict=False)
    assert second.ran == [] and len(second.skipped) == 6
    third = build(config([*overrides, "labels.upper_ratio=2.0"]), root, strict=False)
    assert third.ran == ["labels", "features", "clients"]
    forced = build(config(overrides), root, force=True, strict=False)
    assert len(forced.ran) == 6

    raw = root / "data" / "raw"
    write_workbook(
        raw / f"{MEDICINES[0]} V2.xlsx",
        MEDICINES[0],
        [2024, 2025],
        values=lambda s, b, m: (3, 3, 5 + s),
    )
    changed = build(config(overrides), root, strict=False)
    assert changed.ran == ["ingest", "clean", "window", "labels", "features", "clients"]


def test_a_count_mismatch_stops_the_build_and_the_log_lists_every_check(workspace) -> None:
    root, overrides = workspace
    with pytest.raises(DataCheckError, match="raw blocks"):
        build(config(overrides), root)
    log = json.loads((root / "data/processed/cleaning_log.json").read_text())
    statuses = {c["status"] for c in log["checks"]}
    assert {PASS, FAIL} <= statuses
    assert any(
        c["name"] == "blocks without 47 stations" and c["status"] == PASS for c in log["checks"]
    )
    text = (root / "data/processed/cleaning_log.md").read_text()
    assert "including the ones that found nothing" in text


def test_label_reference_is_skipped_for_a_variant_without_reference(workspace) -> None:
    root, overrides = workspace
    result = build(config([*overrides, "labels.min_positive_history=3"]), root, strict=False)
    skipped = [c for c in result.log.checks if c.status == SKIP]
    assert any(c.name == "labelled targets per split" for c in skipped)


def test_report_writes_three_tables(workspace) -> None:
    root, overrides = workspace
    with pytest.raises(ReportError):
        report(config(overrides), root)
    build(config(overrides), root, strict=False)
    written = report(config(overrides), root)
    assert set(written) == {
        "t_data_1_dataset_summary",
        "t_data_2_class_shares",
        "client_characterization",
    }
    table = pd.read_csv(root / "results/tables/client_characterization.csv")
    assert len(table) == 47 and set(table["tier"]) == {"high", "medium", "low"}
    shares = pd.read_csv(root / "results/tables/t_data_2_class_shares.csv")
    assert shares["split"].tolist() == ["history", "train", "val", "test"]
    for path in written.values():
        assert "\u2014" not in path.read_text()  # no em dashes in generated Markdown


def test_check_log_raises_with_every_failure() -> None:
    log = CheckLog()
    log.expect("s", "ok", 1, 1)
    log.expect("s", "a", 1, 2)
    log.expect("s", "b", (1, 2), (1, 3))
    log.info("s", "empty finding", [])
    assert log.counts() == {"pass": 1, "fail": 2, "info": 1, "skipped": 0}
    with pytest.raises(DataCheckError, match="2 data check"):
        log.raise_if_failed()


runner = CliRunner()


def test_cli_data_build_and_report(workspace, monkeypatch: pytest.MonkeyPatch) -> None:
    root, overrides = workspace
    monkeypatch.chdir(root)
    sets = [arg for item in overrides for arg in ("--set", item)]
    result = runner.invoke(app, ["data", "report", *sets])
    assert result.exit_code == 3 and "data build" in result.output
    result = runner.invoke(app, ["data", "build", *sets])
    assert result.exit_code == 3 and "data check(s) failed" in result.output
    assert "Traceback" not in result.output
    result = runner.invoke(app, ["data", "report", *sets])
    assert result.exit_code == 0, result.output
    assert "client_characterization.md" in result.output


def test_cli_data_build_without_workbooks_is_a_data_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["data", "build", "--set", f"data.raw_dir={tmp_path / 'raw'}"])
    assert result.exit_code == 3 and "does not exist" in result.output


def test_a_code_change_rebuilds_every_stage(workspace, monkeypatch: pytest.MonkeyPatch) -> None:
    root, overrides = workspace
    build(config(overrides), root, strict=False)
    monkeypatch.setattr("ambagai.data.pipeline.code_hash", lambda: "different code")
    assert len(build(config(overrides), root, strict=False).ran) == 6
