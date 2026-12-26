"""The stage chain end to end on synthetic workbooks: outputs, manifests, checks, CLI.

The expected counts describe the partner workbooks, so on synthetic data the count checks fail
by design: that is how these tests see that a mismatch stops the build (agent rule 7).
A build runs every stage and then the checks; with ``strict=False`` (used where a test only
needs the outputs) the failed checks are logged but not raised.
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
from ambagai.data.ingest import IngestError, sha256_of
from ambagai.data.pipeline import ReportError, build, report
from tests.synthetic_workbooks import write_workbook

MEDICINES = ("Med A 10mg", "Med B 5mg")
# every stage of `data build`, in the order it runs them
STAGES = ["ingest", "clean", "window", "labels", "features", "clients"]
# exit code the CLI uses for a data error (EXIT_DATA in ambagai.cli)
DATA_ERROR = 3

Workspace = tuple[Path, list[str]]


def values(station: int, band: int, month: int) -> tuple[object, object, object]:
    """Give the synthetic (allocation, distributed, registered) cell of one station and month.

    Seeded by position, so every call with the same arguments gives the same cell and a rebuilt
    workbook holds the same data. Allocation is 0 to 7, except that every seventh station is
    always supplied (1 to 7), so stations differ in their zero-allocation share. Registered is
    1 to 19 when supplied and 0 otherwise. About one cell in twenty reads "Out of Stock" in the
    distributed column, as in the partner layout.

    Args:
        station: Station index, counted from 0.
        band: Year band index, counted from 0.
        month: Month index within the band, counted from 0.

    Returns:
        The allocation, distributed and registered cell values, in that order.
    """
    rng = np.random.default_rng(1000 * station + 100 * band + month)
    allocation = int(rng.integers(0, 8)) if station % 7 else int(rng.integers(1, 8))
    registered = int(rng.integers(1, 20)) if allocation else 0
    distributed: object = "Out of Stock" if rng.random() < 0.05 else allocation
    return allocation, distributed, registered


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    """Lay out a project root with two synthetic workbooks and a two-group medicine file.

    Each workbook covers the 2024 and 2025 bands for 47 made-up stations. The config overrides
    point ``data.raw_dir`` and ``data.medicine_groups_file`` at these files, so the tests never
    read the partner workbooks or write into the working copy.

    Args:
        tmp_path: pytest's per-test temporary folder, used as the project root.

    Returns:
        The project root and the config overrides to pass to :func:`config`.
    """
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
    """Load the project config with the given ``key=value`` overrides applied.

    Args:
        overrides: Dotted overrides, for example ``labels.upper_ratio=2.0``.

    Returns:
        The resolved config.
    """
    return load_config(overrides=overrides)


def test_build_writes_every_stage_and_skips_unchanged_ones(workspace: Workspace) -> None:
    """Every stage writes its output and manifest, and only stale stages run again (T-DATA-19).

    Five builds in a row check the manifest logic: a first build runs all six stages; a second
    with nothing changed runs none; a label setting change reruns labels and the stages after
    it; ``force`` reruns everything; a changed workbook (new input hash) reruns everything.
    """
    root, overrides = workspace
    first = build(config(overrides), root, strict=False)
    assert first.ran == STAGES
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
    # 2 workbooks x 24 months x 47 stations cells, and one input hash per workbook
    manifest = json.loads((root / "data/interim/cells.parquet.manifest.json").read_text())
    assert manifest["rows"] == 2 * 24 * 47 and len(manifest["inputs"]) == 2

    second = build(config(overrides), root, strict=False)
    assert second.ran == [] and len(second.skipped) == 6
    third = build(config([*overrides, "labels.upper_ratio=2.0"]), root, strict=False)
    assert third.ran == ["labels", "features", "clients"]
    forced = build(config(overrides), root, force=True, strict=False)
    assert len(forced.ran) == 6

    # rewrite one workbook with different (constant) values so its input hash changes
    raw = root / "data" / "raw"
    write_workbook(
        raw / f"{MEDICINES[0]} V2.xlsx",
        MEDICINES[0],
        [2024, 2025],
        values=lambda s, b, m: (3, 3, 5 + s),
    )
    changed = build(config(overrides), root, strict=False)
    assert changed.ran == STAGES


def test_a_count_mismatch_stops_the_build_and_the_log_lists_every_check(
    workspace: Workspace,
) -> None:
    """A failed expected count raises DataCheckError, and the log keeps every check (T-DATA-07).

    Two synthetic workbooks cannot match the 753 raw blocks of the partner data, so a strict
    build must raise with "raw blocks" among its failures. The cleaning log is still written
    and must hold passing checks as well as failing ones (the 47-stations-per-block check
    passes on synthetic data), and its Markdown must say that checks with zero findings are
    listed too.
    """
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


def test_label_reference_is_skipped_for_a_variant_without_reference(workspace: Workspace) -> None:
    """A label variant with no reference row skips the reference count check (T-DATA-10).

    The reference output covers min 6 and min 1 positive history months only, so with
    ``min_positive_history=3`` there is nothing to compare against and the check must be
    recorded as skipped, not failed.
    """
    root, overrides = workspace
    result = build(config([*overrides, "labels.min_positive_history=3"]), root, strict=False)
    skipped = [c for c in result.log.checks if c.status == SKIP]
    assert any(c.name == "labelled targets per split" for c in skipped)


def test_report_writes_three_tables(workspace: Workspace) -> None:
    """``report`` needs a build first, then writes T-data-1, T-data-2 and T-data-3 (T-DATA-18).

    Before any build it must raise ReportError. After one it must write the dataset summary,
    the class shares per split (in split order) and the per-station characterization with all
    47 stations and all three tiers, and the generated Markdown must hold no em dash.
    """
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
    """CheckLog counts each status and raises once, naming how many checks failed (T-DATA-07).

    One matching count passes, a scalar mismatch and a tuple mismatch both fail, and an
    ``info`` with an empty finding is still recorded (the log lists checks that found nothing).
    """
    log = CheckLog()
    log.expect("s", "ok", 1, 1)
    log.expect("s", "a", 1, 2)
    log.expect("s", "b", (1, 2), (1, 3))
    log.info("s", "empty finding", [])
    assert log.counts() == {"pass": 1, "fail": 2, "info": 1, "skipped": 0}
    with pytest.raises(DataCheckError, match="2 data check"):
        log.raise_if_failed()


runner = CliRunner()


def test_cli_data_build_and_report(workspace: Workspace, monkeypatch: pytest.MonkeyPatch) -> None:
    """The CLI maps data errors to exit code 3 with a readable message (T-DATA-18).

    ``data report`` before a build points the user to ``data build``; ``data build`` on
    synthetic data fails its count checks and must print the summary, not a traceback. A
    strict build writes every stage before it runs the checks, so the outputs exist after that
    failed run and ``data report`` then succeeds.
    """
    root, overrides = workspace
    monkeypatch.chdir(root)
    sets = [arg for item in overrides for arg in ("--set", item)]
    result = runner.invoke(app, ["data", "report", *sets])
    assert result.exit_code == DATA_ERROR and "data build" in result.output
    result = runner.invoke(app, ["data", "build", *sets])
    assert result.exit_code == DATA_ERROR and "data check(s) failed" in result.output
    assert "Traceback" not in result.output
    result = runner.invoke(app, ["data", "report", *sets])
    assert result.exit_code == 0, result.output
    assert "client_characterization.md" in result.output


def test_cli_data_build_without_workbooks_is_a_data_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing raw folder is a data error (exit code 3), not a crash."""
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["data", "build", "--set", f"data.raw_dir={tmp_path / 'raw'}"])
    assert result.exit_code == DATA_ERROR and "does not exist" in result.output


def test_a_code_change_rebuilds_every_stage(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A change to the data package's code invalidates every stage manifest (T-DATA-19).

    The code hash is part of each stage's config hash, so faking a different hash must make all
    six stages run again even though inputs and config are unchanged.
    """
    root, overrides = workspace
    build(config(overrides), root, strict=False)
    monkeypatch.setattr("ambagai.data.manifests.code_hash", lambda: "different code")
    assert len(build(config(overrides), root, strict=False).ran) == 6


def test_a_lost_or_changed_client_file_is_rebuilt(workspace: Workspace) -> None:
    """A deleted station file or pooled set makes the clients stage stale (T-DATA-16, 19).

    The clients stage lists every station file and both pooled sets as outputs, so the next
    build notices the missing or edited file and writes the clients again.
    """
    root, overrides = workspace
    build(config(overrides), root, strict=False)
    clients = root / "data/processed/clients"
    (clients / "BHS01" / "train.parquet").unlink()
    (clients / "pooled_val.parquet").unlink()
    rebuilt = build(config(overrides), root, strict=False)
    assert rebuilt.ran == ["clients"]
    assert (clients / "BHS01" / "train.parquet").is_file()
    assert (clients / "pooled_val.parquet").is_file()
    (clients / "BHS02" / "test.parquet").write_bytes(b"damaged")
    assert build(config(overrides), root, strict=False).ran == ["clients"]
    assert build(config(overrides), root, strict=False).ran == []


def test_report_describes_the_build_it_reads(workspace: Workspace) -> None:
    """``data report`` takes the label settings from the build on disk (T-DATA-18).

    After an allocation build, a report run with the default (registered) options must still
    say allocation, because the tables it writes hold allocation labels.
    """
    root, overrides = workspace
    build(config([*overrides, "labels.series=allocation"]), root, strict=False)
    report(config(overrides), root)
    summary = pd.read_csv(root / "results/tables/t_data_1_dataset_summary.csv")
    values = dict(zip(summary["item"], summary["value"], strict=True))
    assert values["Label series"] == "allocation"


def test_block_label_medicine_names_are_refused(workspace: Workspace) -> None:
    """``data.medicine_name_from: block_label`` is not implemented, so the build says so."""
    root, overrides = workspace
    with pytest.raises(IngestError, match="block_label is not implemented"):
        build(config([*overrides, "data.medicine_name_from=block_label"]), root, strict=False)


def _write_manifest(root: Path, entries: list[tuple[str, str]]) -> None:
    """Write ``data/lrd-manifest.json`` under ``root`` listing (file name, SHA-256) pairs."""
    files = [{"filename": name, "sha256": sha} for name, sha in entries]
    (root / "data" / "lrd-manifest.json").write_text(json.dumps({"files": files}))


def test_a_missing_or_unlisted_workbook_is_named(workspace: Workspace) -> None:
    """The build compares the workbooks with the manifest first and names each odd file.

    One missing workbook would otherwise show up only as many failed totals in the cleaning
    log, which tells a new user nothing about what to copy in (clean-clone test, gap 1).
    """
    root, overrides = workspace
    raw = root / "data" / "raw"
    listed = [(p.name, sha256_of(p)) for p in sorted(raw.glob("*.xlsx"))]
    _write_manifest(root, [*listed, ("Absent 5mg V2.xlsx", "0" * 64)])
    with pytest.raises(IngestError, match="are missing:\\n  - Absent 5mg V2.xlsx"):
        build(config(overrides), root, strict=False)
    _write_manifest(root, listed[:1])
    with pytest.raises(IngestError, match="not in data/lrd-manifest.json") as error:
        build(config(overrides), root, strict=False)
    assert MEDICINES[1] in str(error.value) and "ask the repository owner" in str(error.value)
    _write_manifest(root, listed)
    assert build(config(overrides), root, strict=False).ran
