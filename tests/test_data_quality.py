"""Typo handling on made-up workbooks: addresses, the corrections file, stops, flags, report.

The partner workbooks never appear here. Every workbook is written by
``tests.synthetic_workbooks`` with made-up station names and counts, and one cell is set far
above its station's other months so the "far above usual" rule has something to find.

The synthetic count checks fail by design (they describe the partner data), so builds here run
with ``strict=False``; the tests look at what the typo handling did, not at the totals.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pytest
from typer.testing import CliRunner

from ambagai.cli import app
from ambagai.config.loader import load_config
from ambagai.config.schema import QualityConfig, ResolvedConfig
from ambagai.data.addresses import cell_address, column_letters, field_addresses
from ambagai.data.checklog import FAIL, PASS, SKIP, CheckLog
from ambagai.data.corrections import (
    Correction,
    CorrectionError,
    apply_corrections,
    find_corrections_file,
    load_corrections,
)
from ambagai.data.decide import record_decision
from ambagai.data.ingest import IngestError, sha256_of
from ambagai.data.pipeline import build
from ambagai.data.quality import QualityError, far_above_usual
from ambagai.data.quality_run import PreparedCells, relax_reference_checks
from tests.synthetic_workbooks import fake_stations, write_workbook

MEDICINES = ("Med A 10mg", "Med B 5mg")
SHEET = "Sheet"  # the sheet name openpyxl gives a new workbook
# The made-up slip: station 5, band 1 (2025), month 3 (April) of Med A, registered 500.
SLIP = {"station": 5, "band": 1, "month": 3, "value": 500}
# Its address: band 1 starts at row 1 + 47 + 6 = 54, station 5 sits 3 + 5 rows below the header,
# and the registered column of month 3 is 9 * 3 + 6 = 33 (0-based), column "AH".
SLIP_CELL = "AH62"
DATA_ERROR = 3

Workspace = tuple[Path, list[str]]


def values(station: int, band: int, month: int) -> tuple[object, object, object]:
    """Made-up (allocation, distributed, registered) cells: small steady counts plus one slip.

    Every station registers 8 to 12 patients a month, so its usual level is about 10; the one
    cell in ``SLIP`` reads 500, fifty times that level.

    Args:
        station: Station index, counted from 0.
        band: Year band index, counted from 0.
        month: Month index within the band, counted from 0.

    Returns:
        The allocation, distributed and registered cell values.
    """
    rng = np.random.default_rng(1000 * station + 100 * band + month)
    registered: int = int(rng.integers(8, 13))
    if (station, band, month) == (SLIP["station"], SLIP["band"], SLIP["month"]):
        registered = SLIP["value"]
    return 10, 10, registered


def plain_values(station: int, band: int, month: int) -> tuple[object, object, object]:
    """The same steady counts with no slip, for the second medicine."""
    rng = np.random.default_rng(1000 * station + 100 * band + month)
    return 10, 10, int(rng.integers(8, 13))


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    """A project root with two made-up workbooks (Med A holds the slip) and a groups file.

    Args:
        tmp_path: pytest's per-test folder, used as the project root.

    Returns:
        The root and the config overrides that point the build at these files.
    """
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    write_workbook(raw / f"{MEDICINES[0]} V2.xlsx", MEDICINES[0], [2024, 2025], values=values)
    write_workbook(raw / f"{MEDICINES[1]} V2.xlsx", MEDICINES[1], [2024, 2025], values=plain_values)
    groups = tmp_path / "groups.csv"
    groups.write_text(
        "medicine,display_name,group,label_aliases\n"
        f"{MEDICINES[0]},{MEDICINES[0]},Group one,\n{MEDICINES[1]},{MEDICINES[1]},Group two,\n"
    )
    return tmp_path, [f"data.raw_dir={raw}", f"data.medicine_groups_file={groups}"]


def config(overrides: list[str]) -> ResolvedConfig:
    """The project config with ``key=value`` overrides applied."""
    return load_config(overrides=overrides)


def quality_report(root: Path) -> dict[str, object]:
    """The JSON quality report the last build wrote under ``root``."""
    return json.loads((root / "data" / "processed" / "quality_report.json").read_text())


def flags_of(root: Path, kind: str) -> list[dict[str, str]]:
    """The flags of one kind in the last quality report."""
    flags = quality_report(root)["flags"]
    assert isinstance(flags, list)
    return [f for f in flags if f["kind"] == kind]


def edit_cell(path: Path, cell: str, value: str | float | None) -> None:
    """Overwrite one cell of a synthetic workbook (to plant a mistake)."""
    workbook = openpyxl.load_workbook(path)
    sheet = workbook[SHEET]
    sheet[cell] = value
    workbook.save(path)


# --------------------------------------------------------------------------- addresses
def test_column_letters_and_cell_addresses() -> None:
    """0-based positions turn into the addresses a spreadsheet program shows."""
    assert [column_letters(c) for c in (0, 25, 26, 33, 701, 702)] == [
        "A",
        "Z",
        "AA",
        "AH",
        "ZZ",
        "AAA",
    ]
    assert cell_address(0, 0) == "A1" and cell_address(11, 6) == "G12"


def test_field_addresses_match_the_workbook_layout(workspace: Workspace) -> None:
    """The address of each field is where the made-up workbook really holds it."""
    root, overrides = workspace
    build(config(overrides), root, strict=False)
    cells = pd.read_parquet(root / "data" / "interim" / "cells.parquet")
    first = cells.index[0]
    assert field_addresses(cells, "header")[first] == "A1"
    assert field_addresses(cells, "med_label")[first] == "A2"
    assert field_addresses(cells, "station_raw")[first] == "A4"
    assert field_addresses(cells, "registered_raw")[first] == "G4"
    sheet = openpyxl.load_workbook(root / "data" / "raw" / f"{MEDICINES[0]} V2.xlsx")[SHEET]
    assert sheet[SLIP_CELL].value == SLIP["value"]


# --------------------------------------------------------------------------- far above usual
def test_far_above_usual_judges_each_series_against_its_own_months() -> None:
    """A count over ratio x the median of the other positive months, and at least the minimum.

    Formula, with v the month's count and M the median of the same station's other positive
    months for the same medicine:

        flagged when v > ratio x M and v >= min_value

    With the defaults (ratio 5, min_value 20) and M = 5, a month is flagged above 25.
    """
    rule = QualityConfig()
    flagged, judged = far_above_usual(np.array([5.0] * 8 + [60.0]), rule)
    assert flagged.tolist() == [False] * 8 + [True] and judged.all()
    # 15 is fifteen times a usual level of 1, but below the minimum of 20, so it is not flagged.
    flagged, _ = far_above_usual(np.array([5.0] * 8 + [25.0]), rule)
    assert not flagged.any()  # exactly 5 x the usual level is not above it
    flagged, _ = far_above_usual(np.array([1.0] * 8 + [15.0]), rule)
    assert not flagged.any()


def test_far_above_usual_needs_enough_history_and_skips_blank_or_zero_months() -> None:
    """Too few other positive months means not judged (reported, never flagged)."""
    rule = QualityConfig()
    flagged, judged = far_above_usual(np.array([5.0, 5.0, 60.0]), rule)
    assert not flagged.any() and not judged.any()
    series = np.array([5.0] * 7 + [np.nan, 0.0, 60.0])
    flagged, judged = far_above_usual(series, rule)
    assert flagged.tolist() == [False] * 9 + [True]
    assert not judged[7] and not judged[8]


# --------------------------------------------------------------------------- corrections file
def test_corrections_file_is_found_inside_the_dataset_folder(tmp_path: Path) -> None:
    """Found by name anywhere under the folder; none is fine; two copies is an error."""
    assert find_corrections_file(tmp_path, "corrections.yaml") is None
    (tmp_path / "a").mkdir()
    nested = tmp_path / "a" / "corrections.yaml"
    nested.write_text("corrections: []\n")
    assert find_corrections_file(tmp_path, "corrections.yaml") == nested
    (tmp_path / "corrections.yaml").write_text("corrections: []\n")
    with pytest.raises(CorrectionError, match="more than one corrections.yaml"):
        find_corrections_file(tmp_path, "corrections.yaml")


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"workbook": "x.xlsx", "sheet": SHEET, "cell": "A1", "action": "accept"}, "missing"),
        (
            {
                "workbook": "x.xlsx",
                "sheet": SHEET,
                "cell": "A1",
                "original": "1",
                "action": "guess",
                "confirmed_on": "2026-01-01",
            },
            "action must be one of",
        ),
        (
            {
                "workbook": "x.xlsx",
                "sheet": SHEET,
                "cell": "A1",
                "original": "1",
                "action": "correct",
                "confirmed_on": "2026-01-01",
            },
            "needs a value",
        ),
    ],
)
def test_a_malformed_correction_is_refused_with_its_entry(
    tmp_path: Path, entry: dict[str, str], message: str
) -> None:
    """Each problem names the entry, so the person can fix the file."""
    path = tmp_path / "corrections.yaml"
    path.write_text(json.dumps({"corrections": [entry]}))
    with pytest.raises(CorrectionError, match=f"entry 1: .*{message}"):
        load_corrections(path)


def test_two_entries_for_one_cell_are_refused(tmp_path: Path) -> None:
    """One cell gets one decision, so a later run cannot depend on entry order."""
    entry = {
        "workbook": "x.xlsx",
        "sheet": SHEET,
        "cell": "a1",
        "original": "1",
        "action": "accept",
        "confirmed_on": "2026-01-01",
    }
    path = tmp_path / "corrections.yaml"
    path.write_text(json.dumps({"corrections": [entry, {**entry, "cell": "A1"}]}))
    with pytest.raises(CorrectionError, match="more than one entry"):
        load_corrections(path)


def test_no_corrections_leave_the_cell_table_untouched(workspace: Workspace) -> None:
    """With nothing to change the same table comes back, so outputs stay identical."""
    root, overrides = workspace
    build(config(overrides), root, strict=False)
    cells = pd.read_parquet(root / "data" / "interim" / "cells.parquet")
    accept = Correction(f"{MEDICINES[0]} V2.xlsx", SHEET, SLIP_CELL, "500", "accept", "2026-01-01")
    for corrections in ([], [accept]):
        out, applied = apply_corrections(cells, corrections)
        assert out is cells and applied == []


# --------------------------------------------------------------------------- the build
def test_a_build_without_corrections_reports_none_and_flags_the_slip(workspace: Workspace) -> None:
    """No corrections file: values stay as typed, the slip is flagged, the log says none."""
    root, overrides = workspace
    result = build(config(overrides), root, strict=False)
    report = quality_report(root)
    summary = report["summary"]
    assert isinstance(summary, dict)
    assert summary["corrections_file"] is None and summary["corrections_applied"] == 0
    slips = flags_of(root, "far_above_usual")
    assert [(f["workbook"], f["cell"], f["value"]) for f in slips] == [
        (f"{MEDICINES[0]} V2.xlsx", SLIP_CELL, "500"),
    ]
    found = {c.name: c.found for c in result.log.checks if c.stage == "quality"}
    assert found["corrections file"] == "none found"
    markdown = (root / "data" / "processed" / "quality_report.md").read_text()
    assert "none found in the dataset folder" in markdown and "by station tier" in markdown
    # Counts are used as entered: a high one is information, not something waiting to be fixed.
    assert "kept as entered" in slips[0]["message"]
    information = markdown.split("## For information")[1]
    assert SLIP_CELL in information and "## To look at\n\nNone." in markdown
    window = pd.read_parquet(root / "data" / "interim" / "window.parquet")
    assert window["registered"].max() == SLIP["value"]


def test_a_recorded_correction_changes_the_value_and_reruns_the_stages_after_it(
    workspace: Workspace,
) -> None:
    """data correct writes the decision; the next build applies it and rebuilds from cleaning."""
    root, overrides = workspace
    build(config(overrides), root, strict=False)
    path, decision = record_decision(
        config(overrides),
        root,
        f"{MEDICINES[0]} V2.xlsx",
        SLIP_CELL.lower(),
        value="5",
        note="made-up paper record shows 5",
    )
    assert path == root / "data" / "raw" / "corrections.yaml"
    assert (decision.original, decision.cell, decision.action) == ("500", SLIP_CELL, "correct")
    result = build(config(overrides), root, strict=False)
    assert "clean" in result.ran and "ingest" in result.skipped
    window = pd.read_parquet(root / "data" / "interim" / "window.parquet")
    assert window["registered"].max() < 20
    assert flags_of(root, "far_above_usual") == []
    summary = quality_report(root)["summary"]
    assert isinstance(summary, dict) and summary["corrections_applied"] == 1


def test_an_accepted_value_stays_and_its_flag_is_marked_confirmed(workspace: Workspace) -> None:
    """data accept keeps the value as typed and the report no longer lists it as open."""
    root, overrides = workspace
    build(config(overrides), root, strict=False)
    record_decision(
        config(overrides),
        root,
        f"{MEDICINES[0]} V2.xlsx",
        SLIP_CELL,
        value=None,
        note="made-up: a real surge",
    )
    build(config(overrides), root, strict=False)
    window = pd.read_parquet(root / "data" / "interim" / "window.parquet")
    assert window["registered"].max() == SLIP["value"]
    [flag] = flags_of(root, "far_above_usual")
    assert flag["status"] == "confirmed"


def test_a_correction_that_no_longer_matches_its_cell_stops_the_build(
    workspace: Workspace,
) -> None:
    """If the workbook changes after a decision, the build stops instead of guessing."""
    root, overrides = workspace
    build(config(overrides), root, strict=False)
    record_decision(
        config(overrides), root, f"{MEDICINES[0]} V2.xlsx", SLIP_CELL, value="5", note="made-up"
    )
    edit_cell(root / "data" / "raw" / f"{MEDICINES[0]} V2.xlsx", SLIP_CELL, 501)
    with pytest.raises(CorrectionError, match=f"{SHEET}!{SLIP_CELL} expects '500'.*'501'"):
        build(config(overrides), root, strict=False)


def test_an_unknown_station_name_stops_the_build_until_it_is_corrected(
    workspace: Workspace,
) -> None:
    """A misspelt station name stops the build, names the cell and suggests the known name."""
    root, overrides = workspace
    workbook = root / "data" / "raw" / f"{MEDICINES[1]} V2.xlsx"
    real_name = fake_stations()[0]
    edit_cell(workbook, "A4", real_name + "x")
    with pytest.raises(QualityError, match=f"{SHEET}!A4 .*did you mean '{real_name}'"):
        build(config(overrides), root, strict=False)
    record_decision(config(overrides), root, workbook.name, "A4", value=real_name, note="typo")
    assert build(config(overrides), root, strict=False).ran


def test_an_unreadable_header_stops_the_build(workspace: Workspace) -> None:
    """A month name that is neither known nor a listed misspelling stops with its cell."""
    root, overrides = workspace
    edit_cell(root / "data" / "raw" / f"{MEDICINES[1]} V2.xlsx", "J1", "Febuary 2024")
    with pytest.raises(QualityError, match="J1 reads 'Febuary 2024'.*did you mean 'February'"):
        build(config(overrides), root, strict=False)


def test_a_different_medicine_label_is_flagged_unless_listed_as_an_alias(
    workspace: Workspace,
) -> None:
    """A block label that differs from the file's medicine is flagged; an alias clears it."""
    root, overrides = workspace
    edit_cell(root / "data" / "raw" / f"{MEDICINES[1]} V2.xlsx", "A2", "Med B 5 mg tab")
    build(config(overrides), root, strict=False)
    [flag] = flags_of(root, "medicine_label")
    assert (flag["cell"], flag["value"]) == ("A2", "Med B 5 mg tab")
    groups = root / "groups.csv"
    groups.write_text(groups.read_text().replace("Group two,", "Group two,Med B 5 mg tab"))
    build(config(overrides), root, strict=False)
    assert flags_of(root, "medicine_label") == []


def test_a_new_label_is_reported_but_the_file_name_keeps_the_medicine(
    workspace: Workspace,
) -> None:
    """One workbook holds one medicine: a new label is a note, never a stop or a rename."""
    root, overrides = workspace
    workbook = root / "data" / "raw" / f"{MEDICINES[0]} V2.xlsx"
    edit_cell(workbook, "J2", "Medicine Z 99mg")
    result = build(config(overrides), root, strict=False)
    assert result.ran
    [flag] = flags_of(root, "medicine_label")
    assert (flag["medicine"], flag["value"], flag["cell"]) == (
        MEDICINES[0],
        "Medicine Z 99mg",
        "J2",
    )
    assert "nothing changes" in flag["suggestion"]
    window = pd.read_parquet(root / "data" / "interim" / "window.parquet")
    assert set(window["medicine"]) == set(MEDICINES)
    assert len(window[window["medicine"] == MEDICINES[0]]) == len(
        window[window["medicine"] == MEDICINES[1]]
    )


def test_text_and_odd_numbers_in_count_cells_are_flagged_and_kept(workspace: Workspace) -> None:
    """Text or a fraction where a count belongs is reported; the build still runs."""
    root, overrides = workspace
    workbook = root / "data" / "raw" / f"{MEDICINES[1]} V2.xlsx"
    edit_cell(workbook, "G5", "ten")
    edit_cell(workbook, "P5", 2.5)
    assert build(config(overrides), root, strict=False).ran
    assert [f["cell"] for f in flags_of(root, "unexpected_text")] == ["G5"]
    assert [f["cell"] for f in flags_of(root, "odd_number")] == ["P5"]


def test_a_renamed_workbook_is_named_with_what_to_do(workspace: Workspace) -> None:
    """A second download ending in " (1)" stops early with the name it should have."""
    root, overrides = workspace
    raw = root / "data" / "raw"
    listed = [{"filename": p.name, "sha256": sha256_of(p)} for p in sorted(raw.glob("*.xlsx"))]
    (root / "data" / "lrd-manifest.json").write_text(json.dumps({"files": listed}))
    original = raw / f"{MEDICINES[0]} V2.xlsx"
    original.rename(raw / f"{MEDICINES[0]} V2 (1).xlsx")
    with pytest.raises(IngestError, match=r"rename each one back:\n  - .* \(1\).xlsx' should be"):
        build(config(overrides), root, strict=False)
    (root / "data" / "lrd-manifest.json").unlink()
    with pytest.raises(IngestError, match="not listed in groups.csv"):
        build(config(overrides), root, strict=False)


def _relaxed(fields: dict[tuple[str, str, str], str]) -> list[str]:
    """Statuses after relaxing a log of four failed checks, given what the corrections changed.

    Args:
        fields: Entry key to the cell-table column each applied correction changed.

    Returns:
        The statuses of: a raw-cell total, a window count total, the window cell count and a
        label total, in that order.
    """
    log = CheckLog()
    log.expect("ingest", "raw cells", 10, 9)
    log.expect("window", "registered positive", 10, 9)
    log.expect("window", "window cells", 10, 9)
    log.expect("labels", "labelled targets train/val/test", 10, 9)
    log.expect("window", "medicines", 2, 2)
    applied = [
        Correction(wb, sheet, cell, "1", "correct", "2026-01-01", value="2")
        for wb, sheet, cell in fields
    ]
    relax_reference_checks(log, PreparedCells(pd.DataFrame(), None, applied, applied, [], fields))
    return [c.status for c in log.checks]


def test_only_count_totals_are_skipped_after_a_count_correction() -> None:
    """A count correction can move count totals, nothing else, so nothing else is skipped."""
    assert _relaxed({}) == [FAIL, FAIL, FAIL, FAIL, PASS]
    key = ("x.xlsx", SHEET, "G4")
    assert _relaxed({key: "registered_raw"}) == [FAIL, SKIP, FAIL, SKIP, PASS]
    # After a header or station correction every check stays an assertion.
    assert _relaxed({key: "registered_raw", ("x.xlsx", SHEET, "A1"): "header"}) == [
        FAIL,
        FAIL,
        FAIL,
        FAIL,
        PASS,
    ]


def test_a_count_correction_does_not_hide_a_wrong_header(workspace: Workspace) -> None:
    """A wrong month in a header still stops the build after an unrelated count correction."""
    root, overrides = workspace
    build(config(overrides), root, strict=False)
    record_decision(
        config(overrides), root, f"{MEDICINES[0]} V2.xlsx", SLIP_CELL, value="5", note="made-up"
    )
    edit_cell(root / "data" / "raw" / f"{MEDICINES[1]} V2.xlsx", "J1", "March 2024")
    with pytest.raises(QualityError, match=r"J1 reads 'March 2024'.*did you mean 'February 2024'"):
        build(config(overrides), root, strict=False)


def test_a_corrected_header_must_be_readable_and_inside_the_window(workspace: Workspace) -> None:
    """A slip inside a header correction is refused instead of dropping the block's rows."""
    root, overrides = workspace
    build(config(overrides), root, strict=False)
    workbook = f"{MEDICINES[1]} V2.xlsx"
    record_decision(config(overrides), root, workbook, "A1", value="January 2052", note="x")
    with pytest.raises(QualityError, match="A1 reads 'January 2052'.*outside the study window"):
        build(config(overrides), root, strict=False)
    record_decision(config(overrides), root, workbook, "A1", value="Jnauary 2024", note="x")
    with pytest.raises(QualityError, match="cannot be read"):
        build(config(overrides), root, strict=False)


def test_a_corrected_count_is_judged_again(workspace: Workspace) -> None:
    """Text in a count correction is refused; a corrected value still far above stays listed."""
    root, overrides = workspace
    build(config(overrides), root, strict=False)
    workbook = f"{MEDICINES[0]} V2.xlsx"
    record_decision(config(overrides), root, workbook, SLIP_CELL, value="9O", note="made-up")
    with pytest.raises(QualityError, match=f"{SLIP_CELL} reads '9O'.*not a number"):
        build(config(overrides), root, strict=False)
    record_decision(config(overrides), root, workbook, SLIP_CELL, value="400", note="made-up")
    build(config(overrides), root, strict=False)
    [flag] = flags_of(root, "far_above_usual")
    assert (flag["cell"], flag["value"], flag["status"]) == (SLIP_CELL, "400", "open")


@pytest.mark.parametrize("value", ["inf", "-Infinity", "nan"])
def test_a_count_that_is_not_finite_is_refused(workspace: Workspace, value: str) -> None:
    """Python reads "inf" and "nan" as numbers; neither can be a count."""
    root, overrides = workspace
    build(config(overrides), root, strict=False)
    workbook = f"{MEDICINES[0]} V2.xlsx"
    with pytest.raises(CorrectionError, match="not a finite number"):
        record_decision(config(overrides), root, workbook, SLIP_CELL, value=value, note="x")
    # The same value written into the file by hand is refused by the build.
    path = root / "data" / "raw" / "corrections.yaml"
    entry = {
        "workbook": workbook,
        "sheet": SHEET,
        "cell": SLIP_CELL,
        "original": "500",
        "action": "correct",
        "value": value,
        "confirmed_on": "2026-01-01",
    }
    path.write_text(json.dumps({"corrections": [entry]}))
    with pytest.raises(QualityError, match="not a finite number"):
        build(config(overrides), root, strict=False)


def test_an_accepted_cell_stops_the_build_when_the_workbook_changes(
    workspace: Workspace,
) -> None:
    """A re-sent workbook must not inherit an old decision about a cell that now differs."""
    root, overrides = workspace
    build(config(overrides), root, strict=False)
    record_decision(
        config(overrides), root, f"{MEDICINES[0]} V2.xlsx", SLIP_CELL, value=None, note="made-up"
    )
    edit_cell(root / "data" / "raw" / f"{MEDICINES[0]} V2.xlsx", SLIP_CELL, 900)
    with pytest.raises(
        CorrectionError, match=f"accept entry for .*{SLIP_CELL} expects '500'.*'900'"
    ):
        build(config(overrides), root, strict=False)


def test_a_corrections_file_that_is_not_yaml_names_the_file_and_line(tmp_path: Path) -> None:
    """A syntax error is a short message, not a traceback."""
    path = tmp_path / "corrections.yaml"
    path.write_text("corrections:\n  - workbook: a.xlsx\n    cell: [G4\n")
    with pytest.raises(CorrectionError, match=r"corrections.yaml, line \d+:"):
        load_corrections(path)


def test_a_station_listed_twice_in_a_block_stops_with_both_cells(workspace: Workspace) -> None:
    """One station typed as another: both cells are named, with the station the block lacks."""
    root, overrides = workspace
    stations = fake_stations()
    edit_cell(root / "data" / "raw" / f"{MEDICINES[1]} V2.xlsx", "A5", stations[0])
    with pytest.raises(QualityError) as error:
        build(config(overrides), root, strict=False)
    message = str(error.value)
    assert "A4 reads" in message and "A5 reads" in message
    assert "appears twice" in message and repr(stations[1]) in message


# --------------------------------------------------------------------------- command line
def test_cli_correct_and_accept_write_the_corrections_file(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both commands print what they recorded; an unknown workbook is a data error."""
    root, overrides = workspace
    monkeypatch.chdir(root)
    sets = [arg for override in overrides for arg in ("--set", override)]
    runner = CliRunner()
    assert runner.invoke(app, ["data", "build", *sets]).exit_code == DATA_ERROR  # totals differ
    workbook = f"{MEDICINES[0]} V2.xlsx"
    corrected = runner.invoke(
        app, ["data", "correct", workbook, SLIP_CELL, "5", "--note", "made-up", *sets]
    )
    assert corrected.exit_code == 0, corrected.output
    assert "'500' corrected to '5'" in corrected.output
    accepted = runner.invoke(app, ["data", "accept", workbook, "G4", "--note", "made-up", *sets])
    assert accepted.exit_code == 0 and "accepted as typed" in accepted.output
    entries = load_corrections(root / "data" / "raw" / "corrections.yaml")
    assert [(c.cell, c.action) for c in entries] == [(SLIP_CELL, "correct"), ("G4", "accept")]
    missing = runner.invoke(app, ["data", "accept", "Nope.xlsx", "A1", "--note", "x", *sets])
    assert missing.exit_code == DATA_ERROR and "no such workbook" in missing.output
