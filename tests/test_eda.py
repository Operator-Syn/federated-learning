"""EDA helpers on small hand-made tables, plus guards on the notebook itself (no partner data)."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ambagai.config.schema import LabelsConfig, SplitsConfig
from ambagai.data.labels import BELOW_USUAL, SURGE, USUAL
from ambagai.data.window import months_between
from ambagai_eda.eda import coverage, levels, load, reconcile, render

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "01-lrd-eda.ipynb"
MONTHS = months_between("2024-01", "2025-12")
LABELS, SPLITS = LabelsConfig(), SplitsConfig()


def one_series(
    values: Sequence[float], station: str = "BHS01", medicine: str = "Med A"
) -> pd.DataFrame:
    """A 24-month window for one station-medicine pair, with ``values`` as the patient counts."""
    counts = np.array(values, dtype="float64")
    return pd.DataFrame(
        {
            "medicine": medicine,
            "station_id": station,
            "period": MONTHS,
            "registered": counts,
            "allocation": np.floor(counts / 3),
        }
    )


def labelled(*series: pd.DataFrame) -> pd.DataFrame:
    """Label one or more series with the default Chapter 3 rule."""
    return levels.relabel(pd.concat(series, ignore_index=True), LABELS, SPLITS)


@pytest.fixture
def step_up() -> pd.DataFrame:
    """20 patients for 12 months, then 40 for the rest: one lasting step up in January 2025."""
    return labelled(one_series([20] * 12 + [40] * 12))


# ---------------------------------------------------------------------------------- levels
def test_relabel_uses_the_chapter_3_split_and_history(step_up: pd.DataFrame) -> None:
    """Six earlier months are needed, 2024 is history only, and targets fall in three splits."""
    by_month = step_up.set_index("period")
    assert by_month.loc["2024-06", "label_reason"] == "no_history"
    assert by_month.loc["2024-07", "y"] == USUAL  # the first month with six earlier months
    assert list(by_month.loc["2025-01", ["y", "split"]]) == [SURGE, "train"]
    assert set(levels.targets_only(step_up)["split"]) == {"train", "val", "test"}


def test_level_ratio_ranges_do_not_overlap() -> None:
    """Each level keeps to its own side of 0.7 and 1.5 times the median."""
    frame = labelled(one_series([20] * 12 + [40, 10] + [20] * 10))
    ranges = levels.level_ratio_ranges(frame).set_index("level")
    largest, smallest = ranges["largest x / M"], ranges["smallest x / M"]
    assert largest["below_usual"] < 0.7 and largest["usual"] <= 1.5 < smallest["surge"]


def test_repeats_skip_zero_and_blank_months() -> None:
    """Only neighbouring months that both have a positive count are compared."""
    frame = labelled(one_series([5, 5, 0, 5, np.nan, 5, 5, 6] + [0] * 16))
    # Usable neighbours are (5, 5), (5, 5) and (5, 6); two of the three repeat.
    assert levels.repeat_counts(frame, "x") == {
        "same": 2,
        "pairs": 3,
        "share": pytest.approx(2 / 3),
    }


def test_persistence_compares_with_the_surge_months_own_median() -> None:
    """The month after a surge is judged by the median the surge was judged by."""
    spike = one_series([20] * 12 + [40] + [20] * 11, station="BHS02")
    lasting = one_series([20] * 23 + [40])  # surges in the last month, so nothing follows it
    counts = levels.persistence_counts(labelled(spike, lasting), LABELS)
    assert (counts["followed"], counts["still above"], counts["back to usual"]) == (1, 0, 1)


def test_co_surging_counts_stations_per_medicine_and_month() -> None:
    """Two stations that surge in the same month count as two."""
    rise = [20.0] * 12 + [40.0] + [20.0] * 11
    frame = labelled(one_series(rise), one_series(rise, station="BHS02"))
    assert levels.co_surging(frame).to_dict() == {("Med A", "2025-01"): 2}


def test_targets_by_medicine_shows_zero_for_an_empty_split() -> None:
    """A medicine without targets stays in the table with zeros."""
    late = one_series([np.nan] * 12 + [5] * 12)
    table = levels.targets_by_medicine(labelled(late), ["Med A", "Med B"]).set_index("medicine")
    assert list(table.loc["Med A", ["train", "val", "test"]]) == [2, 2, 2]
    assert list(table.loc["Med B", ["train", "val", "test"]]) == [0, 0, 0]


def test_median_bins_put_a_median_of_two_in_the_first_bin() -> None:
    """The upper edge of a bin belongs to that bin."""
    bins = levels.median_bins(labelled(one_series([2] * 23 + [4]))).set_index("12-month median")
    assert list(bins.loc["up to 2", ["usual", "surge", "months"]]) == [17, 1, 18]
    assert bins["months"].sum() == 18


def test_variant_table_changes_only_the_named_setting() -> None:
    """A lower surge ratio adds surges and leaves the number of targets alone."""
    frame = labelled(one_series([20] * 12 + [28] + [20] * 11))  # 28 / 20 = 1.4
    table = levels.variant_table(frame, LABELS, SPLITS, "upper_ratio", (1.3, 1.5))
    assert table["train targets"].tolist() == [8, 8]
    assert table["train surge %"].tolist() == [12.5, 0.0]


def test_previous_level_needs_a_labelled_month_before(step_up: pd.DataFrame) -> None:
    """The first labelled month has no previous level to repeat."""
    previous = levels.previous_level(step_up).set_axis(step_up["period"])
    assert np.isnan(previous["2024-07"])
    assert (previous["2025-01"], previous["2025-02"]) == (USUAL, SURGE)


def test_recalls_and_balanced_accuracy() -> None:
    """Balanced accuracy is the plain average of the three recalls."""
    actual = pd.Series([BELOW_USUAL, USUAL, USUAL, SURGE])
    predicted = pd.Series([USUAL, USUAL, USUAL, SURGE])
    recalls = levels.level_recalls(actual, predicted)
    assert recalls["recall"].tolist() == [0.0, 1.0, 1.0]
    assert levels.balanced_accuracy(recalls) == pytest.approx(2 / 3)


def test_stations_without_lists_the_ids() -> None:
    """A station with no month of a level is listed under that split and level."""
    table = pd.DataFrame({"station_id": ["BHS01", "BHS02"]})
    for split in ("train", "val", "test"):
        table[f"{split}_below_usual"] = [0, 1]
        table[f"{split}_surge"] = [2, 3]
    missing = levels.stations_without(table).set_index(["split", "level"])
    assert missing.loc[("test", "below_usual"), "station ids"] == "BHS01"
    assert missing.loc[("test", "surge"), "stations without it"] == 0


# -------------------------------------------------------------------------------- coverage
def two_stations(rows: int) -> pd.DataFrame:
    """A window table of ``rows`` records at two stations in 2024."""
    return pd.DataFrame({"station_id": ["BHS01", "BHS02"] * (rows // 2), "year": 2024})


def test_window_steps_add_up() -> None:
    """The cells and blocks left out are the difference between the raw and the window totals."""
    steps = coverage.window_steps({"2024": 8, "2026": 4}, two_stations(8))
    assert steps["cells"].tolist() == [12, -4, 8]
    assert steps["blocks"].tolist() == [6, -2, 4]


def test_unused_reading_is_empty_when_the_band_is_in_the_window() -> None:
    """The other reading of a band is only shown when the window leaves the band out."""
    assert coverage.unused_reading(two_stations(8), 2024).empty
    row = coverage.unused_reading(two_stations(8), 2026).iloc[0]
    assert (row["cells"], row["blocks"]) == (8 + 12 * 2, 4 + 12)


def banded(relabelled: list[bool], allocation: list[float]) -> pd.DataFrame:
    """One station and month in two bands that are both headed 2024."""
    text = [str(value) for value in allocation]
    return pd.DataFrame(
        {
            "medicine": "Med A",
            "station_id": "BHS01",
            "month": 1,
            "header_year": 2024,
            "year_relabelled": relabelled,
            "allocation": allocation,
            "allocation_raw": text,
            "distributed_raw": text,
            "registered_raw": "9",
        }
    )


def test_relabelled_bands_finds_them_in_the_data() -> None:
    """A relabelled band is found from its flag and compared with the band it follows."""
    table = coverage.relabelled_bands(banded([False, True], [3.0, 5.0]))
    assert table.loc[0, "medicine"] == "Med A"
    assert table.loc[0, "largest allocation difference (boxes)"] == 2


def test_relabelled_bands_is_empty_without_a_relabel() -> None:
    """Two bands without the flag give no row."""
    assert coverage.relabelled_bands(banded([False, False], [3.0, 5.0])).empty


def test_flagged_blocks_leave_out_a_repeat_of_zero() -> None:
    """Equal zeros are no sign of a copied column, so only the equal positive counts are counted."""
    frame = pd.DataFrame(
        {
            "medicine": "Med A",
            "period": "2025-05",
            "registered": [4.0, 7.0, 0.0, 5.0],
            "distributed": [4.0, 7.0, 0.0, 2.0],
            "artefact_distributed_copy": True,
            "is_blank_registered": False,
            "refused": False,
        }
    )
    table = coverage.flagged_blocks(frame)
    assert table["flag"].tolist() == ["distributed repeats registered"]
    assert table["cells"].tolist() == [2]


def test_incomplete_medicines_lists_late_and_missing_ones() -> None:
    """A medicine is listed when it lacks months or stations."""
    table = pd.DataFrame(
        {
            "medicine": ["full", "late", "fewer stations"],
            "first": ["2024-01", "2025-01", "2024-01"],
            "last": "2025-12",
            "months": [24, 12, 24],
            "stations": [47, 47, 46],
        }
    )
    assert coverage.incomplete_medicines(table)["medicine"].tolist() == ["late", "fewer stations"]


@pytest.mark.parametrize(
    ("heading", "fuzzy", "expected"),
    [
        ("October 2024", False, "2024-10"),
        ("Otober 2024", False, "lost"),
        ("Otober 2024", True, "2024-01"),
    ],
)
def test_parse_heading(heading: str, fuzzy: bool, expected: str) -> None:
    """A strict parser loses a misspelled month and a fuzzy one reads it as January."""
    assert coverage.parse_heading(heading, fuzzy=fuzzy) == expected


def test_gap_summary_counts_each_sign() -> None:
    """Months above, at and below the allocation are counted, and a blank count is left out."""
    frame = pd.DataFrame(
        {"registered": [3.0, 1.0, 0.0, np.nan], "allocation": [1.0, 1.0, 2.0, 5.0]}
    )
    assert coverage.gap_summary(frame)["records"].tolist() == [1, 1, 1]


# ------------------------------------------------------------------------------- reconcile
def test_compare_tables_flags_the_column_that_differs() -> None:
    """One different cell is counted in its column and stops the run."""
    ours = pd.DataFrame({"split": ["train", "val"], "n": [8, 2], "share": [0.1, 0.2]})
    theirs = ours.assign(n=[8, 3])
    table = reconcile.compare_tables(ours, theirs, key="split").set_index("column")
    assert table["different"].to_dict() == {"n": 1, "share": 0}
    with pytest.raises(reconcile.ReconciliationError, match="1 count"):
        reconcile.require_agreement(table.reset_index(), "class shares")


def test_compare_tables_fails_on_a_missing_row() -> None:
    """A row that only one table has is a difference."""
    ours = pd.DataFrame({"split": ["train", "val"], "n": [8, 2]})
    assert not reconcile.compare_tables(ours, ours.head(1), key="split")["agrees"].all()


def test_a_failed_pipeline_check_stops_the_run() -> None:
    """The error names the check that failed."""
    log = pd.DataFrame({"name": ["window cells", "stations"], "status": ["fail", "pass"]})
    with pytest.raises(reconcile.ReconciliationError, match="window cells"):
        reconcile.require_no_failed_checks(log)


# ------------------------------------------------------------------------ load and render
def test_missing_input_names_the_command(tmp_path: Path) -> None:
    """Without processed data the error says what to run first."""
    with pytest.raises(load.MissingInputError, match="ambagai data build"):
        load.read_labelled(tmp_path)


def test_read_labelled_drops_station_names(tmp_path: Path) -> None:
    """The name columns never reach the notebook."""
    path = tmp_path / load.LABELLED_FILE
    path.parent.mkdir(parents=True)
    columns = [*load.REQUIRED_COLUMNS, *load.STATION_NAME_COLUMNS]
    pd.DataFrame({column: ["A"] for column in columns}).to_parquet(path)
    assert load.read_labelled(tmp_path).columns.tolist() == load.REQUIRED_COLUMNS


def test_a_table_without_a_needed_column_is_refused() -> None:
    """The error names a missing column."""
    with pytest.raises(load.UnexpectedDataError, match="n_positive"):
        load.require_columns(pd.DataFrame(columns=["medicine", "station_id"]))


def test_a_medicine_without_a_group_is_refused() -> None:
    """The error names the medicine that the groups file lacks."""
    groups = pd.DataFrame({"medicine": ["Med A"], "group": ["Statins"]})
    with pytest.raises(load.UnexpectedDataError, match="Med B"):
        load.add_group(pd.DataFrame({"medicine": ["Med A", "Med B"]}), groups)


def test_a_check_missing_from_the_log_is_named() -> None:
    """Asking for a check that the log lacks gives its name in the error."""
    with pytest.raises(load.UnexpectedDataError, match="raw cells"):
        load.logged_value(pd.DataFrame({"name": ["other"], "found": [1]}), "raw cells")


def test_a_report_without_an_expected_row_is_refused(step_up: pd.DataFrame) -> None:
    """The error names the summary row that the data report lacks."""
    with pytest.raises(reconcile.ReconciliationError, match="Month blocks"):
        reconcile.compare_summary(step_up, pd.DataFrame({"item": [], "value": []}))


@pytest.mark.parametrize(
    "example",
    [
        render.example_gap,
        lambda frame: render.example_median(frame, LABELS),
        lambda frame: render.example_history(frame, LABELS),
        lambda frame: render.example_levels(frame, LABELS),
    ],
)
def test_examples_say_so_when_the_data_has_none(example: Callable[[pd.DataFrame], str]) -> None:
    """A worked example without a record to use says so and does not fail."""
    never_supplied = labelled(one_series([0] * 24))
    assert "nothing to work out here" in example(never_supplied)


def test_example_median_leaves_out_the_zero() -> None:
    """The example shows the zero among the months and leaves it out of the median."""
    text = render.example_median(labelled(one_series([10, 0] + [10] * 10 + [12] * 12)), LABELS)
    assert "hold: 10, 0, 10" in text and "There are 11 values" in text and "M = 10" in text


def test_example_share_shows_each_step() -> None:
    """The example shows the division and then the percent."""
    assert "47 / 729 = 0.064, and 0.064 x 100 = 6.4 percent" in render.example_share("s", 47, 729)


def test_markdown_table_formats_and_clamps() -> None:
    """Counts get thousands separators and a long cell gets at most 40 dashes."""
    lines = render.markdown_table(pd.DataFrame({"n": [1234], "text": ["x" * 90]})).split("\n")
    assert "1,234" in lines[2]
    assert max(len(part) for part in lines[1].strip("|").split("|")) == 41  # colon and 40 dashes


@pytest.mark.parametrize(
    ("value", "text"),
    [
        ({"in_stock": 1200, "out": 3}, "in stock: 1,200, out: 3"),
        ({"high": {"flagged": 2}}, "high: (flagged: 2)"),
        ([["name", "Janaury"], ["other", "Otober"]], "(name, Janaury), (other, Otober)"),
        ([], "none"),
        ({}, "none"),
    ],
)
def test_nested_log_values_read_as_words(value: object, text: str) -> None:
    """Mappings and lists are written without code marks."""
    assert render.format_value(value) == text


@pytest.mark.parametrize(
    ("name", "cells", "width"),
    [
        ("zero_allocation_share", ["0.5"], len("allocation_")),  # the name breaks at underscores
        ("tier", ["medium"], len("medium")),  # a cell longer than the name
        ("n", ["1"], 3),  # Markdown needs three dashes
        ("n", [], 3),
    ],
)
def test_column_width_follows_the_longest_unbroken_part(
    name: str, cells: list[str], width: int
) -> None:
    """A column is as wide as its longest cell or longest part of its name."""
    assert render.column_width(name, pd.Series(cells, dtype=object)) == width


# -------------------------------------------------------------------------------- notebook
def notebook_source(kind: str) -> str:
    """All source of the notebook's ``kind`` cells as one string."""
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    return "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == kind)


@pytest.mark.parametrize("forbidden", ["data/raw", "interim", "read_excel", "openpyxl", "load_lrd"])
def test_notebook_code_reads_processed_data_only(forbidden: str) -> None:
    """No code cell mentions the raw or interim data or a workbook reader."""
    assert forbidden not in notebook_source("code")


@pytest.mark.parametrize(
    "fixed", ["Amlodipine 10mg", "Captorpil", "Gliclazide", "BHS47", "34,263", "47 stations"]
)
def test_notebook_code_names_no_medicine_station_or_count(fixed: str) -> None:
    """No code cell holds a value that should come from the data."""
    assert fixed not in notebook_source("code")
