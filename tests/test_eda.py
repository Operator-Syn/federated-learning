"""EDA helpers on small hand-made tables, plus guards on the notebook itself (no partner data)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ambagai.config.schema import LabelsConfig, SplitsConfig
from ambagai.data.labels import BELOW_USUAL, SURGE, USUAL
from ambagai.data.window import months_between
from fl_thesis.eda import coverage, levels, load, reconcile, render

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "01-lrd-eda.ipynb"
MONTHS = months_between("2024-01", "2025-12")
LABELS, SPLITS = LabelsConfig(), SplitsConfig()


def one_series(
    values: list[float], station: str = "BHS01", medicine: str = "Med A"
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
    by_month = step_up.set_index("period")
    assert by_month.loc["2024-06", "label_reason"] == "no_history"
    assert by_month.loc["2024-07", "y"] == USUAL  # the first month with six earlier months
    assert by_month.loc["2025-01", ["y", "split"]].tolist() == [SURGE, "train"]
    assert set(levels.targets_only(step_up)["split"]) == {"train", "val", "test"}


def test_level_ratio_ranges_do_not_overlap() -> None:
    frame = labelled(one_series([20] * 12 + [40, 10] + [20] * 10))
    ranges = levels.level_ratio_ranges(frame).set_index("level")
    assert ranges.loc["below_usual", "largest x / M"] < 0.7
    assert ranges.loc["usual", "largest x / M"] <= 1.5 < ranges.loc["surge", "smallest x / M"]


def test_repeats_skip_zero_and_blank_months() -> None:
    frame = labelled(one_series([5, 5, 0, 5, np.nan, 5, 5, 6] + [0] * 16))
    # Usable neighbours are (5, 5), (5, 5) and (5, 6); two of the three repeat.
    assert levels.repeat_counts(frame, "x") == {
        "same": 2,
        "pairs": 3,
        "share": pytest.approx(2 / 3),
    }


def test_persistence_compares_with_the_surge_months_own_median() -> None:
    spike = one_series([20] * 12 + [40] + [20] * 11, station="BHS02")
    lasting = one_series([20] * 23 + [40])  # surges in the last month, so nothing follows it
    counts = levels.persistence_counts(labelled(spike, lasting), LABELS)
    assert (counts["followed"], counts["still above"], counts["back to usual"]) == (1, 0, 1)


def test_co_surging_counts_stations_per_medicine_and_month() -> None:
    rise = [20.0] * 12 + [40.0] + [20.0] * 11
    frame = labelled(one_series(rise), one_series(rise, station="BHS02"))
    assert levels.co_surging(frame).to_dict() == {("Med A", "2025-01"): 2}


def test_median_bins_put_a_median_of_two_in_the_first_bin() -> None:
    bins = levels.median_bins(labelled(one_series([2] * 23 + [4]))).set_index("12-month median")
    assert bins.loc["up to 2", ["usual", "surge", "months"]].tolist() == [17, 1, 18]
    assert bins["months"].sum() == 18


def test_variant_table_changes_only_the_named_setting() -> None:
    frame = labelled(one_series([20] * 12 + [28] + [20] * 11))  # 28 / 20 = 1.4
    table = levels.variant_table(frame, LABELS, SPLITS, "upper_ratio", (1.3, 1.5))
    assert table["train targets"].tolist() == [8, 8]
    assert table["train surge %"].tolist() == [12.5, 0.0]


def test_previous_level_needs_a_labelled_month_before(step_up: pd.DataFrame) -> None:
    previous = levels.previous_level(step_up).set_axis(step_up["period"])
    assert np.isnan(previous["2024-07"])
    assert (previous["2025-01"], previous["2025-02"]) == (USUAL, SURGE)


def test_recalls_and_balanced_accuracy() -> None:
    actual = pd.Series([BELOW_USUAL, USUAL, USUAL, SURGE])
    predicted = pd.Series([USUAL, USUAL, USUAL, SURGE])
    recalls = levels.level_recalls(actual, predicted)
    assert recalls["recall"].tolist() == [0.0, 1.0, 1.0]
    assert levels.balanced_accuracy(recalls) == pytest.approx(2 / 3)


def test_stations_without_lists_the_ids() -> None:
    table = pd.DataFrame({"station_id": ["BHS01", "BHS02"]})
    for split in ("train", "val", "test"):
        table[f"{split}_below_usual"] = [0, 1]
        table[f"{split}_surge"] = [2, 3]
    missing = levels.stations_without(table).set_index(["split", "level"])
    assert missing.loc[("test", "below_usual"), "station ids"] == "BHS01"
    assert missing.loc[("test", "surge"), "stations without it"] == 0


# -------------------------------------------------------------------------------- coverage
def test_window_steps_add_up() -> None:
    steps = coverage.window_steps({"2025": 94, "2026": 47}, pd.DataFrame(index=range(94)), 47)
    assert steps["cells"].tolist() == [141, -47, 94, 94 + 12 * 47]
    assert steps["blocks"].tolist() == [3, -1, 2, 14]


@pytest.mark.parametrize(
    ("heading", "fuzzy", "expected"),
    [
        ("October 2024", False, "2024-10"),
        ("Otober 2024", False, "lost"),
        ("Otober 2024", True, "2024-01"),
    ],
)
def test_parse_heading(heading: str, fuzzy: bool, expected: str) -> None:
    assert coverage.parse_heading(heading, fuzzy=fuzzy) == expected


def test_gap_summary_counts_each_sign() -> None:
    frame = pd.DataFrame(
        {"registered": [3.0, 1.0, 0.0, np.nan], "allocation": [1.0, 1.0, 2.0, 5.0]}
    )
    assert coverage.gap_summary(frame)["records"].tolist() == [1, 1, 1]


# ------------------------------------------------------------------------------- reconcile
def test_compare_tables_flags_the_column_that_differs() -> None:
    ours = pd.DataFrame({"split": ["train", "val"], "n": [8, 2], "share": [0.1, 0.2]})
    theirs = ours.assign(n=[8, 3])
    table = reconcile.compare_tables(ours, theirs, key="split").set_index("column")
    assert table["different"].to_dict() == {"n": 1, "share": 0}
    with pytest.raises(reconcile.ReconciliationError, match="1 count"):
        reconcile.require_agreement(table.reset_index(), "class shares")


def test_compare_tables_fails_on_a_missing_row() -> None:
    ours = pd.DataFrame({"split": ["train", "val"], "n": [8, 2]})
    assert not reconcile.compare_tables(ours, ours.head(1), key="split")["agrees"].all()


def test_a_failed_pipeline_check_stops_the_run() -> None:
    log = pd.DataFrame({"name": ["window cells", "stations"], "status": ["fail", "pass"]})
    with pytest.raises(reconcile.ReconciliationError, match="window cells"):
        reconcile.require_no_failed_checks(log)


# ------------------------------------------------------------------------ load and render
def test_missing_input_names_the_command(tmp_path: Path) -> None:
    with pytest.raises(load.MissingInputError, match="ambagai data build"):
        load.read_labelled(tmp_path)


def test_read_labelled_drops_station_names(tmp_path: Path) -> None:
    path = tmp_path / load.LABELLED_FILE
    path.parent.mkdir(parents=True)
    pd.DataFrame({"station_id": ["BHS01"], "station": ["A"], "station_raw": ["A "]}).to_parquet(
        path
    )
    assert load.read_labelled(tmp_path).columns.tolist() == ["station_id"]


def test_example_median_leaves_out_the_zero() -> None:
    text = render.example_median(labelled(one_series([10, 0] + [10] * 10 + [12] * 12)), LABELS)
    assert "hold: 10, 0, 10" in text and "There are 11 values" in text and "M = 10" in text


def test_example_share_shows_each_step() -> None:
    assert "47 / 729 = 0.064, and 0.064 x 100 = 6.4 percent" in render.example_share("s", 47, 729)


def test_markdown_table_formats_and_clamps() -> None:
    lines = render.markdown_table(pd.DataFrame({"n": [1234], "text": ["x" * 90]})).split("\n")
    assert "1,234" in lines[2]
    assert max(len(part) for part in lines[1].strip("|").split("|")) == 41  # colon and 40 dashes


# -------------------------------------------------------------------------------- notebook
def notebook_source(kind: str) -> str:
    """All source of the notebook's ``kind`` cells as one string."""
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    return "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == kind)


@pytest.mark.parametrize("forbidden", ["data/raw", "interim", "read_excel", "openpyxl", "load_lrd"])
def test_notebook_code_reads_processed_data_only(forbidden: str) -> None:
    assert forbidden not in notebook_source("code")
