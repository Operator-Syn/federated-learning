"""Cleaning, year relabels and the window (T-DATA-03 to T-DATA-06)."""

from __future__ import annotations

import pandas as pd
import pytest

from ambagai.config.schema import DataConfig
from ambagai.data.clean import clean, flag_artefacts, parse_field, station_ids
from ambagai.data.relabel import RelabelError, parse_header, relabel, relabel_table
from ambagai.data.window import DuplicateCellError, apply_window, months_between


def cells(**columns: list[object]) -> pd.DataFrame:
    n = len(next(iter(columns.values()))) if columns else 1
    base: dict[str, list[object]] = {
        "file": ["f.xlsx"] * n,
        "medicine": ["Med"] * n,
        "sheet": ["Sheet1"] * n,
        "band": [1] * n,
        "position": [0] * n,
        "row0": [0] * n,
        "col0": [0] * n,
        "header": ["January 2025"] * n,
        "med_label": ["Med"] * n,
        "station_raw": [f" Station {i:02d} " for i in range(n)],
        "allocation_raw": ["1"] * n,
        "distributed_raw": ["1"] * n,
        "registered_raw": ["1"] * n,
        "stock_balance_raw": [None] * n,
    }
    base.update(columns)
    return pd.DataFrame(base)


def test_blank_zero_and_text_stay_apart() -> None:
    parsed = parse_field(pd.Series(["0", None, "", " 4 ", "Out of Stock"]))
    assert parsed["is_zero"].tolist() == [True, False, False, False, False]
    assert parsed["is_blank"].tolist() == [False, True, True, False, False]
    assert parsed["is_text"].tolist() == [False, False, False, False, True]
    assert parsed["value"].iloc[3] == 4.0 and parsed["value"].iloc[:3].isna().tolist() == [
        False,
        True,
        True,
    ]


def test_out_of_stock_and_refused_are_flagged_with_text_kept() -> None:
    frame = clean(cells(distributed_raw=["OUT OF STOCK", "Refuse", "Refused", "2"]), DataConfig())
    assert frame["out_of_stock"].tolist() == [True, False, False, False]
    assert frame["refused"].tolist() == [False, True, True, False]
    assert frame["distributed_text"].iloc[0] == "OUT OF STOCK"
    assert frame["distributed"].isna().tolist() == [True, True, True, False]


def test_station_ids_are_sorted_trimmed_and_stable() -> None:
    ids = station_ids(["  beta", "Alpha ", "beta", "Gamma"])
    assert ids["station"].tolist() == ["Alpha", "beta", "Gamma"]
    assert ids["station_id"].tolist() == ["BHS01", "BHS02", "BHS03"]
    frame = clean(cells(), DataConfig())
    assert frame["station"].iloc[0] == "Station 00" and frame["station_id"].iloc[0] == "BHS01"


def test_unknown_station_names_are_an_error() -> None:
    ids = pd.DataFrame({"station_id": ["BHS01"], "station": ["Station 00"]})
    with pytest.raises(ValueError, match="no station_id"):
        clean(cells(station_raw=["Station 00", "Station 99"]), DataConfig(), ids)


@pytest.mark.parametrize(
    ("header", "expected"),
    [("January 2025", (2025, 1)), ("Janaury 2025", (2025, 1)), ("Otober 2024", (2024, 10))],
)
def test_headers_parse_with_the_misspelling_map(header: str, expected: tuple[int, int]) -> None:
    assert parse_header(header, DataConfig().month_misspellings) == expected


@pytest.mark.parametrize("header", ["", "2025", "Smarch 2025", "May twenty"])
def test_unreadable_headers_raise(header: str) -> None:
    with pytest.raises(RelabelError):
        parse_header(header, {})


def test_relabel_table_includes_the_amlodipine_switch() -> None:
    assert relabel_table(DataConfig())["Amlodipine 10mg"] == {2: 2026}
    switched = DataConfig(amlodipine10_band2_year=2024)
    assert relabel_table(switched)["Amlodipine 10mg"] == {2: 2024}
    assert relabel_table(DataConfig())["Captorpil 25mg"] == {2: 2025}


def test_relabel_applies_the_band_year_and_position_month() -> None:
    frame = cells(
        medicine=["Captorpil 25mg", "Captorpil 25mg", "Other"],
        band=[1, 2, 2],
        position=[11, 0, 4],
        header=["December 2024", "January 2024", "June 2024"],
    )
    out = relabel(clean(frame, DataConfig()), DataConfig())
    assert out["period"].tolist() == ["2024-12", "2025-01", "2024-05"]
    assert out["year_relabelled"].tolist() == [False, True, False]
    assert out["month_header_mismatch"].tolist() == [False, False, True]
    by_header = relabel(clean(frame, DataConfig()), DataConfig(month_from_block_position=False))
    assert by_header["period"].iloc[2] == "2024-06"


def test_metformin_may_2025_block_is_flagged() -> None:
    frame = pd.DataFrame(
        {"medicine": ["Metformin 500mg", "Metformin 500mg"], "period": ["2025-05", "2025-06"]}
    )
    assert flag_artefacts(frame, DataConfig())["artefact_distributed_copy"].tolist() == [
        True,
        False,
    ]


def test_window_keeps_both_ends_and_rejects_duplicates() -> None:
    frame = pd.DataFrame(
        {
            "medicine": ["M"] * 4,
            "station_id": ["BHS01"] * 4,
            "period": ["2023-12", "2024-01", "2025-12", "2026-01"],
        }
    )
    assert apply_window(frame, ("2024-01", "2025-12"))["period"].tolist() == [
        "2024-01",
        "2025-12",
    ]
    with pytest.raises(DuplicateCellError):
        apply_window(pd.concat([frame, frame]), ("2024-01", "2025-12"))
    assert len(months_between("2024-01", "2025-12")) == 24
