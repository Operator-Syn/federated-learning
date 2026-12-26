"""Ingestion: block detection, month from block position, raw text kept (T-DATA-01, T-DATA-02)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from ambagai.data.ingest import (
    IngestError,
    block_table,
    find_workbooks,
    ingest,
    medicine_from_filename,
)
from tests.synthetic_workbooks import fake_stations, write_workbook


@pytest.mark.parametrize(
    ("name", "medicine"),
    [
        ("Captorpil 25mg Sir Someone V2.xlsx", "Captorpil 25mg"),
        ("Losartan + HCTZ 50 12.5mg V2.xlsx", "Losartan + HCTZ 50 12.5mg"),
        ("Aspirin 80mg.xlsx", "Aspirin 80mg"),
    ],
)
def test_medicine_name_comes_from_the_file_name(name: str, medicine: str) -> None:
    assert medicine_from_filename(Path(name)) == medicine


def test_every_block_is_found_and_months_come_from_position(tmp_path: Path) -> None:
    write_workbook(
        tmp_path / "Med A 10mg V2.xlsx", "Med A 10mg", [2024, 2025], headers={(0, 3): "Aprill 2024"}
    )  # a misspelled header still opens a block
    cells = ingest(find_workbooks(tmp_path))
    assert len(block_table(cells)) == 24
    assert len(cells) == 24 * 47
    assert sorted(cells["band"].unique()) == [1, 2]
    assert sorted(cells["position"].unique()) == list(range(12))
    april = cells[(cells["band"] == 1) & (cells["position"] == 3)]
    assert set(april["header"]) == {"Aprill 2024"}


def test_raw_values_are_kept_as_text_and_stock_balance_is_read(tmp_path: Path) -> None:
    def values(s: int, b: int, m: int) -> tuple[object, object, object]:
        return (0, "Out of Stock", None) if s == 0 else (3, 3, 7)

    write_workbook(tmp_path / "Med.xlsx", "Med", [2025], values=values)
    cells = ingest(find_workbooks(tmp_path))
    first = cells[cells["station_raw"] == "Station 01"].iloc[0]
    assert first["allocation_raw"] == "0"
    assert first["distributed_raw"] == "Out of Stock"
    assert pd.isna(first["registered_raw"])
    assert cells["stock_balance_raw"].isna().all()


def test_a_block_without_47_stations_stops_ingestion(tmp_path: Path) -> None:
    write_workbook(tmp_path / "Short.xlsx", "Short", [2025], stations=fake_stations(46))
    with pytest.raises(IngestError, match="lists 46 stations, expected 47"):
        ingest(find_workbooks(tmp_path))
    assert len(ingest(find_workbooks(tmp_path), expected_stations=None)) == 12 * 46


def test_missing_or_empty_raw_directory_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(IngestError, match="does not exist"):
        find_workbooks(tmp_path / "nope")
    with pytest.raises(IngestError, match="no .xlsx"):
        find_workbooks(tmp_path)


def test_two_files_for_one_medicine_are_rejected(tmp_path: Path) -> None:
    write_workbook(tmp_path / "Med V1.xlsx", "Med", [2025])
    write_workbook(tmp_path / "Med V2.xlsx", "Med", [2025])
    with pytest.raises(IngestError, match="two workbooks map to medicine"):
        find_workbooks(tmp_path)
