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
    """The medicine name is read from the file name, with the sender's tag (name, version) dropped.

    Plan 05 section 1: the name comes from the file, and the misspelled ``Captorpil`` stays as the
    file has it (the display name is corrected in ``medicine_groups.csv`` instead).
    """
    assert medicine_from_filename(Path(name)) == medicine


def test_every_block_is_found_and_months_come_from_position(tmp_path: Path) -> None:
    """Every block is found by its "Name of BHS" cell and gets its month from its position.

    Two bands of 12 blocks give 24 blocks of 47 stations. Band 1, month 3 carries the misspelled
    header "Aprill 2024": it must still open a block, because blocks are found by the "Name of BHS"
    cell and not by parsing header text (plan 05 section 1, T-DATA-01).
    """
    write_workbook(
        tmp_path / "Med A 10mg V2.xlsx", "Med A 10mg", [2024, 2025], headers={(0, 3): "Aprill 2024"}
    )  # a misspelled header still opens a block
    cells = ingest(find_workbooks(tmp_path))
    assert len(block_table(cells)) == 24
    assert len(cells) == 24 * 47
    assert sorted(cells["band"].unique()) == [1, 2]  # bands are counted from 1 in the cells table
    assert sorted(cells["position"].unique()) == list(range(12))
    april = cells[(cells["band"] == 1) & (cells["position"] == 3)]
    assert set(april["header"]) == {"Aprill 2024"}  # the raw header text is kept unchanged


def test_raw_values_are_kept_as_text_and_stock_balance_is_read(tmp_path: Path) -> None:
    """Raw cells are kept as text (blank stays blank) and the stock balance column is carried.

    Station 01 gets a zero allocation, an "Out of Stock" note and a blank registered cell, so the
    three raw cases cleaning has to keep apart (zero, text, blank) all reach the cells table
    (T-DATA-01). The synthetic sheet writes no stock balance values, so that column is all blank,
    as in the partner files (T-DATA-02).
    """

    def values(s: int, b: int, m: int) -> tuple[object, object, object]:
        """Give station 0 a zero, a text note and a blank; every other station plain numbers."""
        return (0, "Out of Stock", None) if s == 0 else (3, 3, 7)

    write_workbook(tmp_path / "Med.xlsx", "Med", [2025], values=values)
    cells = ingest(find_workbooks(tmp_path))
    first = cells[cells["station_raw"] == "Station 01"].iloc[0]
    assert first["allocation_raw"] == "0"
    assert first["distributed_raw"] == "Out of Stock"
    assert pd.isna(first["registered_raw"])
    assert cells["stock_balance_raw"].isna().all()


def test_a_block_without_47_stations_stops_ingestion(tmp_path: Path) -> None:
    """A block that lists other than 47 stations raises, unless the check is switched off.

    Plan 05 section 1 asks to assert 47 stations per block (T-DATA-01). With the check off
    (``expected_stations=None``) the same file reads as 12 blocks of 46 stations.
    """
    write_workbook(tmp_path / "Short.xlsx", "Short", [2025], stations=fake_stations(46))
    with pytest.raises(IngestError, match="lists 46 stations, expected 47"):
        ingest(find_workbooks(tmp_path))
    assert len(ingest(find_workbooks(tmp_path), expected_stations=None)) == 12 * 46


def test_missing_or_empty_raw_directory_is_an_error(tmp_path: Path) -> None:
    """A raw directory that is missing, or holds no workbooks, raises a clear ``IngestError``.

    This keeps a build from running on nothing and writing empty tables (T-DATA-01).
    """
    with pytest.raises(IngestError, match="does not exist"):
        find_workbooks(tmp_path / "nope")
    with pytest.raises(IngestError, match="no .xlsx"):
        find_workbooks(tmp_path)  # exists but is empty


def test_two_files_for_one_medicine_are_rejected(tmp_path: Path) -> None:
    """Two workbooks whose names map to the same medicine raise instead of doubling its cells.

    ``Med V1.xlsx`` and ``Med V2.xlsx`` both name medicine ``Med``; reading both would give two
    records for every (station, medicine, month), which the window later forbids (T-DATA-01,
    T-DATA-06).
    """
    write_workbook(tmp_path / "Med V1.xlsx", "Med", [2025])
    write_workbook(tmp_path / "Med V2.xlsx", "Med", [2025])
    with pytest.raises(IngestError, match="two workbooks map to medicine"):
        find_workbooks(tmp_path)
