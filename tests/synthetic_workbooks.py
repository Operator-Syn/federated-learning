"""Small synthetic workbooks in the partner layout, for the data tests (no partner data).

A workbook holds year bands of 12 month blocks, 9 columns per block: the month-year header, the
medicine label one row below it, the "Name of BHS" row, one row per station and a TOTAL row whose
station cell is blank. Station names are made up.

The layout follows the ingestion rules in plan 05 section 1: inside a block the station name sits
at column offset +0, allocation at +2, distributed at +4, registered at +6 and the "Stock Balance"
heading at +8 (T-DATA-01, T-DATA-02).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import openpyxl
from openpyxl.worksheet.worksheet import Worksheet

MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
HEADINGS = (
    "Name of BHS",
    None,
    "Allocation for BHS",
    None,
    "Distributed to BHS",
    None,
    "Registered Patient per Month",
    None,
    "Stock Balance",
)

# Allocation, distributed and registered. A workbook cell can hold anything, mistakes included.
Cell = tuple[Any, Any, Any]
ValueFn = Callable[[int, int, int], Cell]  # (station index, band index, month index) -> cell

_BLOCK_WIDTH = 9  # columns per month block (plan 05 section 1)
_MONTHS_PER_BAND = 12
_ALLOCATION_OFFSET = 2
_DISTRIBUTED_OFFSET = 4
_REGISTERED_OFFSET = 6
_BAND_GAP_ROWS = 6  # header, label, headings, TOTAL and two blank rows around the station rows


def fake_stations(n: int = 47) -> list[str]:
    """Return ``n`` made-up station names, ``Station 01`` to ``Station nn``.

    The default of 47 matches the number of barangay health stations every real block lists, so
    a workbook built from these names passes the 47-station check in ingestion (T-DATA-01).

    Args:
        n: How many station names to make.

    Returns:
        The names, zero-padded to two digits so they sort in station order.
    """
    return [f"Station {i + 1:02d}" for i in range(n)]


def default_values(station: int, band: int, month: int) -> Cell:
    """Return simple, varied cell values for one station-month.

    Allocation and registered vary smoothly; distributed equals allocation. The values are small
    non-negative integers so cleaning and labelling see ordinary numbers:

        allocation = (station mod 5) + band + (month mod 3)
        registered = 2 x allocation

    For station 7, band 1 and month 4 this gives allocation 2 + 1 + 1 = 4 and registered 8.

    Args:
        station: Station index, counted from 0.
        band: Band index, counted from 0.
        month: Month index inside the band, counted from 0.

    Returns:
        The (allocation, distributed, registered) values.
    """
    allocation = (station % 5) + band + (month % 3)
    registered = 2 * allocation
    return allocation, allocation, registered


def _write_block_head(sheet: Worksheet, row: int, col: int, header: str, medicine: str) -> None:
    """Write the three heading rows of one month block.

    Ingestion finds a block by its "Name of BHS" cell and reads the month-year header two rows
    above it and the medicine label one row above it (plan 05 section 1).

    Args:
        sheet: Sheet to write into.
        row: Row of the month-year header (1-based).
        col: First column of the block (1-based).
        header: Month-year header text, such as ``"January 2025"``.
        medicine: Medicine label written under the header.
    """
    sheet.cell(row=row, column=col, value=header)
    sheet.cell(row=row + 1, column=col, value=medicine)
    for offset, heading in enumerate(HEADINGS):
        if heading is not None:  # the None slots are the unused odd columns of the block
            sheet.cell(row=row + 2, column=col + offset, value=heading)


def _write_station_rows(
    sheet: Worksheet,
    first_row: int,
    col: int,
    stations: list[str],
    values: ValueFn,
    band: int,
    month: int,
) -> None:
    """Write one row per station into a block, at the column offsets ingestion reads.

    Args:
        sheet: Sheet to write into.
        first_row: Row of the first station (1-based).
        col: First column of the block (1-based).
        stations: Station names, one per row.
        values: Gives (allocation, distributed, registered) for (station, band, month).
        band: Band index of the block, counted from 0.
        month: Month index of the block inside its band, counted from 0.
    """
    for s, name in enumerate(stations):
        allocation, distributed, registered = values(s, band, month)
        r = first_row + s
        sheet.cell(row=r, column=col, value=name)
        sheet.cell(row=r, column=col + _ALLOCATION_OFFSET, value=allocation)
        sheet.cell(row=r, column=col + _DISTRIBUTED_OFFSET, value=distributed)
        sheet.cell(row=r, column=col + _REGISTERED_OFFSET, value=registered)


def _write_block(
    sheet: Worksheet,
    row: int,
    month: int,
    header: str,
    medicine: str,
    stations: list[str],
    values: ValueFn,
    band: int,
) -> None:
    """Write one month block: heading rows, station rows and the TOTAL row.

    The TOTAL row has a blank station cell, which is where ingestion stops reading stations. Its
    text sits in the distributed column, as in the partner files.

    Args:
        sheet: Sheet to write into.
        row: Row of the band's month-year headers (1-based).
        month: Month index inside the band, counted from 0; it picks the block's columns.
        header: Month-year header text for this block.
        medicine: Medicine label.
        stations: Station names.
        values: Gives (allocation, distributed, registered) for (station, band, month).
        band: Band index, counted from 0.
    """
    col = 1 + _BLOCK_WIDTH * month  # month 0 starts at column A, month 1 at column J, and so on
    _write_block_head(sheet, row, col, header, medicine)
    _write_station_rows(sheet, row + 3, col, stations, values, band, month)
    sheet.cell(row=row + 3 + len(stations), column=col + _DISTRIBUTED_OFFSET, value="TOTAL: ")


def _write_band(
    sheet: Worksheet,
    row: int,
    band: int,
    year: int,
    n_months: int,
    medicine: str,
    stations: list[str],
    values: ValueFn,
    headers: dict[tuple[int, int], str],
) -> None:
    """Write one year band: ``n_months`` month blocks side by side, starting at ``row``.

    Args:
        sheet: Sheet to write into.
        row: Row of the band's month-year headers (1-based).
        band: Band index, counted from 0.
        year: Year written in the default headers.
        n_months: How many month blocks the band holds (12 unless cut short).
        medicine: Medicine label.
        stations: Station names.
        values: Gives (allocation, distributed, registered) for (station, band, month).
        headers: Header text overrides keyed by (band index, month index).
    """
    for month in range(n_months):
        text = headers.get((band, month), f"{MONTHS[month]} {year}")
        _write_block(sheet, row, month, text, medicine, stations, values, band)


def write_workbook(
    path: Path,
    medicine: str,
    header_years: list[int],
    stations: list[str] | None = None,
    values: ValueFn = default_values,
    headers: dict[tuple[int, int], str] | None = None,
    months_per_band: dict[int, int] | None = None,
) -> Path:
    """Write one workbook with a band per entry of ``header_years``.

    ``headers`` overrides the header text of (band index, month index); ``months_per_band`` cuts
    a band short (Aspirin 80mg ends in September, for example).

    Bands stack downwards. Each band takes the station rows plus 6 more rows (header, label,
    headings, TOTAL and two blank rows), so with 47 stations band 0 starts at row 1 and band 1 at
    row 1 + 47 + 6 = 54.

    Args:
        path: Where to save the workbook.
        medicine: Medicine label written in every block.
        header_years: Year written in each band's headers; one band per entry.
        stations: Station names; an empty or missing list means ``fake_stations()``.
        values: Gives (allocation, distributed, registered) for (station, band, month).
        headers: Header text overrides keyed by (band index, month index).
        months_per_band: Month block counts keyed by band index; missing bands get 12.

    Returns:
        ``path``, so a caller can write and use the file in one expression.
    """
    stations = stations or fake_stations()
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    assert isinstance(sheet, Worksheet)  # a new workbook always opens with one worksheet
    row = 1
    for band, year in enumerate(header_years):
        n_months = (months_per_band or {}).get(band, _MONTHS_PER_BAND)
        _write_band(sheet, row, band, year, n_months, medicine, stations, values, headers or {})
        row += len(stations) + _BAND_GAP_ROWS
    workbook.save(path)
    return path
