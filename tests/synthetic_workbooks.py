"""Small synthetic workbooks in the partner layout, for the data tests (no partner data).

A workbook holds year bands of 12 month blocks, 9 columns per block: the month-year header, the
medicine label one row below it, the "Name of BHS" row, one row per station and a TOTAL row whose
station cell is blank. Station names are made up.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import openpyxl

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

Cell = tuple[object, object, object]  # allocation, distributed, registered
ValueFn = Callable[[int, int, int], Cell]  # (station index, band index, month index) -> cell


def fake_stations(n: int = 47) -> list[str]:
    return [f"Station {i + 1:02d}" for i in range(n)]


def default_values(station: int, band: int, month: int) -> Cell:
    """Allocation and registered vary smoothly; distributed equals allocation."""
    allocation = (station % 5) + band + (month % 3)
    registered = 2 * allocation
    return allocation, allocation, registered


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
    """
    stations = stations or fake_stations()
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    assert sheet is not None
    row = 1
    for band, year in enumerate(header_years):
        n_months = (months_per_band or {}).get(band, 12)
        for month in range(n_months):
            col = 1 + 9 * month
            text = (headers or {}).get((band, month), f"{MONTHS[month]} {year}")
            sheet.cell(row=row, column=col, value=text)
            sheet.cell(row=row + 1, column=col, value=medicine)
            for offset, heading in enumerate(HEADINGS):
                if heading is not None:
                    sheet.cell(row=row + 2, column=col + offset, value=heading)
            for s, name in enumerate(stations):
                allocation, distributed, registered = values(s, band, month)
                r = row + 3 + s
                sheet.cell(row=r, column=col, value=name)
                sheet.cell(row=r, column=col + 2, value=allocation)
                sheet.cell(row=r, column=col + 4, value=distributed)
                sheet.cell(row=r, column=col + 6, value=registered)
            sheet.cell(row=row + 3 + len(stations), column=col + 4, value="TOTAL: ")
        row += len(stations) + 6
    workbook.save(path)
    return path
