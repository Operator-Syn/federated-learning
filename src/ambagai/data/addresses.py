"""Spreadsheet cell addresses for the cell table (where a value sits in its workbook).

The cell table keeps, for every station row, the block it came from (``row0`` and ``col0`` are
the 0-based row and column of the block's month-year header). The quality checks and the
corrections file speak in the addresses a person sees in a spreadsheet program, such as ``G12``,
so this module turns block positions into those addresses.

Inside a block (plan 05, ingestion rules): the header sits at ``(row0, col0)``, the medicine label
one row below, the "Name of BHS" headings one row below that, and station ``i`` (0-based, in the
order the block lists them) at row ``row0 + 3 + i``. Fields sit at column offsets from ``col0``:
station ``+0``, allocation ``+2``, distributed ``+4``, registered ``+6``, stock balance ``+8``.
"""

from __future__ import annotations

import pandas as pd

from ambagai.data.ingest import OFFSETS

BLOCK_KEY = ["file", "sheet", "row0", "col0"]
# Cell-table column -> column offset from the block's first column, for the station-row fields.
FIELD_OFFSETS = {"station_raw": 0, **{f"{name}_raw": offset for name, offset in OFFSETS.items()}}
HEADER_ROW_OFFSET, LABEL_ROW_OFFSET, FIRST_STATION_ROW_OFFSET = 0, 1, 3


def column_letters(col: int) -> str:
    """Spreadsheet column letters of a 0-based column index: 0 -> "A", 25 -> "Z", 26 -> "AA".

    Args:
        col: 0-based column index.

    Returns:
        The column letters.
    """
    letters = ""
    number = col + 1  # bijective base 26: A..Z are 1..26
    while number:
        number, remainder = divmod(number - 1, 26)
        letters = chr(ord("A") + remainder) + letters
    return letters


def cell_address(row: int, col: int) -> str:
    """The A1-style address of a 0-based (row, column): (0, 0) -> "A1", (11, 6) -> "G12"."""
    return f"{column_letters(col)}{row + 1}"


def station_positions(cells: pd.DataFrame) -> pd.Series:
    """0-based position of each station row inside its block, in the order the block lists them.

    The cell table keeps each block's rows together and in reading order (``ingest``), so a
    running count within the block gives the position.

    Args:
        cells: The cell table.

    Returns:
        Position per row, aligned with ``cells``.
    """
    return cells.groupby(BLOCK_KEY, sort=False).cumcount()


def field_addresses(cells: pd.DataFrame, field: str) -> pd.Series:
    """The address of ``field`` (a cell-table column) for every row of the cell table.

    Args:
        cells: The cell table.
        field: ``header``, ``med_label`` or one of :data:`FIELD_OFFSETS`.

    Returns:
        One address per row, aligned with ``cells``.

    Raises:
        KeyError: For a column that does not come from one workbook cell.
    """
    if field == "header":
        rows, cols = cells["row0"] + HEADER_ROW_OFFSET, cells["col0"]
    elif field == "med_label":
        rows, cols = cells["row0"] + LABEL_ROW_OFFSET, cells["col0"]
    else:
        rows = cells["row0"] + FIRST_STATION_ROW_OFFSET + station_positions(cells)
        cols = cells["col0"] + FIELD_OFFSETS[field]
    return pd.Series(
        [cell_address(int(r), int(c)) for r, c in zip(rows, cols, strict=True)], index=cells.index
    )
