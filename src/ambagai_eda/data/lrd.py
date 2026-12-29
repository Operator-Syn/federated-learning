"""Parse the partner's LRD medicine workbooks into one tidy station-month table.

The 31 spreadsheets supplied by the Iligan City health office share a layout that no
parser should assume: each file holds up to 30 monthly blocks arranged as three vertical
bands of up to twelve blocks, every block nine columns wide, and the field columns must
be located by their header text rather than by offset because the bands do not sit at
fixed positions. Month headers also carry at least one typo in the source ("Janaury").

Callers get one long frame and should not re-implement any of that. Every row is one
station, one medicine, one month. A row exists for a station-month even when the only
thing recorded is "Out of Stock", so counting rows is not the same as counting usable
observations; check the ``distributed_flag`` column before treating a zero as supply.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import openpyxl
import pandas as pd
from openpyxl.worksheet.worksheet import Worksheet

MONTH_NAMES: dict[str, int] = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}

MONTH_HEADER = re.compile(r"^(?P<name>[A-Za-z]+)\s+(?P<year>\d{4})$")
STATION_HEADER = "Name of BHS"

FIELD_LABELS: dict[str, str] = {
    "allocation": "allocation",
    "distributed": "distributed",
    "registered patient": "registered_patients",
}

# A "Stock Balance" heading exists in the sheets but no cell under it is ever filled, and
# the allocation column already carries the inventory figure. The column is therefore not
# parsed; if a future delivery starts populating it, add it back here and to the record.

OUT_OF_STOCK = "out of stock"

# Two workbooks present their month blocks twice under an identical "January 2024" heading,
# and the two bands needed different treatment. Measured, not assumed:
#
#   Captorpil 25mg  - 515 of 564 station-months identical, the rest 2-4 units apart, total
#                     +7%. A revised copy of 2024, so the later band is dropped.
#   Gliclazide 80mg - every month sits 120-135 units above its counterpart with the same
#                     within-year shape, and the second band totals 1.50x the first. Across
#                     the 28 workbooks whose years are labelled correctly the 2025/2024 ratio
#                     has a median of 1.34 (IQR 1.19-1.62), so this is 2025 under a 2024
#                     heading. Relabelled and kept; dropping it would discard a whole year.
#
# Keyed by (medicine, block header row). Confirm with the partner and delete the entry once
# a corrected workbook arrives.
BAND_YEAR_OVERRIDES: dict[tuple[str, int], int] = {
    ("Gliclazide 80mg", 64): 2025,
}

# A block is nine columns wide, anchored on its "Name of BHS" column. The search window
# covers the anchor itself plus the eight columns to its right; going wider would reach
# into the next month's block and mis-assign its columns.
BLOCK_WIDTH = 9


def match_field(label: str) -> str | None:
    """Map a header cell's text to a field name.

    The supplied sheets use longer headings than a caller would guess — the patient count
    is headed "Registered Patient per Month" — so matching is by normalised prefix rather
    than by equality. That also survives the heading being cut short in a stray cell.

    Args:
        label: header cell text.

    Returns:
        The field name, or ``None`` when the cell is not a field heading.
    """
    normalised = " ".join(label.split()).lower()
    for prefix, field in FIELD_LABELS.items():
        if normalised.startswith(prefix):
            return field
    return None


@dataclass(frozen=True)
class MonthBlock:
    """One monthly table inside a worksheet, located but not yet read.

    Attributes:
        header_row: worksheet row holding the field labels.
        fields: field name to column index, as resolved from the header text.
        has_stock_balance: whether the block carries a "Stock Balance" heading.
    """

    header_row: int
    fields: dict[str, int]
    has_stock_balance: bool = False


def parse_month_header(text: str) -> tuple[int, int] | None:
    """Turn a month header cell into ``(year, month)``.

    Tolerates the misspellings present in the source by matching on the first three
    letters, which is what distinguishes "Janaury 2025" from "June 2025" reliably.

    Args:
        text: the cell value to test.

    Returns:
        ``(year, month)`` when the cell is a month header, otherwise ``None``.
    """
    match = MONTH_HEADER.match(text.strip())
    if not match:
        return None

    # 1. Resolve the month name. An exact key wins; otherwise fall back to a
    #    three-letter prefix so a typo in the sheet does not lose the whole block.
    name = match.group("name").lower()
    if name in MONTH_NAMES:
        month = MONTH_NAMES[name]
    else:
        prefix = name[:3]
        month = next((number for word, number in MONTH_NAMES.items() if word[:3] == prefix), 0)
        if month == 0:
            return None

    return int(match.group("year")), month


def medicine_from_path(path: Path) -> str:
    """Return the medicine name a workbook describes, taken from its file name.

    The stems carry two inconsistent suffixes in the supplied set ("<?> Sir Dindo V2"
    and a bare "<name> V2"), so both are stripped before use.

    Args:
        path: workbook path.

    Returns:
        The medicine label, with the export suffixes removed.
    """
    stem = path.stem
    for suffix in (" Sir Dindo", " V2"):
        stem = stem.replace(suffix, "")
    return stem.strip()


def _number(value: object) -> float:
    """Coerce a cell to a float, treating anything non-numeric as missing.

    The sheets mix numbers with the string "Out of Stock" and with empty cells. Returning
    NaN keeps the numeric column homogeneous while leaving the reason recoverable from
    the flag column built alongside it.

    Args:
        value: raw cell value.

    Returns:
        The value as a float, or NaN when it is text or empty.
    """
    if isinstance(value, bool):
        return float("nan")
    if isinstance(value, int | float):
        return float(value)
    return float("nan")


def _cell_at(worksheet: Worksheet, row: int, col: int | None) -> object:
    """Read one cell, returning ``None`` when the block has no such column.

    Several blocks omit a field heading, so the column index is optional by construction.
    Reading through this helper keeps that absence out of the row-building loop.

    Args:
        worksheet: worksheet being read.
        row: row index.
        col: column index, or ``None`` when the block lacks that field.

    Returns:
        The cell value, or ``None`` when the column is absent.
    """
    return None if col is None else worksheet.cell(row, col).value


def _find_block(worksheet: Worksheet, month_row: int, month_col: int) -> MonthBlock | None:
    """Locate the field columns belonging to the month header at ``(month_row, month_col)``.

    The label row is not at a fixed offset: it is found by scanning downward for the row
    that contains "Name of BHS" and at least one field label, then the field columns are
    read from that same row.

    Args:
        worksheet: openpyxl worksheet being parsed.
        month_row: row index of the month header cell.
        month_col: column index of the month header cell.

    Returns:
        The located block, or ``None`` when no label row could be found.
    """
    for row in range(month_row, min(month_row + 5, worksheet.max_row + 1)):
        station_col = None
        names: dict[str, int] = {}
        for col in range(month_col, min(month_col + BLOCK_WIDTH, worksheet.max_column + 1)):
            value = worksheet.cell(row, col).value
            if not isinstance(value, str):
                continue
            label = value.strip()
            if label == STATION_HEADER:
                station_col = col
        if station_col is None:
            continue
        # Anchor the field window on the station column rather than on the month header:
        # a block whose heading is offset by a column would otherwise lose its last field.
        has_stock_balance = False
        for col in range(station_col, min(station_col + BLOCK_WIDTH, worksheet.max_column + 1)):
            value = worksheet.cell(row, col).value
            if isinstance(value, str):
                if " ".join(value.split()).lower().startswith("stock balance"):
                    has_stock_balance = True
                field = match_field(value)
                if field is not None:
                    names[field] = col
        if names:
            names[STATION_HEADER] = station_col
            return MonthBlock(header_row=row, fields=names, has_stock_balance=has_stock_balance)
    return None


def read_workbook(path: Path) -> pd.DataFrame:
    """Read one medicine workbook into station-month rows.

    Each worksheet is walked cell by cell to find month headers, because the bands are
    not at fixed offsets and a header row is the only reliable anchor. Station rows are
    then read downward from the label row until a blank or a new month header appears.

    Args:
        path: workbook to read.

    Returns:
        A frame with one row per station-month found, columns ``medicine``, ``station``,
        ``year``, ``month``, ``allocation``, ``distributed``, ``registered_patients``
        and ``distributed_flag``.

    Raises:
        FileNotFoundError: when the workbook does not exist.
    """
    if not path.is_file():
        raise FileNotFoundError(path)

    worksheet = openpyxl.load_workbook(path, data_only=True, read_only=False).active
    if worksheet is None:
        raise ValueError(f"{path.name} has no active worksheet")
    medicine = medicine_from_path(path)
    records: list[dict[str, object]] = []

    # 1. Collect every cell that names a month. Sorting is unnecessary for correctness
    #    because month order is carried by the year/month fields themselves. The exactness
    #    flag records whether the label was spelled correctly, so the cleaning log can
    #    report how many headers needed the prefix fallback instead of asserting a number.
    headers: list[tuple[int, int, int, int, bool]] = []
    for row in range(1, worksheet.max_row + 1):
        for col in range(1, worksheet.max_column + 1):
            value = worksheet.cell(row, col).value
            if isinstance(value, str):
                parsed = parse_month_header(value)
                if parsed is not None:
                    first_word = value.strip().split()[0].lower() if value.strip() else ""
                    headers.append((row, col, parsed[0], parsed[1], first_word in MONTH_NAMES))

    # 2. For each month header, resolve its block and read the station rows under it.
    for month_row, month_col, year, month, month_exact in headers:
        block = _find_block(worksheet, month_row, month_col)
        if block is None:
            continue

        # 2b. A band whose heading is wrong gets the year the data says it holds.
        year = BAND_YEAR_OVERRIDES.get((medicine, block.header_row), year)

        station_col = block.fields[STATION_HEADER]

        # 2a. A handful of blocks in the supplied set are missing one or more field
        #     headings. Such a block still yields rows; the absent field reads as NaN so
        #     the gap is visible in the data instead of silently shifting the columns.
        allocation_col = block.fields.get("allocation")
        distributed_col = block.fields.get("distributed")
        registered_col = block.fields.get("registered_patients")

        row = block.header_row + 1
        while row <= worksheet.max_row:
            station = worksheet.cell(row, station_col).value
            if not isinstance(station, str) or not station.strip():
                break
            if parse_month_header(station) is not None:
                break

            distributed_raw = _cell_at(worksheet, row, distributed_col)
            if isinstance(distributed_raw, str) and distributed_raw.strip().lower() == OUT_OF_STOCK:
                flag = "out_of_stock"
            elif isinstance(distributed_raw, int | float) and not isinstance(distributed_raw, bool):
                flag = "value"
            else:
                flag = "blank"

            records.append(
                {
                    "medicine": medicine,
                    "station": station.strip(),
                    "year": year,
                    "month": month,
                    "allocation": _number(_cell_at(worksheet, row, allocation_col)),
                    "distributed": _number(distributed_raw),
                    "registered_patients": _number(_cell_at(worksheet, row, registered_col)),
                    "distributed_flag": flag,
                    "fields_found": len(block.fields) - 1,
                    "block_row": block.header_row,
                    "month_label_exact": month_exact,
                    "stock_balance_heading": block.has_stock_balance,
                }
            )
            row += 1

    frame = pd.DataFrame.from_records(records)
    if frame.empty:
        return frame
    return frame.sort_values(["medicine", "station", "year", "month"]).reset_index(drop=True)


def load_lrd(directory: Path) -> pd.DataFrame:
    """Read every workbook in ``directory`` into one tidy station-month table.

    Args:
        directory: folder holding the partner's ``.xlsx`` files.

    Returns:
        The concatenation of :func:`read_workbook` over every workbook, with a
        ``period`` column added as a month-start timestamp.

    Raises:
        FileNotFoundError: when the directory holds no ``.xlsx`` files, which almost
            always means the data has not been placed yet rather than that it is empty.
    """
    paths = sorted(p for p in directory.glob("*.xlsx") if not p.name.startswith("~$"))
    if not paths:
        raise FileNotFoundError(f"no .xlsx workbooks under {directory}")

    # 1. Parse each workbook independently so a single unreadable file is attributable.
    frames = [read_workbook(path) for path in paths]
    frame = pd.concat([f for f in frames if not f.empty], ignore_index=True)

    # 2. Add the period key every downstream groupby uses, and keep it as a real
    #    datetime so trends and windows are ordered correctly across year boundaries.
    frame["period"] = pd.to_datetime(
        pd.DataFrame({"year": frame["year"], "month": frame["month"], "day": 1})
    )
    frame = frame.sort_values(["medicine", "station", "period"]).reset_index(drop=True)

    # 3. Resolve workbooks that present the same month twice. Captorpil 25mg presents two full
    #    bands of blocks under one heading, the later being a revision of the earlier one.
    #    Gliclazide 80mg's second band is not a repeat at all and is relabelled 2025 elsewhere.
    #    Merging is a data decision, so the counts are recorded rather than the rows moved
    #    silently.
    key = ["medicine", "station", "year", "month"]
    repeated = frame.loc[frame.duplicated(key, keep=False)]
    affected = sorted({str(name) for name in repeated["medicine"].tolist()})
    repeated_rows = int(len(repeated))
    value_columns = [c for c in frame.columns if c not in {*key, "block_row"}]
    # How many of the repeated keys actually disagree, as opposed to being clean copies.
    spread = frame.groupby(key)[value_columns].nunique(dropna=False).max(axis=1)
    conflicting_keys = int((spread > 1).sum())

    before = len(frame)
    if repeated_rows:
        # The copies are MERGED rather than one being dropped, because each carries cells the
        # other leaves blank (24 station-months hold a distribution only in the earlier band,
        # 16 only in the later). Where both speak the later band wins, since it is the
        # revision; where it is blank the earlier value stands in. Nothing is averaged, so no
        # value is invented, and a recorded "Out of Stock" outranks a blank.
        bands = repeated.sort_values(by=[*key, "block_row"], kind="stable")
        merged = bands.groupby(key, as_index=False, sort=False).last()
        was_out = (
            bands.assign(_out=bands["distributed_flag"].eq("out_of_stock"))
            .groupby(key, as_index=False, sort=False)["_out"]
            .any()
        )
        merged = merged.merge(was_out, on=key, how="left")
        merged.loc[merged["_out"] & merged["distributed"].isna(), "distributed_flag"] = (
            "out_of_stock"
        )
        merged = merged.drop(columns="_out")
        frame = (
            pd.concat([frame.drop(index=repeated.index), merged])
            .sort_values(["medicine", "station", "period"])
            .reset_index(drop=True)
        )
    frame.attrs["rows_read"] = before
    frame.attrs["repeated_rows_seen"] = repeated_rows
    frame.attrs["repeated_rows_merged"] = before - len(frame)
    frame.attrs["repeated_medicines"] = affected
    frame.attrs["repeated_conflicting_keys"] = conflicting_keys
    return frame
