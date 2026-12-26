"""Read the raw workbooks into a cell table (block detection, month from block position).

Port of ``docs/plan/reference/data-check-scripts/parse_blocks.py`` (plan chapter 05, stage 1).

Layout of a workbook: year bands of month blocks, 9 columns per block. A block starts at every
cell reading "Name of BHS"; the month-year header is two rows above it and the medicine label one
row above. Station rows follow until the first blank name. Offsets inside a block, counted from
its first column: station ``+0``, allocation ``+2``, distributed ``+4``, registered ``+6`` and
stock balance ``+8`` (T-DATA-02: the "Stock Balance" heading sits at ``+8`` in most blocks, and
every one of its cells is blank in the delivered files).

Blocks are found by the "Name of BHS" cell, never by parsing header text, so a misspelled header
cannot hide a block. A band is one row of blocks that starts in the sheet's first column, and the
block's position in that row is its month (``position`` 0 = January).

Raw values are kept as text (``None`` stays missing) so that the cleaning stage, not the reader,
decides what counts as a number.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import openpyxl
import pandas as pd

BLOCK_WIDTH = 9
BLOCK_MARKER = "name of bhs"
OFFSETS = {"allocation": 2, "distributed": 4, "registered": 6, "stock_balance": 8}
N_STATIONS = 47

# File names carry a trailing version tag from the sender ("... Sir <name> V2" or "... V2"); the
# medicine name is what comes before it. Files without the tag keep their stem as the name.
_SENDER_TAG = re.compile(r"(\s+Sir\s+\S+)?\s+V\d+$")

CELL_COLUMNS = [
    "file",
    "medicine",
    "sheet",
    "band",
    "position",
    "row0",
    "col0",
    "header",
    "med_label",
    "station_raw",
    "allocation_raw",
    "distributed_raw",
    "registered_raw",
    "stock_balance_raw",
]


class IngestError(RuntimeError):
    """The raw workbooks do not have the layout the pipeline expects."""


@dataclass(frozen=True)
class RawFile:
    """One workbook found under the raw directory."""

    path: Path
    medicine: str
    sha256: str
    n_bytes: int


def medicine_from_filename(path: Path) -> str:
    """Return the medicine name a workbook's file name stands for (plan 05, ingestion rules)."""
    return _SENDER_TAG.sub("", path.stem).strip()


def sha256_of(path: Path) -> str:
    """Hex SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_workbooks(raw_dir: Path) -> list[RawFile]:
    """List every ``.xlsx`` under ``raw_dir`` (recursively), sorted by medicine name.

    Spreadsheet lock files (``~$...``) are skipped. Two files that map to the same medicine are an
    error, because the cell key (medicine, station, month) would no longer be unique.
    """
    if not raw_dir.is_dir():
        raise IngestError(f"raw data directory {raw_dir} does not exist")
    files = [p for p in sorted(raw_dir.rglob("*.xlsx")) if not p.name.startswith("~$")]
    found: dict[str, RawFile] = {}
    for path in files:
        medicine = medicine_from_filename(path)
        if medicine in found:
            raise IngestError(
                f"two workbooks map to medicine {medicine!r}: {found[medicine].path} and {path}"
            )
        found[medicine] = RawFile(path, medicine, sha256_of(path), path.stat().st_size)
    if not found:
        raise IngestError(f"no .xlsx workbooks found under {raw_dir}")
    return [found[name] for name in sorted(found)]


def _text(value: object) -> str | None:
    """A cell value as text, or None for an empty cell."""
    if value is None:
        return None
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _cell(row: tuple[object, ...], col: int) -> object:
    return row[col] if col < len(row) else None


def _is_marker(value: object) -> bool:
    return isinstance(value, str) and value.strip().lower().startswith(BLOCK_MARKER)


def read_workbook(
    path: Path, medicine: str, expected_stations: int | None = N_STATIONS
) -> list[dict[str, object]]:
    """Read every block of one workbook into cell records (one per station row).

    Raises:
        IngestError: when a block does not list ``expected_stations`` stations (pass ``None`` to
            skip the check, as the small synthetic workbooks in the tests do).
    """
    workbook = openpyxl.load_workbook(path, data_only=True, read_only=True)
    records: list[dict[str, object]] = []
    try:
        for sheet in workbook.worksheets:
            rows = [tuple(row) for row in sheet.iter_rows(values_only=True)]
            width = max((len(row) for row in rows), default=0)
            band = 0
            for i in range(len(rows) - 2):
                for col in range(0, width, BLOCK_WIDTH):
                    if not _is_marker(_cell(rows[i + 2], col)):
                        continue
                    if col == 0:
                        band += 1
                    header = _text(_cell(rows[i], col))
                    med_label = _text(_cell(rows[i + 1], col))
                    k = i + 3
                    block: list[dict[str, object]] = []
                    while k < len(rows) and _cell(rows[k], col) not in (None, ""):
                        row = rows[k]
                        record: dict[str, object] = {
                            "file": path.name,
                            "medicine": medicine,
                            "sheet": sheet.title,
                            "band": band,
                            "position": col // BLOCK_WIDTH,
                            "row0": i,
                            "col0": col,
                            "header": header.strip() if header else None,
                            "med_label": med_label.strip() if med_label else None,
                            "station_raw": _text(_cell(row, col)),
                        }
                        for name, offset in OFFSETS.items():
                            record[f"{name}_raw"] = _text(_cell(row, col + offset))
                        block.append(record)
                        k += 1
                    if expected_stations is not None and len(block) != expected_stations:
                        raise IngestError(
                            f"{path.name} sheet {sheet.title!r} block at row {i}, column {col} "
                            f"lists {len(block)} stations, expected {expected_stations}"
                        )
                    records.extend(block)
    finally:
        workbook.close()
    return records


def ingest(files: Iterable[RawFile], expected_stations: int | None = N_STATIONS) -> pd.DataFrame:
    """Read all workbooks into the cell table (``interim/cells.parquet``)."""
    records: list[dict[str, object]] = []
    for raw in files:
        records.extend(read_workbook(raw.path, raw.medicine, expected_stations))
    frame = pd.DataFrame.from_records(records, columns=CELL_COLUMNS)
    for column in ("band", "position", "row0", "col0"):
        frame[column] = frame[column].astype("int64")
    return frame


def block_table(cells: pd.DataFrame) -> pd.DataFrame:
    """One row per block with its station count (for the count checks)."""
    keys = ["medicine", "sheet", "band", "position", "row0", "col0"]
    return cells.groupby(keys, sort=True).size().rename("n_rows").reset_index()
