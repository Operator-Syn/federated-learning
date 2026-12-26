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
from typing import Any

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


WHERE_WORKBOOKS_GO = (
    "Run ambagai from the repository root, and copy the dataset folder (the 31 workbooks listed "
    "in data/lrd-manifest.json; ask the repository owner for it) into data/raw/."
)


class IngestError(RuntimeError):
    """The raw workbooks do not have the layout the pipeline expects."""


@dataclass(frozen=True)
class RawFile:
    """One workbook found under the raw directory.

    Attributes:
        path: where the workbook lives.
        medicine: the medicine name taken from the file name.
        sha256: hex SHA-256 of the file, used by the build manifest to spot changed inputs.
        n_bytes: file size in bytes.
    """

    path: Path
    medicine: str
    sha256: str
    n_bytes: int


@dataclass(frozen=True)
class _BlockPosition:
    """Where one month block sits in a sheet.

    Attributes:
        row0: 0-based row of the block's month-year header (the "Name of BHS" row is ``row0 + 2``).
        col0: 0-based first column of the block.
        band: 1-based number of the year band the block belongs to.
    """

    row0: int
    col0: int
    band: int


def medicine_from_filename(path: Path) -> str:
    """Return the medicine name a workbook's file name stands for (plan 05, ingestion rules).

    Args:
        path: the workbook's path; only its stem is used.

    Returns:
        The stem without the sender's version tag, for example "Captorpil 25mg Sir Someone V2"
        gives "Captorpil 25mg". A stem without the tag comes back unchanged (trimmed).
    """
    return _SENDER_TAG.sub("", path.stem).strip()


def sha256_of(path: Path) -> str:
    """Return the hex SHA-256 of a file, read in 64 KiB chunks so large files are not loaded whole.

    Args:
        path: the file to hash.

    Returns:
        The 64-character lower-case hex digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        # iter() with a sentinel keeps reading until read() returns empty bytes (end of file).
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_workbooks(raw_dir: Path) -> list[RawFile]:
    """List every ``.xlsx`` under ``raw_dir`` (recursively), sorted by medicine name.

    Spreadsheet lock files (``~$...``) are skipped. Two files that map to the same medicine are an
    error, because the cell key (medicine, station, month) would no longer be unique.

    Args:
        raw_dir: the raw data directory (``data/raw`` in a build).

    Returns:
        One :class:`RawFile` per workbook, in alphabetical order of medicine name.

    Raises:
        IngestError: when ``raw_dir`` is missing, holds no workbook, or two workbooks give the
            same medicine name.
    """
    if not raw_dir.is_dir():
        raise IngestError(f"raw data directory {raw_dir} does not exist. {WHERE_WORKBOOKS_GO}")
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
        raise IngestError(f"no .xlsx workbooks found under {raw_dir}. {WHERE_WORKBOOKS_GO}")
    return [found[name] for name in sorted(found)]


def _text(value: object) -> str | None:
    """Return a cell value as text, or None for an empty cell.

    Whole floats lose their ".0" (``3.0`` becomes ``"3"``) so that a count typed as a number and
    one typed as text read the same; every other value goes through ``str``.
    """
    if value is None:
        return None
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _stripped(value: object) -> str | None:
    """Return a header or label cell as trimmed text, or None when it is empty or blank text."""
    text = _text(value)
    return text.strip() if text else None


def _cell(row: tuple[object, ...], col: int) -> object:
    """Return the value at ``col`` of a sheet row, or None past the row's last cell.

    Read-only openpyxl rows can be shorter than the sheet width, so a missing cell means empty.
    """
    return row[col] if col < len(row) else None


def _is_marker(value: object) -> bool:
    """Tell whether a cell opens a block: text starting with "Name of BHS", any case or spacing."""
    return isinstance(value, str) and value.strip().lower().startswith(BLOCK_MARKER)


def _sheet_rows(sheet: Any) -> list[tuple[object, ...]]:
    """Return every row of an openpyxl worksheet as a tuple of cell values (top to bottom).

    ``sheet`` is typed ``Any`` because openpyxl ships no type information.
    """
    return [tuple(row) for row in sheet.iter_rows(values_only=True)]


def _block_positions(rows: list[tuple[object, ...]]) -> list[_BlockPosition]:
    """Find every block in a sheet, in reading order (row by row, left to right).

    A block is any "Name of BHS" cell on a 9-column grid; its header row ``row0`` is two rows
    above. A marker in the first column starts a new year band, so the band counter goes up there
    before the block is recorded (plan 05, ingestion rules).

    Args:
        rows: the sheet's rows from :func:`_sheet_rows`.

    Returns:
        The block positions; the order decides the order of the cell records.
    """
    width = max((len(row) for row in rows), default=0)
    positions: list[_BlockPosition] = []
    band = 0
    # Stop two rows early: the marker of a block whose header is row i sits at row i + 2.
    for i in range(len(rows) - 2):
        for col in range(0, width, BLOCK_WIDTH):
            if not _is_marker(_cell(rows[i + 2], col)):
                continue
            if col == 0:
                band += 1
            positions.append(_BlockPosition(row0=i, col0=col, band=band))
    return positions


def _station_rows(
    rows: list[tuple[object, ...]], block: _BlockPosition
) -> list[tuple[object, ...]]:
    """Return the station rows of one block: from below the marker row down to the first blank name.

    The first station sits at ``row0 + 3`` (header, medicine label, marker, then stations). The
    TOTAL row that closes a block has a blank station cell, so it is never read.
    """
    found: list[tuple[object, ...]] = []
    k = block.row0 + 3
    while k < len(rows) and _cell(rows[k], block.col0) not in (None, ""):
        found.append(rows[k])
        k += 1
    return found


def _station_record(
    row: tuple[object, ...], block: _BlockPosition, context: dict[str, object]
) -> dict[str, object]:
    """Build the cell record of one station row, in ``CELL_COLUMNS`` order.

    Args:
        row: the station's sheet row.
        block: the block the row belongs to.
        context: the fields shared by the whole block (file, medicine, sheet, header, med_label).

    Returns:
        One record. ``position`` is the block's index in its band (``col0 // 9``, 0 = January);
        each field is read at its offset from the block's first column (``OFFSETS``).
    """
    record: dict[str, object] = {
        "file": context["file"],
        "medicine": context["medicine"],
        "sheet": context["sheet"],
        "band": block.band,
        "position": block.col0 // BLOCK_WIDTH,
        "row0": block.row0,
        "col0": block.col0,
        "header": context["header"],
        "med_label": context["med_label"],
        "station_raw": _text(_cell(row, block.col0)),
    }
    for name, offset in OFFSETS.items():
        record[f"{name}_raw"] = _text(_cell(row, block.col0 + offset))
    return record


def _check_station_count(
    n_found: int, expected: int | None, path: Path, sheet_title: str, block: _BlockPosition
) -> None:
    """Raise when a block does not list the expected number of stations.

    Raises:
        IngestError: when ``expected`` is not None and differs from ``n_found``.
    """
    if expected is not None and n_found != expected:
        raise IngestError(
            f"{path.name} sheet {sheet_title!r} block at row {block.row0}, column {block.col0} "
            f"lists {n_found} stations, expected {expected}"
        )


def _read_sheet(
    rows: list[tuple[object, ...]],
    title: str,
    path: Path,
    medicine: str,
    expected_stations: int | None,
) -> list[dict[str, object]]:
    """Read every block of one worksheet into cell records, block by block in reading order.

    Args:
        rows: the sheet's rows from :func:`_sheet_rows`.
        title: the sheet's name, stored on every record.
        path: the workbook, for the file name on every record and in error messages.
        medicine: the medicine name to put on every record.
        expected_stations: the station count every block must list (``None`` skips the check).

    Returns:
        The sheet's cell records.

    Raises:
        IngestError: when a block's station count is not ``expected_stations``.
    """
    records: list[dict[str, object]] = []
    for block in _block_positions(rows):
        context: dict[str, object] = {
            "file": path.name,
            "medicine": medicine,
            "sheet": title,
            "header": _stripped(_cell(rows[block.row0], block.col0)),
            "med_label": _stripped(_cell(rows[block.row0 + 1], block.col0)),
        }
        stations = _station_rows(rows, block)
        _check_station_count(len(stations), expected_stations, path, title, block)
        records.extend(_station_record(row, block, context) for row in stations)
    return records


def read_workbook(
    path: Path, medicine: str, expected_stations: int | None = N_STATIONS
) -> list[dict[str, object]]:
    """Read every block of one workbook into cell records (one per station row).

    Sheets are read in workbook order and blocks in reading order inside each sheet.

    Args:
        path: the workbook.
        medicine: the medicine name to put on every record.
        expected_stations: the station count every block must list (47).

    Returns:
        The cell records, keyed by ``CELL_COLUMNS``.

    Raises:
        IngestError: when a block does not list ``expected_stations`` stations (pass ``None`` to
            skip the check, as the small synthetic workbooks in the tests do).
    """
    # data_only=True reads cached formula results instead of formula text (the TOTAL rows).
    workbook = openpyxl.load_workbook(path, data_only=True, read_only=True)
    records: list[dict[str, object]] = []
    try:
        for sheet in workbook.worksheets:
            rows = _sheet_rows(sheet)
            records.extend(_read_sheet(rows, sheet.title, path, medicine, expected_stations))
    finally:
        # Read-only workbooks keep the file handle open until closed.
        workbook.close()
    return records


def ingest(files: Iterable[RawFile], expected_stations: int | None = N_STATIONS) -> pd.DataFrame:
    """Read all workbooks into the cell table (``interim/cells.parquet``).

    Args:
        files: the workbooks from :func:`find_workbooks`.
        expected_stations: the station count every block must list (``None`` skips the check).

    Returns:
        One row per station cell with the columns of ``CELL_COLUMNS``; the four position columns
        are ``int64`` and the raw values stay text.

    Raises:
        IngestError: when a block's station count is wrong.
    """
    records: list[dict[str, object]] = []
    for raw in files:
        records.extend(read_workbook(raw.path, raw.medicine, expected_stations))
    frame = pd.DataFrame.from_records(records, columns=CELL_COLUMNS)
    # Fix the integer dtype so an empty table and a full one have the same schema.
    for column in ("band", "position", "row0", "col0"):
        frame[column] = frame[column].astype("int64")
    return frame


def block_table(cells: pd.DataFrame) -> pd.DataFrame:
    """Count the station rows of every block (for the block and station count checks).

    Args:
        cells: the cell table from :func:`ingest` (or a later stage that keeps its key columns).

    Returns:
        One row per block, sorted by its key (medicine, sheet, band, position, row0, col0), with
        the station count in ``n_rows``.
    """
    keys = ["medicine", "sheet", "band", "position", "row0", "col0"]
    return cells.groupby(keys, sort=True).size().rename("n_rows").reset_index()


def compare_with_manifest(
    files: list[RawFile], manifest: dict[str, object]
) -> tuple[list[str], list[str]]:
    """Name the manifest workbooks that are missing and the workbooks the manifest does not list.

    Files are matched by SHA-256, so a renamed copy still matches and an edited copy does not.

    Args:
        files: The workbooks found under the raw directory.
        manifest: ``data/lrd-manifest.json`` as read from disk.

    Returns:
        ``(missing, unknown)``: manifest file names with no matching workbook, and the paths of
        workbooks whose hash the manifest does not list, both sorted.
    """
    listed = manifest.get("files", [])
    assert isinstance(listed, list)
    by_hash = {str(entry["sha256"]): str(entry["filename"]) for entry in listed}
    found = {raw.sha256 for raw in files}
    missing = sorted(name for sha, name in by_hash.items() if sha not in found)
    unknown = sorted(str(raw.path) for raw in files if raw.sha256 not in by_hash)
    return missing, unknown


def renamed_workbooks(files: list[RawFile], manifest: dict[str, object]) -> list[tuple[str, str]]:
    """Name the workbooks whose contents the manifest lists under another file name.

    A second download of the same file often gets " (1)" added to its name. The contents still
    match, but the medicine name comes from the file name, so the name has to match too.

    Args:
        files: The workbooks found under the raw directory.
        manifest: ``data/lrd-manifest.json`` as read from disk.

    Returns:
        ``(found name, listed name)`` pairs, sorted by the found name.
    """
    listed = manifest.get("files", [])
    assert isinstance(listed, list)
    by_hash = {str(entry["sha256"]): str(entry["filename"]) for entry in listed}
    pairs = [
        (raw.path.name, by_hash[raw.sha256])
        for raw in files
        if raw.sha256 in by_hash and raw.path.name != by_hash[raw.sha256]
    ]
    return sorted(pairs)


def require_manifest_workbooks(files: list[RawFile], manifest: dict[str, object]) -> None:
    """Stop before any reading when the workbooks are not exactly the ones the manifest lists.

    Args:
        files: The workbooks found under the raw directory.
        manifest: ``data/lrd-manifest.json`` as read from disk.

    Raises:
        IngestError: Naming every missing, renamed, unlisted or changed workbook, with what to
            do about each.
    """
    missing, unknown = compare_with_manifest(files, manifest)
    renamed = renamed_workbooks(files, manifest)
    if not missing and not unknown and not renamed:
        return
    lines = []
    if renamed:
        lines.append(
            f"{len(renamed)} workbook(s) have a different file name from data/lrd-manifest.json "
            "(a second download often gets \" (1)\" added); rename each one back:"
        )
        lines.extend(f"  - {found!r} should be named {listed!r}" for found, listed in renamed)
    if missing:
        lines.append(f"{len(missing)} workbook(s) listed in data/lrd-manifest.json are missing:")
        lines.extend(f"  - {name}" for name in missing)
    if unknown:
        lines.append(
            f"{len(unknown)} workbook(s) are not in data/lrd-manifest.json (a different or "
            "edited copy, or a new file):"
        )
        lines.extend(f"  - {path}" for path in unknown)
    lines.append(WHERE_WORKBOOKS_GO)
    raise IngestError("\n".join(lines))
