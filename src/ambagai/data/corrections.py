"""Confirmed corrections of hand-typed mistakes: read, apply and record them.

The workbooks are typed by hand, so a mistake in one cell (an extra zero, a misspelled station)
is fixed by recording a correction rather than editing the workbook. A correction names the
workbook, the sheet and the cell, the text the cell holds now (``original``) and either the text
it should hold (``action: correct``, with ``value``) or a confirmation that the odd value is right
as typed (``action: accept``), plus the date it was confirmed and a note.

The file (``data.quality.corrections_file_name``, ``corrections.yaml`` by default) lives inside the
dataset folder under ``data.raw_dir``, beside the workbooks, because a fix to one station's cell
shows that station's data and the repository is public. It travels with the dataset folder and
is never committed. Fixes that name no station (medicine names and units, month misspellings,
year labels) are general and committed instead: ``data/reference/medicine_groups.csv`` and the
``data`` config section.

Every entry, ``correct`` and ``accept`` alike, is checked against its cell: when the cell no
longer holds ``original`` the workbook changed under the decision, and the build stops and says
which entry no longer matches, so no value is ever changed or waved through on a guess.

Example file::

    corrections:
      - workbook: Med A 10mg V2.xlsx
        sheet: Sheet1
        cell: G12
        original: "1500"
        action: correct
        value: "150"
        confirmed_on: 2026-12-26
        note: correction sent by the health office
"""

from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, cast

import pandas as pd
import yaml

from ambagai.data.addresses import FIELD_OFFSETS, field_addresses

ACTIONS = ("correct", "accept")
CELL_FIELDS = ("header", "med_label", *FIELD_OFFSETS)


class CorrectionError(ValueError):
    """The corrections file is malformed, or a correction no longer matches its workbook."""


@dataclass(frozen=True)
class Correction:
    """One confirmed decision about one workbook cell."""

    workbook: str
    sheet: str
    cell: str
    original: str
    action: Literal["correct", "accept"]
    confirmed_on: str
    value: str | None = None
    note: str = ""

    @property
    def key(self) -> tuple[str, str, str]:
        """(workbook, sheet, cell), the identity of the cell the decision is about."""
        return (self.workbook, self.sheet, self.cell.upper())


def find_corrections_file(raw_dir: Path, name: str) -> Path | None:
    """The corrections file inside the dataset folder, or None when there is none.

    Args:
        raw_dir: The raw data directory.
        name: The file name to look for (searched recursively).

    Returns:
        The file's path, or None.

    Raises:
        CorrectionError: When more than one file has that name, so it is unclear which applies.
    """
    found = sorted(raw_dir.rglob(name)) if raw_dir.is_dir() else []
    if len(found) > 1:
        listed = ", ".join(str(p) for p in found)
        raise CorrectionError(f"more than one {name} under {raw_dir}: {listed}; keep one")
    return found[0] if found else None


def _parse_entry(entry: object, index: int, path: Path) -> Correction:
    """Validate one entry of the file and turn it into a :class:`Correction`.

    Raises:
        CorrectionError: Naming the entry and what is wrong with it.
    """
    where = f"{path.name}, entry {index + 1}"
    if not isinstance(entry, dict):
        raise CorrectionError(f"{where}: each correction must be a mapping")
    fields = cast(dict[str, object], entry)
    required = ("workbook", "sheet", "cell", "original", "action", "confirmed_on")
    missing = [key for key in required if fields.get(key) in (None, "")]
    if missing:
        raise CorrectionError(f"{where}: missing {', '.join(missing)}")
    action = str(fields["action"])
    if action not in ACTIONS:
        raise CorrectionError(f"{where}: action must be one of {', '.join(ACTIONS)}")
    if action == "correct" and fields.get("value") is None:
        raise CorrectionError(f"{where}: a 'correct' entry needs a value")
    value = fields.get("value")
    return Correction(
        workbook=str(fields["workbook"]),
        sheet=str(fields["sheet"]),
        cell=str(fields["cell"]).upper(),
        original=str(fields["original"]),
        action=cast(Literal["correct", "accept"], action),
        confirmed_on=str(fields["confirmed_on"]),
        value=None if value is None else str(value),
        note=str(fields.get("note") or ""),
    )


def load_corrections(path: Path | None) -> list[Correction]:
    """Read every correction from the file; an absent file means no corrections.

    Raises:
        CorrectionError: For a malformed file or entry, or two entries for one cell.
    """
    if path is None:
        return []
    data = _read_yaml(path) or {}
    entries = data.get("corrections", []) if isinstance(data, dict) else None
    if not isinstance(entries, list):
        raise CorrectionError(f"{path.name}: expected a 'corrections:' list")
    corrections = [_parse_entry(entry, i, path) for i, entry in enumerate(entries)]
    keys = [c.key for c in corrections]
    duplicated = sorted({k for k in keys if keys.count(k) > 1})
    if duplicated:
        raise CorrectionError(f"{path.name}: more than one entry for {duplicated}")
    return corrections


CellIndex = dict[tuple[str, str, str], tuple[str, pd.Index]]


def _read_yaml(path: Path) -> object:
    """Parse the corrections file, turning a YAML syntax error into a short message.

    Raises:
        CorrectionError: Naming the file and the line where the syntax breaks.
    """
    try:
        return yaml.safe_load(path.read_text())
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        where = f", line {mark.line + 1}" if mark is not None else ""
        problem = getattr(error, "problem", None) or "not valid YAML"
        raise CorrectionError(
            f"{path}{where}: {problem}; fix the file (each entry is a '- workbook: ...' block)"
        ) from None


def cell_index(cells: pd.DataFrame) -> CellIndex:
    """Map every workbook cell the table holds to (cell-table column, rows carrying it).

    A header or medicine label is shared by all station rows of its block, so one address can
    stand for many rows.

    Args:
        cells: The cell table.

    Returns:
        ``(workbook, sheet, address)`` to ``(column, row index)``.
    """
    index: dict[tuple[str, str, str], tuple[str, pd.Index]] = {}
    for field in CELL_FIELDS:
        addresses = field_addresses(cells, field)
        keys = pd.Series(
            list(zip(cells["file"], cells["sheet"], addresses, strict=True)), index=cells.index
        )
        for key, rows in keys.groupby(keys, sort=False).groups.items():
            index[cast(tuple[str, str, str], key)] = (field, pd.Index(rows))
    return index


def apply_corrections(
    cells: pd.DataFrame, corrections: list[Correction]
) -> tuple[pd.DataFrame, list[Correction]]:
    """Apply the ``correct`` entries to the cell table's raw text.

    With no corrections the table is returned unchanged (the same object), so a build without a
    corrections file gives exactly the outputs it gave before this feature existed.

    Args:
        cells: The cell table as read from the workbooks.
        corrections: Confirmed corrections (``accept`` entries change nothing here).

    Returns:
        ``(cells, applied)``: the corrected table and the corrections that changed a value.

    Raises:
        CorrectionError: When a correction names a cell the workbooks do not have, or the cell
            no longer holds the recorded ``original`` text.
    """
    if not corrections:
        return cells, []
    index = cell_index(cells)
    # Accepted cells are checked too: a re-sent workbook must not inherit an old decision.
    check_originals(cells, index, corrections)
    to_apply = [c for c in corrections if c.action == "correct"]
    if not to_apply:
        return cells, []
    out = cells.copy()
    for correction in to_apply:
        field, rows = index[correction.key]
        out.loc[rows, field] = correction.value
    return out, to_apply


def check_originals(cells: pd.DataFrame, index: CellIndex, corrections: list[Correction]) -> None:
    """Stop when an entry names a missing cell or its cell no longer holds the recorded text.

    Args:
        cells: The cell table as read from the workbooks.
        index: :func:`cell_index` of ``cells``.
        corrections: Every entry of the corrections file.

    Raises:
        CorrectionError: Naming the entry's cell and what it holds now.
    """
    for correction in corrections:
        where = f"{correction.workbook}, {correction.sheet}!{correction.cell}"
        if correction.key not in index:
            raise CorrectionError(f"{correction.action} entry for {where}: no such cell")
        field, rows = index[correction.key]
        current_text = _text_at(cells, rows[0], field)
        if current_text != correction.original:
            raise CorrectionError(
                f"{correction.action} entry for {where} expects {correction.original!r} but the "
                f"cell now holds {current_text!r}; the workbook changed, so check it, then update "
                "or remove the entry"
            )


def corrected_fields(
    index: CellIndex, corrections: list[Correction]
) -> dict[tuple[str, str, str], str]:
    """The cell-table column each ``correct`` entry changes (``header``, ``registered_raw``...).

    Args:
        index: :func:`cell_index` of the cell table.
        corrections: Entries of the corrections file (``accept`` entries are left out).

    Returns:
        Entry key to column name.
    """
    return {c.key: index[c.key][0] for c in corrections if c.action == "correct"}


def cell_text(cells: pd.DataFrame, workbook: str, sheet: str, cell: str) -> str:
    """The raw text a workbook cell holds in the cell table (for recording a correction).

    Raises:
        CorrectionError: When the workbooks have no such cell.
    """
    index = cell_index(cells)
    key = (workbook, sheet, cell.upper())
    if key not in index:
        raise CorrectionError(f"{workbook}, {sheet}!{cell}: no such cell in the workbooks")
    field, rows = index[key]
    return _text_at(cells, rows[0], field)


def _text_at(cells: pd.DataFrame, row: object, field: str) -> str:
    """The text of one cell-table entry, with a missing value read as the empty string."""
    value: object = cells.at[row, field]
    # A blank workbook cell is None or NaN in the table; both read as "" in the corrections file.
    if value is None or (isinstance(value, float) and value != value):
        return ""
    return str(value)


def record_correction(path: Path, correction: Correction) -> Correction | None:
    """Add one decision to the corrections file, replacing an earlier entry for the same cell.

    Args:
        path: The corrections file (created when absent).
        correction: The decision to record.

    Returns:
        The earlier decision about the same cell, which the file no longer holds, or None.
    """
    existing = load_corrections(path if path.is_file() else None)
    replaced = next((c for c in existing if c.key == correction.key), None)
    entries = [_entry(c) for c in [*(c for c in existing if c != replaced), correction]]
    header = (
        "# Confirmed corrections of hand-typed mistakes (see src/ambagai/data/corrections.py).\n"
        "# Keep this file with the workbooks; it holds station data, so never commit it.\n"
    )
    path.write_text(header + yaml.safe_dump({"corrections": entries}, sort_keys=False))
    return replaced


def _entry(correction: Correction) -> dict[str, object]:
    """A correction as a plain mapping for the YAML file (no empty value field)."""
    entry = asdict(correction)
    if entry["value"] is None:
        del entry["value"]
    return entry


def today() -> str:
    """Today's date as YYYY-MM-DD, the ``confirmed_on`` of a new correction."""
    return dt.date.today().isoformat()
