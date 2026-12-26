"""Record one confirmed decision about a workbook cell (``ambagai data correct`` / ``accept``).

The build never changes a value on its own, and counts are used as the stations entered them.
Two commands record a decision about one cell:

* ``ambagai data correct WORKBOOK CELL VALUE --note ...`` when the source itself (for example
  the health office) sends a correction for that cell;
* ``ambagai data accept WORKBOOK CELL --note ...`` to note that a reported cell was checked.

Either command writes one entry to the corrections file inside the dataset folder (found by its
config name, ``data.quality.corrections_file_name``, and created at the top of the folder when
there is none yet). The entry keeps the cell's original text, so the build can stop if the
workbook changes later. The next ``data build`` applies the entry and reruns the stages after it.
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from ambagai.config.schema import ResolvedConfig
from ambagai.data.corrections import (
    Correction,
    CorrectionError,
    cell_text,
    find_corrections_file,
    record_correction,
    today,
)
from ambagai.data.ingest import medicine_from_filename
from ambagai.data.paths import DataPaths
from ambagai.logging.events import log_event

_LOG = logging.getLogger(__name__)

CELLS_FILE = "cells.parquet"


def load_raw_cells(paths: DataPaths) -> pd.DataFrame:
    """Read the cell table written by the ingest stage (the text as typed, before corrections).

    Args:
        paths: Data paths of the repository.

    Returns:
        The cell table from ``data/interim/cells.parquet``.

    Raises:
        CorrectionError: When ``data build`` has not been run yet, so there is no cell table.
    """
    path = paths.interim / CELLS_FILE
    if not path.is_file():
        raise CorrectionError(f"{path} is missing; run `ambagai data build` first")
    return pd.read_parquet(path)


def pick_sheet(cells: pd.DataFrame, workbook: str, sheet: str | None) -> str:
    """The sheet a decision is about: the one given, or the workbook's only sheet.

    Args:
        cells: The cell table.
        workbook: Workbook file name, as the quality report shows it.
        sheet: Sheet name from ``--sheet``, or None.

    Returns:
        The sheet name.

    Raises:
        CorrectionError: When the workbook is unknown, or it has several sheets and none was given.
    """
    sheets = sorted(cells.loc[cells["file"] == workbook, "sheet"].unique())
    if not sheets:
        raise CorrectionError(f"{workbook}: no such workbook in the dataset folder")
    if sheet is not None:
        return sheet
    if len(sheets) > 1:
        raise CorrectionError(f"{workbook} has several sheets ({', '.join(sheets)}); pass --sheet")
    return str(sheets[0])


def require_finite(value: str | None) -> None:
    """Refuse a corrected value that reads as a number but is not a finite one ("inf", "nan").

    Python reads "inf", "-infinity" and "nan" as numbers, so without this they would pass as
    counts; no medicine count can be infinite or undefined.

    Args:
        value: The corrected value, or None for an accept.

    Raises:
        CorrectionError: For a non-finite number.
    """
    if value is None:
        return
    try:
        number = float(value.strip())
    except ValueError:
        return  # text is checked by the build, which knows which column the cell is in
    if not math.isfinite(number):
        raise CorrectionError(f"{value!r} is not a finite number; give the count as typed digits")


def corrections_path(config: ResolvedConfig, paths: DataPaths) -> Path:
    """Where decisions are written: the existing corrections file, or a new one in the folder.

    Args:
        config: Resolved config (``data.quality.corrections_file_name``).
        paths: Data paths (the dataset folder is ``paths.raw``).

    Returns:
        The corrections file path.
    """
    name = config.data.quality.corrections_file_name
    return find_corrections_file(paths.raw, name) or paths.raw / name


def _decision_facts(decision: Correction) -> dict[str, object]:
    """Give a decision's fields, with the medicine in place of the workbook's file name."""
    facts: dict[str, object] = asdict(decision)
    return {"medicine": medicine_from_filename(Path(str(facts.pop("workbook")))), **facts}


def _log_decision(decision: Correction, replaced: Correction | None) -> None:
    """Log a decision, and the earlier one about the same cell that it takes the place of.

    The corrections file keeps only the newest decision per cell, so the log is where an earlier
    one can still be read.

    Args:
        decision: the new decision.
        replaced: the earlier one, or None.
    """
    facts = _decision_facts(decision)
    log_event(
        _LOG,
        "decision_recorded",
        f"{facts['medicine']}, {decision.sheet}!{decision.cell}: {decision.action}"
        + (", in place of an earlier decision" if replaced else ""),
        decision=facts,
        replaced=_decision_facts(replaced) if replaced else None,
    )


def record_decision(
    config: ResolvedConfig,
    root: Path,
    workbook: str,
    cell: str,
    *,
    value: str | None,
    note: str,
    sheet: str | None = None,
) -> tuple[Path, Correction]:
    """Write one ``correct`` (value given) or ``accept`` (no value) decision for a cell.

    Args:
        config: Resolved config.
        root: Repository root.
        workbook: Workbook file name, as the quality report shows it.
        cell: Cell address such as ``P6``.
        value: The corrected text, or None to accept the cell as typed.
        note: Why the decision was made (for example "checked the paper logbook").
        sheet: Sheet name, needed only when the workbook has more than one.

    Returns:
        The corrections file written and the decision recorded.

    Raises:
        CorrectionError: When the value is not a finite number ("inf"), there is no cell table
            yet, or the workbook or cell is unknown.
    """
    require_finite(value)
    paths = DataPaths.from_config(config, root)
    cells = load_raw_cells(paths)
    chosen_sheet = pick_sheet(cells, workbook, sheet)
    # The original text comes from the workbook itself, never from what was typed on the command.
    original = cell_text(cells, workbook, chosen_sheet, cell)
    decision = Correction(
        workbook=workbook,
        sheet=chosen_sheet,
        cell=cell.upper(),
        original=original,
        action="accept" if value is None else "correct",
        confirmed_on=today(),
        value=value,
        note=note,
    )
    path = corrections_path(config, paths)
    replaced = record_correction(path, decision)
    _log_decision(decision, replaced)
    return path, decision
