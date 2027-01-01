"""Write a result table as CSV and Markdown, with the runs it comes from (plan chapter 12).

The CSV keeps every digit, for further calculation. The Markdown file is for reading: numbers have
three decimals and a missing value reads ``n/a``. A column that needs another form, such as a mean
with its interval or a learning rate, is handed over as text.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from ambagai.logging.events import log_event
from ambagai.logging.finished_run import FinishedRun
from ambagai.logging.whole_files import write_whole
from ambagai.reporting.origin import marked_title, write_origin

_LOG = logging.getLogger(__name__)

DECIMALS = 3
MISSING = "n/a"
# The extra first column of a trial table, because a CSV has no title to carry the mark.
STATUS_COLUMN = "status"
# The files of one table.
_ENDINGS = ("csv", "md", "meta.json")


def format_value(value: object) -> str:
    """Write one value the way a reader sees it.

    Args:
        value: a cell of a table.

    Returns:
        Three decimals for a number with a fraction, ``n/a`` for a missing one, and anything else
        as it is.
    """
    if value is None or pd.isna(value):  # type: ignore[arg-type]
        return MISSING
    if isinstance(value, float):
        return f"{value:.{DECIMALS}f}"
    return str(value)


def _csv_text(frame: pd.DataFrame, why_trial: Sequence[str]) -> str:
    """Return the table as CSV, with a first column that says ``trial`` when it is one."""
    if why_trial:
        frame = frame.copy()
        frame.insert(0, STATUS_COLUMN, "trial")
    return frame.to_csv(index=False, lineterminator="\n")


def _markdown_text(
    frame: pd.DataFrame, title: str, why_trial: Sequence[str], notes: Sequence[str]
) -> str:
    """Return the table as Markdown: the title, why it is a trial, the table and the notes."""
    shown = frame.map(format_value)
    parts = [f"# {marked_title(title, why_trial)}"]
    if why_trial:
        parts.append("\n".join(f"- {reason}" for reason in why_trial))
    # The cells are finished text: without this, 0.100 would be read as a number and lose its zeros.
    parts.append(shown.to_markdown(index=False, disable_numparse=True))
    parts.extend(notes)
    return "\n\n".join(parts) + "\n"


def write_table(
    folder: Path,
    name: str,
    frame: pd.DataFrame,
    title: str,
    runs: Sequence[FinishedRun],
    why_trial: Sequence[str] = (),
    notes: Sequence[str] = (),
    shown: pd.DataFrame | None = None,
) -> Path:
    """Write ``<name>.csv``, ``<name>.md`` and ``<name>.meta.json``, replacing earlier ones.

    Args:
        folder: where they go; created when needed.
        name: the file name without an ending.
        frame: the table; its index is not written.
        title: the heading of the Markdown file.
        runs: every run the numbers come from.
        why_trial: why these numbers are not results. With a reason, all three files are marked.
        notes: paragraphs below the Markdown table, such as what an interval means.
        shown: the table in the form for a reader, when that is another one: a mean with its
            interval is one cell for a reader and three columns in the CSV.

    Returns:
        The path of the Markdown file.
    """
    folder.mkdir(parents=True, exist_ok=True)
    write_whole(folder / f"{name}.csv", _csv_text(frame, why_trial).encode("utf-8"))
    path = folder / f"{name}.md"
    for_reader = frame if shown is None else shown
    write_whole(path, _markdown_text(for_reader, title, why_trial, notes).encode("utf-8"))
    write_origin(folder, name, title, runs, why_trial)
    log_event(
        _LOG,
        "table_written",
        f"wrote {name}: {marked_title(title, why_trial)} ({len(frame)} rows from {len(runs)} runs)",
        name_of_table=name,
        rows=len(frame),
        columns=list(frame.columns),
        runs=[f"{run.condition_id}/seed_{run.seed}" for run in runs],
        why_trial=list(why_trial),
    )
    return path


def remove_table(folder: Path, name: str, why: str) -> None:
    """Remove a table that an earlier report left and the new one does not have.

    Otherwise it would stand beside the new tables and look as if it belonged to them.

    Args:
        folder: where the tables are.
        name: the file name without an ending.
        why: why the new report does not have it, for the log.
    """
    files = [folder / f"{name}.{ending}" for ending in _ENDINGS]
    old = [file for file in files if file.exists()]
    for file in old:
        file.unlink()
    if old:
        log_event(
            _LOG,
            "table_removed",
            f"removed {name} of an earlier report: {why}",
            name_of_table=name,
            files=[file.name for file in old],
            why=why,
        )
