"""Every table and figure of ``results/`` on one page, in the look of the thesis (M9, T-REP-02).

``ambagai results export`` is this module. It calculates nothing: the tables are read from their
``.md`` files and the figures are shown from theirs. The order is that of ``results/README.md``, by
research question. Above each one stands, in grey, which file it is and which measure it shows.

The page stays on the computer. It can hold the table with one row for each station.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from ambagai.export import page
from ambagai.export.shown_table import read_shown_table
from ambagai.logging.events import log_event
from ambagai.logging.whole_files import write_whole
from ambagai.trace.guide import GuideRow, by_question, find_row, read_guide
from ambagai.trace.outputs import DATA_TABLES, FIGURES, NO_HASHES, Output, find_outputs

_LOG = logging.getLogger(__name__)
PAGE, TRIAL_PAGE = "thesis-tables.html", "thesis-tables_trial.html"
_TITLE = "Tables and figures for the thesis"
_STYLE_FILE = "thesis_look.css"
# A page in portrait has no room for more columns in letters of 9 points.
_ROOM = 9
_HOW = (
    "Mark a table with the mouse and copy it into the document: its lines and its font come along. "
    "For a figure take the PDF named above it, or the PNG. The grey lines are not for the thesis, "
    "and the gaps are for the numbers. Make this page again after every change: "
    "`ambagai results export`."
)


@dataclass(frozen=True)
class Exported:
    """What is on the page.

    Attributes:
        path: the page.
        tables: how many tables it has.
        figures: how many figures it has.
        left_out: the outputs that are not on it, each with the reasons. They are not for the thesis
            before those are settled.
        made_before: the rows in the guide of those that are from before the files had hashes.
    """

    path: Path
    tables: int
    figures: int
    left_out: Mapping[str, Sequence[str]]
    made_before: Sequence[GuideRow | None] = ()


def _place_of_data(one: Output) -> str:
    """Name the folder of an output and what it is."""
    return f"{one.place} ({', '.join(one.files)})"


def _about(one: Output, row: GuideRow, columns: int = 0) -> str:
    """Say which file something is, what it measures, and when it needs a page on its side."""
    wide = f"; {columns} columns, so it needs a page on its side" if columns > _ROOM else ""
    return page.about(f"{_place_of_data(one)}: {row.measure}{wide}")


def _as_table(results: Path, one: Output, row: GuideRow) -> list[str]:
    """Give the parts of one table."""
    shown = read_shown_table(results / one.folder / f"{one.name}.md")
    return [
        _about(one, row, len(shown.columns)),
        page.caption("Table", one.title, one.is_trial),
        page.table(shown, one.is_trial),
        page.notes(shown.notes),
    ]


def _as_figure(results: Path, one: Output, row: GuideRow) -> list[str]:
    """Give the parts of one figure, whose caption is below it."""
    return [
        _about(one, row),
        page.figure((results / f"{one.place}.png").read_bytes(), one.title),
        page.caption("Figure", one.title, one.is_trial),
    ]


def _for_the_thesis(one: Output) -> bool:
    """Whether something is a table or a figure. The report of a check is a page of its own."""
    return Path(one.folder).name in (DATA_TABLES, FIGURES)


def _matches(
    rows: Sequence[GuideRow], outputs: Sequence[Output]
) -> Iterator[tuple[Output, GuideRow]]:
    """Give the outputs of some rows of the guide, in its order."""
    for row in rows:
        yield from ((one, row) for one in outputs if row.is_about(one))


def _parts_of(results: Path, rows: Sequence[GuideRow], outputs: Sequence[Output]) -> list[str]:
    """Give everything that stands below one research question."""
    return [
        part
        for one, row in _matches(rows, outputs)
        for part in (
            _as_figure(results, one, row)
            if Path(one.folder).name == FIGURES
            else _as_table(results, one, row)
        )
    ]


def _reasons(one: Output, rows: Sequence[GuideRow]) -> list[str]:
    """Say why an output cannot be on the page; nothing when it can."""
    return [*one.problems, *([] if find_row(rows, one) else ["the guide has no row for it"])]


def _style() -> str:
    """Read the look of the page."""
    return resources.files("ambagai.export").joinpath(_STYLE_FILE).read_text(encoding="utf-8")


def export_page(results: Path, trials: bool = False) -> Exported:
    """Write the page.

    Args:
        results: the folder ``results/``.
        trials: for a small version: show its trials, each marked, on a page of their own.

    Returns:
        What is on it.

    Raises:
        GuideError: when the guide cannot be read.
        ShownTableError: when a table cannot be read.
    """
    guide = read_guide(results)
    found = [
        one
        for one in find_outputs(results, trials)
        if one.is_trial == trials and _for_the_thesis(one)
    ]
    left_out = {one.place: why for one in found if (why := _reasons(one, guide))}
    shown = [one for one in found if one.place not in left_out]
    parts = [f"<h1>{_TITLE}</h1>", page.about(_HOW)]
    for question, rows in by_question(guide).items():
        if below := _parts_of(results, rows, shown):
            parts += [page.heading(question), *below]
    path = results / (TRIAL_PAGE if trials else PAGE)
    write_whole(path, page.whole_page(parts, _TITLE, _style()).encode("utf-8"))
    figures = sum(Path(one.folder).name == FIGURES for one in shown)
    made_before = [find_row(guide, one) for one in found if NO_HASHES in one.problems]
    exported = Exported(path, len(shown) - figures, figures, left_out, made_before)
    _log_page(exported, shown)
    return exported


def _log_page(exported: Exported, shown: Sequence[Output]) -> None:
    """Log what is on the page, as a warning when something had to stay out."""
    log_event(
        _LOG,
        "thesis_page_written",
        f"wrote {exported.path.name} with {exported.tables} tables and {exported.figures} figures"
        + (f"; {len(exported.left_out)} left out" if exported.left_out else ""),
        level=logging.WARNING if exported.left_out else logging.INFO,
        page=exported.path.name,
        shown=[one.place for one in shown],
        left_out={place: list(why) for place, why in exported.left_out.items()},
    )
