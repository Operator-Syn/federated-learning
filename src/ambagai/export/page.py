"""Write the parts of the page as HTML.

HTML keeps its borders and its font when a table is copied from a browser into Google Docs or Word.
"""

from __future__ import annotations

import base64
import html
import re
from collections.abc import Sequence

from ambagai.export.shown_table import ShownTable
from ambagai.reporting.origin import TRIAL_MARK

# With more columns than this, the thesis uses 10 and 9 points in place of 12.
_WIDE, _WIDEST = 6, 9
# The width of a figure on the page, in pixels: the six inches that a page of the thesis has.
_FIGURE_WIDTH = 576
# The look of a cell in the thesis. It stands in the cell itself, so that it is not lost on the way
# into another document.
_CELL = (
    "border: 1pt solid #000; padding: 2pt 4pt; text-align: left; vertical-align: top; "
    "font-family: 'Times New Roman', Times, serif; font-size: {points}pt"
)
_TRIAL_COLOUR = "#b00020"
_OWN_NAME = re.compile(r"^[TF]-[\w-]+:\s*")
_BOLD = re.compile(r"\*\*(.+?)\*\*")
_CODE = re.compile(r"`(.+?)`")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")


def _inline(text: str) -> str:
    """Write a line of Markdown as HTML: bold, code and links, which only keep their words."""
    safe = html.escape(text, quote=False)
    return _CODE.sub(r"<code>\1</code>", _BOLD.sub(r"<b>\1</b>", _LINK.sub(r"\1", safe)))


def caption_text(title: str) -> str:
    """Turn the title of a file into one for a caption.

    Args:
        title: for example ``T-exp1: the baseline in each scenario``.

    Returns:
        The title without the name of the file, with a capital letter: a reader of the thesis does
        not know the names of the files.
    """
    plain = _OWN_NAME.sub("", title)
    return plain[:1].upper() + plain[1:]


def caption(kind: str, title: str, is_trial: bool) -> str:
    """Write the caption as the thesis has it, with room for its number.

    Args:
        kind: ``Table`` or ``Figure``.
        title: the title of the file.
        is_trial: whether its numbers are no results, which then stands in the caption itself.

    Returns:
        The line.
    """
    mark = f'<span class="trial">{TRIAL_MARK}.</span> ' if is_trial else ""
    return f'<p class="caption">{mark}{kind} __. {_inline(caption_text(title))}</p>'


def _row(tag: str, cells: Sequence[str], points: int) -> str:
    """Write one row of a table.

    Args:
        tag: ``th`` for the headings and ``td`` for the others.
        cells: its cells.
        points: the size of the letters.

    Returns:
        The row.
    """
    look = _CELL.format(points=points)
    return (
        "<tr>" + "".join(f'<{tag} style="{look}">{_inline(one)}</{tag}>' for one in cells) + "</tr>"
    )


def _points(columns: int) -> int:
    """Return the size of the letters for a table with so many columns."""
    return 9 if columns > _WIDEST else 10 if columns > _WIDE else 12


def _trial_row(columns: int, points: int) -> str:
    """Write the row that says across a whole table that its numbers are no results."""
    look = _CELL.format(points=points)
    return (
        f'<tr><th colspan="{columns}" style="{look}; color: {_TRIAL_COLOUR}">{TRIAL_MARK}</th></tr>'
    )


def table(shown: ShownTable, is_trial: bool = False) -> str:
    """Write a table in the look of the thesis.

    Args:
        shown: the table.
        is_trial: whether its numbers are no results. The first row then says so, because only
            the table itself comes along when it is copied.

    Returns:
        It, with smaller letters when it has many columns.
    """
    points = _points(len(shown.columns))
    mark = _trial_row(len(shown.columns), points) if is_trial else ""
    head = mark + _row("th", shown.columns, points)
    rows = "\n".join(_row("td", row, points) for row in shown.rows)
    start = '<table style="border-collapse: collapse">'
    return f"{start}\n<thead>{head}</thead>\n<tbody>\n{rows}\n</tbody>\n</table>"


def notes(paragraphs: Sequence[str]) -> str:
    """Write what stands below a table.

    Args:
        paragraphs: the paragraphs.

    Returns:
        They, or nothing when there are none.
    """
    inside = "".join(f"<p>{_inline(text)}</p>" for text in paragraphs)
    return f'<div class="notes">{inside}</div>' if inside else ""


def figure(picture: bytes, title: str) -> str:
    """Show a figure. The picture is part of the page, so the page can be moved and sent alone.

    Args:
        picture: the PNG.
        title: what it shows.

    Returns:
        The picture.
    """
    words = html.escape(caption_text(title))
    source = f"data:image/png;base64,{base64.b64encode(picture).decode('ascii')}"
    return f'<figure><img src="{source}" width="{_FIGURE_WIDTH}" alt="{words}"></figure>'


def about(text: str) -> str:
    """Write a line that is for the person who copies, and not for the thesis.

    Args:
        text: the line.

    Returns:
        It, in grey.
    """
    return f'<p class="about">{_inline(text)}</p>'


def heading(text: str) -> str:
    """Write the heading of a research question.

    Args:
        text: the heading.

    Returns:
        It.
    """
    return f"<h2>{_inline(text)}</h2>"


def whole_page(parts: Sequence[str], title: str, style: str) -> str:
    """Put the parts together.

    Args:
        parts: everything on the page, in its order.
        title: its title.
        style: its look as CSS.

    Returns:
        The page.
    """
    top = (
        f'<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<title>{title}</title>'
    )
    body = "\n".join(parts)
    return f"{top}\n<style>\n{style}</style>\n</head>\n<body>\n{body}\n</body>\n</html>\n"
