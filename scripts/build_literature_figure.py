"""Build the literature-flow figure from the method logs.

The figure is generated rather than drawn, because every number on it is a count the logs already
hold. A hand-typed diagram is a second copy of those counts, and the copy that disagrees is the one
a reader sees first.

Layout: three columns — the stage number and name, the flow box with its count, and a dashed box
holding what left the flow at that step. Mermaid cannot hold that shape (each link moves one rank
down, so the side boxes staircase), which is why this is an explicit SVG.

Run from the repository root:

    uv run python scripts/build_literature_figure.py

Writes ``docs/literature/method/literature-flow.svg``.
"""

from __future__ import annotations

import csv
import glob
import json
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

REPO_ROOT = Path(__file__).resolve().parent.parent
METHOD = REPO_ROOT / "docs" / "literature" / "method"
OUTPUT = METHOD / "literature-flow.svg"

SERIF = "Georgia, 'Times New Roman', serif"
LBL_X, LBL_W = 12, 150
MID_X, MID_W = 186, 330
OUT_X, OUT_W = 548, 300
TOP, ROW_H, BOX_H = 16, 74, 58


def read(name: str) -> list[dict[str, str]]:
    """Read one method log."""
    with (METHOD / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def counts() -> dict[str, int]:
    """Return every number the figure shows, taken from the logs and the stored responses."""
    searches = read("02-search-log.csv")
    screening = read("03-screening-log.csv")
    included = read("04-included.csv")
    trace = read("06-web-location.csv")

    retrieved = sum(int(row["retrieved"]) for row in searches)
    distinct = {
        record["id"]
        for path in (METHOD / "raw").glob("*.json")
        for record in json.loads(path.read_text(encoding="utf-8")).get("records", [])
    }
    held_note = read("05-openalex-match.csv")  # presence only; the verdicts live below
    registry = sum(1 for row in trace if row["trace_kind"] == "registry")
    web = sum(1 for row in trace if row["trace_kind"] == "web")
    return {
        "searches": len(searches),
        "strings": len({row["search_id"] for row in searches}),
        "sources": len({row["source"] for row in searches}),
        "retrieved": retrieved,
        "distinct": len(distinct),
        "duplicates": retrieved - len(distinct),
        # Library only: the compiled specification is a build artifact, not a held source.
        "held": len(
            [
                p
                for p in glob.glob(str(REPO_ROOT / "docs" / "**" / "*.pdf"), recursive=True)
                if Path(p).parent.name == "pdf" or Path(p).parent.name == "reference"
            ]
        ),
        "uncited": sum(1 for row in screening if row["decision"] == "held_not_cited"),
        "cited": len(included),
        "not_returned": sum(1 for row in included if row["found_by_search"] == "yes"),
        "registry": registry,
        "web": web,
        "in_window": sum(1 for row in included if row["year_status"] == "in_window"),
        "outside": sum(1 for row in included if row["year_status"] == "outside_window"),
        "verdicts": len(held_note),
    }


def searches() -> list[dict[str, str]]:
    """Return one row per string with its exact text and the count from each source."""
    rows = read("02-search-log.csv")
    by_string: dict[str, dict[str, Any]] = {}
    for row in rows:
        entry = by_string.setdefault(
            row["search_id"],
            {
                "id": row["search_id"],
                "string": row["exact_string"],
                "openalex": "",
                "crossref": "",
                "notes": [],
            },
        )
        count = f"{int(row['retrieved']):,}"
        # Only OpenAlex can be cut short by the page guard; Crossref is one page by design, so
        # marking it would put an asterisk on every row and say nothing.
        if row["source"] == "openalex" and row["complete"] != "yes":
            count += "*"
            entry.setdefault("notes", []).append(
                f"{row['search_id']} returned {int(row['retrieved']):,} of the "
                f"{int(row['reported_total']):,} the source holds; paging stopped at the guard"
            )
        entry[row["source"]] = count
    return [by_string[key] for key in sorted(by_string)]


def box(x: int, y: int, w: int, h: int, label: str, dashed: bool = False) -> list[str]:
    """Return one box and its centred text, the count line set in bold."""
    border = 'stroke="#777777" stroke-dasharray="5 4"' if dashed else 'stroke="#222222"'
    parts = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#ffffff" '
        f'{border} stroke-width="1.2"/>'
    ]
    rows = label.split("\n")
    first = y + h / 2 - (len(rows) - 1) * 8
    for index, row in enumerate(rows):
        weight = "bold" if row.startswith("n = ") else "normal"
        parts.append(
            f'<text x="{x + w / 2}" y="{first + index * 16}" font-family="{SERIF}" '
            f'font-size="13" font-weight="{weight}" fill="#111111" text-anchor="middle" '
            f'dominant-baseline="middle">{escape(row)}</text>'
        )
    return parts


def arrow(x1: float, y1: float, x2: float, y2: float) -> str:
    """Return a straight arrow with a filled head."""
    return (
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#222222" stroke-width="1.2" '
        'marker-end="url(#head)"/>'
    )


def stages(n: dict[str, int]) -> list[tuple[str, str, str]]:
    """Return the five stages: label, flow box, and what left the flow."""
    return [
        (
            "Where the records\ncame from",
            "Studies identified through database searching\n"
            f"{n['strings']} strings, {n['searches']} searches, {n['sources']} sources\n"
            f"n = {n['retrieved']:,}",
            f"Removed as duplicates\nsame DOI, or title and year\nn = {n['duplicates']:,}",
        ),
        (
            "What was already\non disk",
            "Studies already in the library\n"
            "read by topic and by citation chaining\n"
            f"n = {n['held']:,}",
            f"Held, not cited by either chapter\nn = {n['uncited']:,}",
        ),
        (
            "What the chapters\ncite",
            "Works cited in Chapter 1 and Chapter 2\n"
            "taken from the two reference lists\n"
            f"n = {n['cited']:,}",
            "Not returned by the database search\n"
            "found by reading\n"
            f"n = {n['cited'] - n['not_returned']:,}",
        ),
        (
            "Whether the\nregistry holds it",
            f"Confirmed by the DOI registries\ntitle, year and DOI agree\nn = {n['registry']:,}",
            f"In no bibliographic index\ntraced to a web page\nn = {n['web']:,}",
        ),
        (
            "Whether it is inside\nthe four-year rule",
            f"Inside the four-year window\nn = {n['in_window']:,}",
            f"Outside it, no justification recorded\nn = {n['outside']:,}",
        ),
    ]


def build() -> str:
    """Return the whole figure: the searches on top, what became of the records below."""
    n = counts()
    found = searches()
    rows = stages(n)

    width = 980
    table_top = 98
    table_head = table_top - 16
    table_row = 21
    flow_top = table_top + len(found) * table_row + 46 + 14 * 2
    height = flow_top + len(rows) * ROW_H + 40

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<defs><marker id="head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        'markerHeight="7" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" '
        'fill="#222222"/></marker></defs>',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
    ]

    # --- panel 1: every search, with the string that was sent --------------------
    parts.append(
        f'<text x="12" y="24" font-family="{SERIF}" font-size="15" fill="#111111">'
        "The searches: nine strings, run 2026-12-13 in OpenAlex and Crossref</text>"
    )
    parts.append(
        f'<text x="12" y="46" font-family="{SERIF}" font-size="11" fill="#555555">'
        "Each string below is the exact text sent; the full log, with filters and dates, is "
        "02-search-log.csv.</text>"
    )
    headers = [(12, "id"), (54, "string sent"), (700, "OpenAlex"), (800, "Crossref, one page")]
    for x, label in headers:
        anchor = ' text-anchor="end"' if x > 600 else ""
        parts.append(
            f'<text x="{x}" y="{table_head}" font-family="{SERIF}" font-size="11" '
            f'font-weight="bold" fill="#111111"{anchor}>{label}</text>'
        )
    parts.append(
        f'<line x1="12" y1="{table_head + 6}" x2="{width - 12}" y2="{table_head + 6}" '
        'stroke="#999999" stroke-width="0.9"/>'
    )
    for index, row in enumerate(found):
        y = table_top + index * table_row
        parts.append(
            f'<line x1="12" y1="{y + 6}" x2="{width - 12}" y2="{y + 6}" stroke="#dddddd" '
            'stroke-width="0.7"/>'
        )
        parts.append(
            f'<text x="12" y="{y}" font-family="{SERIF}" font-size="11" fill="#222222">'
            f"{escape(row['id'])}</text>"
        )
        parts.append(
            f'<text x="54" y="{y}" font-family="DejaVu Sans Mono, monospace" font-size="10.5" '
            f'fill="#111111">{escape(row["string"])}</text>'
        )
        for x, key in ((700, "openalex"), (800, "crossref")):
            parts.append(
                f'<text x="{x}" y="{y}" font-family="{SERIF}" font-size="11" fill="#222222" '
                f'text-anchor="end">{escape(row[key])}</text>'
            )
    total_y = table_top + len(found) * table_row
    parts.append(
        f'<text x="54" y="{total_y}" font-family="{SERIF}" font-size="11" font-weight="bold" '
        f'fill="#111111">total retrieved {n["retrieved"]:,} · after removing duplicates '
        f"{n['distinct']:,}</text>"
    )
    notes = sorted({note for row in found for note in row.get("notes", [])})
    for index, note in enumerate(notes):
        parts.append(
            f'<text x="54" y="{total_y + 15 + index * 14}" font-family="{SERIF}" '
            f'font-size="10.5" fill="#444444">* {escape(note)}</text>'
        )

    # --- panel 2: what became of the records ------------------------------------
    for index, (stage, mid, side) in enumerate(rows):
        y = flow_top + index * ROW_H
        stage_rows = stage.split("\n")
        first = y + BOX_H / 2 - (len(stage_rows) - 1) * 8
        for r, text in enumerate(stage_rows):
            parts.append(
                f'<text x="{LBL_X}" y="{first + r * 16}" font-family="{SERIF}" font-size="12" '
                f'fill="#222222" dominant-baseline="middle">{escape(text)}</text>'
            )
        parts += box(MID_X, y, MID_W, BOX_H, mid)
        parts.append(arrow(MID_X + MID_W, y + BOX_H / 2, OUT_X, y + BOX_H / 2))
        parts += box(OUT_X, y, OUT_W, BOX_H, side, dashed=True)
        if index < len(rows) - 1:
            parts.append(arrow(MID_X + MID_W / 2, y + BOX_H, MID_X + MID_W / 2, y + ROW_H))

    caption_y = flow_top + len(rows) * ROW_H + 18
    parts.append(
        f'<text x="{width / 2}" y="{caption_y}" font-family="{SERIF}" font-size="13" '
        f'fill="#111111" text-anchor="middle">Figure 1. The searches behind the literature and '
        f"where each of the {n['cited']} cited works came from.</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> int:
    """Write the figure and report the counts it used."""
    OUTPUT.write_text(build(), encoding="utf-8")
    n = counts()
    print(f"{OUTPUT.relative_to(REPO_ROOT)} written from the logs")
    for key in ("searches", "strings", "sources", "retrieved", "distinct", "duplicates", "held"):
        print(f"  {key:<10} {n[key]:,}")
    for key in ("uncited", "cited", "registry", "web", "in_window", "outside"):
        print(f"  {key:<10} {n[key]:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
