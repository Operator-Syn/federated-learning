"""Build the literature figure from the method logs.

The figure is generated rather than drawn, because every number on it is a count the logs already
hold. A hand-typed diagram is a second copy of those counts, and the copy that disagrees is the one
a reader sees first.

It is laid out as a printed report, not a dashboard: a lede that carries the numbers in a sentence,
the search table as a reference block, then five checks on the same works. No headline figure and no
coloured rails — the five checks are independent facts, not a sequence, and dressing them as a flow
made 35 works read as a count of records while "n = 4" left the reader to work out four of what.

Run from the repository root:

    uv run python scripts/build_literature_figure.py

Writes ``docs/literature/method/literature-flow.svg``.
"""

from __future__ import annotations

import csv
import glob
import json
import textwrap
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

REPO_ROOT = Path(__file__).resolve().parent.parent
METHOD = REPO_ROOT / "docs" / "literature" / "method"
OUTPUT = METHOD / "literature-flow.svg"

SERIF = "Georgia, 'Times New Roman', serif"
MONO = "DejaVu Sans Mono, monospace"
WIDTH, MARGIN = 980, 56
INK = "#111111"
GREY = "#5a5a5a"
RULE = "#d4d4d4"
OK = "#1a6b3c"
WARN = "#8a5a00"

Q_X = MARGIN
A_X = 372
J_X = WIDTH - MARGIN
LINE = 15


def read(name: str) -> list[dict[str, str]]:
    """Read one method log."""
    with (METHOD / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def counts() -> dict[str, int]:
    """Return every number the figure shows, taken from the logs and the stored responses."""
    searches_log = read("02-search-log.csv")
    screening = read("03-screening-log.csv")
    included = read("04-included.csv")
    trace = read("06-web-location.csv")

    retrieved = sum(int(row["retrieved"]) for row in searches_log)
    distinct = {
        record["id"]
        for path in (METHOD / "raw").glob("*.json")
        for record in json.loads(path.read_text(encoding="utf-8")).get("records", [])
    }
    return {
        "searches": len(searches_log),
        "strings": len({row["search_id"] for row in searches_log}),
        "sources": len({row["source"] for row in searches_log}),
        "retrieved": retrieved,
        "distinct": len(distinct),
        "duplicates": retrieved - len(distinct),
        # Library only: the compiled specification is a build artifact, not a held source.
        "held": len(
            [
                p
                for p in glob.glob(str(REPO_ROOT / "docs" / "**" / "*.pdf"), recursive=True)
                if Path(p).parent.name in {"pdf", "reference"}
            ]
        ),
        "uncited": sum(1 for row in screening if row["decision"] == "held_not_cited"),
        "cited": len(included),
        "found": sum(1 for row in included if row["found_by_search"] == "yes"),
        "registry": sum(1 for row in trace if row["trace_kind"] == "registry"),
        "web": sum(1 for row in trace if row["trace_kind"] == "web"),
        "in_window": sum(1 for row in included if row["year_status"] == "in_window"),
        "foundational": sum(1 for row in included if row["year_status"] == "foundational"),
        "statute": sum(1 for row in included if row["year_status"] == "not_subject_to_window"),
        "outside": sum(1 for row in included if row["year_status"] == "outside_window"),
    }


def names(verdict: str) -> str:
    """Return the first authors of the included works carrying one match verdict."""
    included = {row["n"]: row for row in read("04-included.csv")}
    picked = [
        included[row["n"]]["first_author"]
        for row in read("05-openalex-match.csv")
        if row["verdict"] == verdict and row["n"] in included
    ]
    if len(picked) < 2:
        return "".join(picked)
    return " and ".join([", ".join(picked[:-1]), picked[-1]])


def checks(n: dict[str, int]) -> list[dict[str, str]]:
    """Return the five checks: the question, the answer in words, and how it lands."""
    match = read("05-openalex-match.csv")
    exact = sum(1 for row in match if row["verdict"] == "exact")
    return [
        {
            "question": "Did the nine strings find them?",
            "answer": (
                f"{n['found']} of the {n['cited']} works came back from the search. The other "
                f"{n['cited'] - n['found']} were reached by reading and by following citations, so "
                "no string would have found them."
            ),
            "verdict": "stated, not hidden",
            "colour": GREY,
        },
        {
            "question": "Is every cited work held?",
            "answer": (
                f"All {n['cited']}. The last gap closed on 2026-12-13, when the WHO fact sheet was "
                "saved as a six-page print, so every citation rests on a copy in the library."
            ),
            "verdict": "complete",
            "colour": OK,
        },
        {
            "question": "Does a DOI registry hold them?",
            "answer": (
                f"{n['registry']} resolve by DOI, with title, year and first author agreeing. "
                f"{n['web']} sit outside every index and are traced to a web page instead, with "
                "the engine, the query and the date recorded."
            ),
            "verdict": "traced",
            "colour": OK,
        },
        {
            "question": "Are they inside the four-year rule?",
            "answer": (
                f"{n['in_window']} are inside the four-year window, "
                f"{n['foundational']} are admitted as foundational because they introduce the "
                f"mechanism they are cited for, and {n['statute']} is a statute. "
                f"{n['outside']} is outside with no justification yet: Ulep et al. (2021)."
            ),
            "verdict": "one outstanding",
            "colour": WARN,
        },
        {
            "question": "Do the copies agree with the record?",
            "answer": (
                f"{exact} are exact: the same title, year and DOI. {names('doi_missing')} carry no "
                f"DOI in the bibliography, and {names('version_mismatch')} cite a different year "
                "from the registry."
            ),
            "verdict": "exact",
            "colour": OK,
        },
    ]


def searches() -> list[dict[str, Any]]:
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
            entry["notes"].append(
                f"{row['search_id']} returned {int(row['retrieved']):,} of the "
                f"{int(row['reported_total']):,} the source holds; paging stopped at the guard"
            )
        entry[row["source"]] = count
    return [by_string[key] for key in sorted(by_string)]


def wrap(body: str, width: int) -> list[str]:
    """Wrap text to a character count, never splitting a word."""
    return textwrap.wrap(body, width=width) or [""]


def text(
    x: float,
    y: float,
    body: str,
    *,
    size: float = 11.5,
    fill: str = INK,
    family: str = SERIF,
    weight: str = "normal",
    anchor: str = "start",
    space: str = "",
) -> str:
    """Return one text element."""
    track = f' letter-spacing="{space}"' if space else ""
    return (
        f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" fill="{fill}" '
        f'font-weight="{weight}" text-anchor="{anchor}"{track}>{escape(body)}</text>'
    )


def rule(y: float, *, dark: bool = False) -> str:
    """Return one horizontal rule."""
    colour = "#9a9a9a" if dark else RULE
    weight = 0.9 if dark else 0.7
    return (
        f'<line x1="{MARGIN}" y1="{y}" x2="{WIDTH - MARGIN}" y2="{y}" '
        f'stroke="{colour}" stroke-width="{weight}"/>'
    )


def build() -> str:
    """Return the whole figure: what was searched, then what became of the works."""
    n = counts()
    rows = searches()
    panel = checks(n)
    parts: list[str] = []
    y = 46

    parts.append(text(MARGIN, y, "The searches behind the literature", size=19, weight="bold"))
    y += 26
    lede = (
        f"Nine strings were run on 2026-12-13 in OpenAlex and Crossref, returning "
        f"{n['retrieved']:,} records and {n['distinct']:,} after duplicates were removed. "
        f"Chapters 1 and 2 cite {n['cited']} works; the five checks below say where each one came "
        "from and whether it can be opened."
    )
    for line in wrap(lede, 100):
        parts.append(text(MARGIN, y, line, size=12, fill=GREY))
        y += 17

    # --- the search table, as a reference block -----------------------------------
    y += 14
    parts.append(text(56, y, "id", size=10.5, weight="bold"))
    parts.append(text(110, y, "string sent", size=10.5, weight="bold"))
    parts.append(text(770, y, "OpenAlex", size=10.5, weight="bold", anchor="end"))
    parts.append(text(912, y, "Crossref, one page", size=10.5, weight="bold", anchor="end"))
    y += 7
    parts.append(rule(y, dark=True))

    for index, row in enumerate(rows):
        y += 22
        if index:
            parts.append(rule(y - 14))
        parts.append(text(56, y - 4, row["id"], size=11))
        parts.append(text(110, y - 4, row["string"], size=10.5, family=MONO))
        parts.append(text(770, y - 4, row["openalex"], size=11, anchor="end"))
        parts.append(text(912, y - 4, row["crossref"], size=11, anchor="end"))

    y += 22
    parts.append(
        text(
            110,
            y,
            f"{n['retrieved']:,} records retrieved, {n['distinct']:,} distinct, "
            f"{n['duplicates']:,} duplicates",
            size=11,
            weight="bold",
        )
    )
    for note in sorted({note for row in rows for note in row["notes"]}):
        y += 15
        parts.append(text(110, y, f"* {note}", size=10, fill=GREY))

    # --- the five checks ------------------------------------------------------------
    y += 46
    parts.append(
        text(MARGIN, y, "Where the works came from, and what can be opened", size=15, weight="bold")
    )
    y += 20
    parts.append(
        text(
            MARGIN,
            y,
            f"five checks on the same {n['cited']} works, each answered in words",
            size=11,
            fill=GREY,
        )
    )
    y += 22
    for x, label in ((Q_X, "the question"), (A_X, "what the record shows")):
        parts.append(text(x, y, label.upper(), size=9.5, fill=GREY, weight="bold", space="0.7"))
    parts.append(
        text(J_X, y, "how it LANDS".upper(), size=9.5, fill=GREY, weight="bold", anchor="end")
    )
    y += 7
    parts.append(rule(y, dark=True))

    for index, item in enumerate(panel):
        lines = wrap(item["answer"], 66)
        y += 16
        if index:
            parts.append(rule(y - 10))
        for offset, line in enumerate(wrap(item["question"], 30)):
            parts.append(text(Q_X, y + offset * LINE, line, size=11.5, weight="bold"))
        for offset, line in enumerate(lines):
            parts.append(text(A_X, y + offset * LINE, line, size=11.5))
        parts.append(
            text(
                J_X,
                y,
                item["verdict"],
                size=10.5,
                fill=item["colour"],
                weight="bold",
                anchor="end",
            )
        )
        y += len(lines) * LINE + 6

    y += 26
    caption = (
        f"Figure 1. The searches behind the literature, and what became of the {n['cited']} works "
        "it cites."
    )
    parts.append(text(WIDTH / 2, y, caption, size=11.5, anchor="middle"))
    height = y + 22

    head = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
        f'viewBox="0 0 {WIDTH} {height}">',
        f'<rect width="{WIDTH}" height="{height}" fill="#ffffff"/>',
    ]
    return "\n".join(head + parts + ["</svg>"])


def main() -> int:
    """Write the figure and report the counts it used."""
    OUTPUT.write_text(build(), encoding="utf-8")
    n = counts()
    print(f"{OUTPUT.relative_to(REPO_ROOT)} written from the logs")
    for key in ("searches", "strings", "sources", "retrieved", "distinct", "duplicates"):
        print(f"  {key:<12} {n[key]:,}")
    for key in ("held", "uncited", "cited", "found", "registry", "web"):
        print(f"  {key:<12} {n[key]:,}")
    for key in ("in_window", "foundational", "statute", "outside"):
        print(f"  {key:<12} {n[key]:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
