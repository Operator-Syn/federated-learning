"""Build the screening log from the source library and the review's included works.

Run once, or after adding papers to the library. It writes
``docs/literature/method/03-screening-log.csv``, which records for every PDF held in ``docs/``
whether the review of related literature relies on it, and if not, why not.

This script does not decide eligibility. The review's included works are named in
``04-included.csv`` and come from the citation audit of the matrix sheets; everything else held is
recorded as *held, not cited*, with the reason the chapter does not use it. That distinction is the
honest one: a paper read for background was not screened out for failing a criterion.

Run from the repository root:

    uv run python scripts/literature_screening.py
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
METHOD = REPO_ROOT / "docs" / "literature" / "method"
LOG = METHOD / "03-screening-log.csv"
INCLUDED = METHOD / "04-included.csv"

# Reasons a held paper is not cited by the review. The first is about where the paper is used; the
# second about what it covers; the third says plainly that the review has no claim resting on it.
SPEC_ONLY = "cited_in_spec_only"
OUTSIDE_SCOPE = "outside_review_scope"
NOT_CITED = "not_cited_in_review"

# Categories whose papers the review does not draw on. The technical specification cites the
# forecasting methods; the national context and interoperability material belong to Chapter 1.
CATEGORY_REASONS: dict[str, str] = {
    "docs/literature/methods": SPEC_ONLY,
    "docs/interoperability": OUTSIDE_SCOPE,
    "docs/reference": OUTSIDE_SCOPE,
}

FIELDS = ["source_file", "title", "year", "category", "doi", "decision", "reason", "notes"]


def year_from_name(name: str) -> str:
    """Return the year embedded in a ``SurnameYear - Title.pdf`` file name, or ''."""
    match = re.match(r"^[^\d]*(\d{4})[a-z]?\s+-\s+", name)
    return match.group(1) if match else ""


def title_from_name(name: str) -> str:
    """Return the paper title from a file name, without its ``SurnameYear - `` prefix."""
    return re.sub(r"^[^\d]*\d{4}[a-z]?\s+-\s+", "", name).removesuffix(".pdf").strip()


def read_logged_titles(log: Path) -> dict[str, str]:
    """Return the title the log already has for each file, empty when there is no log yet.

    A file name writes the colon of a title as `` - ``, because Windows cannot store a colon. The
    log is where the title is written in full, so a title that stands there is kept.
    """
    if not log.exists():
        return {}
    with log.open(newline="", encoding="utf-8") as handle:
        return {row["source_file"]: row["title"] for row in csv.DictReader(handle)}


def read_included() -> list[dict[str, str]]:
    """Return the included works as a list, in file order."""
    with INCLUDED.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    """Write the screening log, one row per PDF held in ``docs/``."""
    included = read_included()
    logged_titles = read_logged_titles(LOG)
    by_file = {row["source_file"]: row for row in included if row["source_file"]}
    pdfs = sorted(path for path in (REPO_ROOT / "docs").rglob("*.pdf") if path.parent.name == "pdf")
    reference = sorted((REPO_ROOT / "docs" / "reference").glob("*.pdf"))
    rows: list[dict[str, str]] = []
    for path in pdfs + reference:
        relative = path.relative_to(REPO_ROOT)
        category = relative.parent.parent.as_posix()
        record = by_file.get(path.name)
        row = {
            "source_file": path.name,
            "title": logged_titles.get(path.name) or title_from_name(path.name),
            "year": year_from_name(path.name),
            "category": category,
            "doi": record["doi"] if record else "",
            "decision": "include" if record else "held_not_cited",
            "reason": "",
            "notes": "",
        }
        if record:
            row["notes"] = f"included: {record['provenance']}"
        elif category in CATEGORY_REASONS:
            row["reason"] = CATEGORY_REASONS[category]
            row["notes"] = "category rule"
        else:
            row["reason"] = NOT_CITED
            row["notes"] = "no claim in the chapter rests on it"
        rows.append(row)

    held_names = {row["source_file"] for row in rows}
    missing = [row for row in included if row["source_file"] not in held_names]
    for record in missing:
        # A work the review cites with no PDF on disk is a gap, not a row to drop: it is written
        # into the log so the check reports it instead of the paper vanishing from the record. Keyed
        # by title, because several such works share an empty file name.
        rows.append(
            {
                "source_file": "(not held)",
                "title": record["title"],
                "year": record["year"],
                "category": "(not held)",
                "doi": record["doi"],
                "decision": "include",
                "reason": "",
                "notes": f"included: {record['provenance']}; no PDF in docs/",
            }
        )
    if missing:
        print(f"included works with no PDF in docs/: {len(missing)}")

    with LOG.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    counts = {}
    for row in rows:
        counts[row["decision"]] = counts.get(row["decision"], 0) + 1
    print(f"{LOG.relative_to(REPO_ROOT)}: {len(rows)} rows {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
