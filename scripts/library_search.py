"""Search for the library's own sources, and record it.

The searches that originally found the 127 held PDFs were never written down, so they cannot be
replayed. This does not pretend to recover them. It runs, today, a set of strings written for
each topic the library covers, records every string and every response the way the review's
search does, and reports how many of the 127 files the strings actually return.

That converts an untraceable provenance into a dated, repeatable one: a reader can copy a string,
run it, and get the same records back. What it does not do is claim these are the strings that were
used at the time — they are not, and no record of those exists.

Run from the repository root:

    uv run python scripts/library_search.py            # run the searches and rebuild the logs
    uv run python scripts/library_search.py --log      # rebuild the logs from stored responses

Writes ``docs/literature/method/raw-library/*.json``, ``11-library-search-log.csv`` and
``11-library-recovery.csv``.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from datetime import date
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from literature_search import (  # noqa: E402
    PAGE_SIZE,
    SOURCES,
    api_key,
    fetch_crossref,
    fetch_openalex,
    identifier,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
METHOD = REPO_ROOT / "docs" / "literature" / "method"
RAW_DIR = METHOD / "raw-library"
SEARCH_LOG = METHOD / "11-library-search-log.csv"
RECOVERY = METHOD / "11-library-recovery.csv"
TRACE = METHOD / "10-library-trace.csv"

LOG_FIELDS = [
    "search_id",
    "topic",
    "source",
    "exact_string",
    "filters",
    "date_run",
    "reported_total",
    "retrieved",
    "complete",
    "authenticated",
]

# One string per topic the library actually spans. The reviews' nine strings were written for the
# chapters; these are written for the shelves: federated learning, forecasting, pharmacy stock, and
# the Philippine health system.
SEARCHES: list[tuple[str, str, str]] = [
    ("L1", "federated client selection", '"federated learning" "client selection"'),
    ("L2", "federated personalisation", '"federated learning" personalization'),
    ("L3", "federated aggregation", '"federated learning" "communication efficient" aggregation'),
    ("L4", "federated heterogeneity", '"federated learning" "non-IID" heterogeneity'),
    ("L5", "intermittent demand", '"intermittent demand" forecasting'),
    ("L6", "forecast reconciliation", '"forecast reconciliation" hierarchical'),
    ("L7", "medicine demand", '"medicine demand" forecasting pharmacy'),
    ("L8", "drug stockout", 'drug stockout "supply chain" forecasting'),
    ("L9", "prescriptive analytics", '"prescriptive analytics" demand prediction'),
    (
        "L10",
        "Philippine health records",
        'Philippines "primary health care" "electronic medical record"',
    ),
]

FIELDS = {
    "openalex": fetch_openalex,
    "crossref": fetch_crossref,
}


def run(search_id: str, topic: str, query: str) -> list[dict[str, Any]]:
    """Run one string against every source, storing each response."""
    written: list[dict[str, Any]] = []
    for source in SOURCES:
        entry: dict[str, Any] = {
            "search_id": search_id,
            "source": source,
            "topic": topic,
            "exact_string": query,
            "filters": SOURCES[source][0],
            "date_run": date.today().isoformat(),
            "page_size": PAGE_SIZE,
            "authenticated": "yes" if source == "openalex" and api_key() else "no",
        }
        try:
            total, records, complete = FIELDS[source](query)
        except RuntimeError as error:
            entry.update(
                {"error": str(error), "reported_total": None, "records": [], "complete": "no"}
            )
            print(f"  {search_id} {source}: FAILED - {error}")
        else:
            entry.update(
                {
                    "reported_total": total,
                    "retrieved": len(records),
                    "complete": "yes" if complete else "no",
                    "records": [
                        {
                            "id": identifier(record),
                            "title": record.title,
                            "year": record.year,
                            "doi": record.doi,
                            "venue": record.venue,
                        }
                        for record in records
                        if record.title
                    ],
                }
            )
            print(f"  {search_id} {source}: {total} reported, {len(records)} retrieved")
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        (RAW_DIR / f"{search_id}-{source}.json").write_text(
            json.dumps(entry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        written.append(entry)
    return written


def stored() -> list[dict[str, Any]]:
    """Return every stored response."""
    if not RAW_DIR.is_dir():
        return []
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(RAW_DIR.glob("*.json"))]


def write_log(entries: list[dict[str, Any]]) -> Path:
    """Write the search log from the stored responses."""
    rows = [
        {
            "search_id": entry["search_id"],
            "topic": entry.get("topic", ""),
            "source": entry["source"],
            "exact_string": entry["exact_string"],
            "filters": entry.get("filters", ""),
            "date_run": entry["date_run"],
            "reported_total": entry.get("reported_total") if entry.get("reported_total") else "",
            "retrieved": len(entry.get("records", [])),
            "complete": entry.get("complete", "no"),
            "authenticated": entry.get("authenticated", "no"),
        }
        for entry in entries
        if "date_run" in entry
    ]
    rows.sort(key=lambda row: (row["search_id"], row["source"]))
    with SEARCH_LOG.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return SEARCH_LOG


def words(text: str) -> set[str]:
    """Return the significant words of a title."""
    return {word for word in re.findall(r"[a-z]{4,}", text.lower())}


def find(entry_records: list[tuple[str, list[dict[str, Any]]]], doi: str, title: str) -> list[str]:
    """Return the search ids whose records contain this work, by DOI first and title second."""
    hits: list[str] = []
    wanted = doi.lower().strip()
    wanted_words = words(title)
    for search_id, records in entry_records:
        for record in records:
            if not isinstance(record, dict):
                continue
            record_doi = (record.get("doi") or "").lower().strip()
            if wanted and record_doi and record_doi == wanted:
                hits.append(search_id)
                break
            if not wanted and len(wanted_words) >= 4:
                if len(wanted_words & words(record.get("title") or "")) >= 4:
                    hits.append(search_id)
                    break
    return sorted(set(hits))


def write_recovery(entries: list[dict[str, Any]]) -> Path:
    """Write, per held file, the search ids whose records contain it."""
    by_search: list[tuple[str, list[dict[str, Any]]]] = [
        (entry["search_id"], entry.get("records", [])) for entry in entries if entry.get("records")
    ]
    rows = []
    for trace in csv.DictReader(TRACE.open(newline="", encoding="utf-8")):
        title = trace["file"].rsplit(".pdf", 1)[0]
        title = title.split(" - ", 1)[1] if " - " in title else title
        hits = find(by_search, trace.get("doi", ""), title)
        rows.append(
            {
                "file": trace["file"],
                "publisher": trace.get("publisher", ""),
                "doi": trace.get("doi", ""),
                "recovered": "yes" if hits else "no",
                "searches": ";".join(hits),
            }
        )
    with RECOVERY.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["file", "publisher", "doi", "recovered", "searches"]
        )
        writer.writeheader()
        writer.writerows(rows)
    return RECOVERY


def main() -> int:
    """Run the searches (unless --log) and rebuild both logs."""
    if "--log" not in sys.argv:
        for search_id, topic, query in SEARCHES:
            run(search_id, topic, query)
    entries = stored()
    write_log(entries)
    write_recovery(entries)

    recovery = list(csv.DictReader(RECOVERY.open(newline="", encoding="utf-8")))
    found = sum(1 for row in recovery if row["recovered"] == "yes")
    searches = {entry["search_id"] for entry in entries}
    over = f"{len(entries)} responses over {len(searches)} strings"
    print(f"{SEARCH_LOG.relative_to(REPO_ROOT)}: {over}")
    print(f"{RECOVERY.relative_to(REPO_ROOT)}: {found} of {len(recovery)} held files returned")
    by_string: dict[str, int] = {}
    for row in recovery:
        for search_id in filter(None, row["searches"].split(";")):
            by_string[search_id] = by_string.get(search_id, 0) + 1
    for search_id in sorted(by_string):
        print(f"  {search_id:<4} returns {by_string[search_id]:>3} of {len(recovery)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
