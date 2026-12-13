"""Run the literature searches the method note records, and store what they returned.

The note in ``docs/literature/method/01-method.md`` says which sources were queried, with which
strings and filters, and on what date. This script is what makes that paragraph re-runnable
instead of a claim: it sends the same queries to OpenAlex and Crossref and writes one JSON file per
search under ``docs/literature/method/raw/``. The screening log is built from those files, and the
repository check compares the two, so a record cannot be dropped or invented between the search and
the decision.

Run from the repository root:

    uv run python scripts/literature_search.py

Two limits are recorded rather than hidden. Each search retrieves at most ``PAGE_SIZE`` records in
relevance order, while the source reports how many it holds in total; both the reported total and
the number actually retrieved are written to the JSON, and the note explains the cap. A search that
fails is written with an ``error`` field and no records, because a failed request must not be
recorded as an empty result.
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "docs" / "literature" / "method" / "raw"

# The API documents 100 as the maximum for one page, so a page is a page.
PAGE_SIZE = 100
# A guard, not a policy: a query that keeps paging past this is asking the wrong question.
MAX_PAGES = 40
TIMEOUT = 45

# The strings are the ones printed in the method note. ``topic`` names the part of the review of
# related literature each one is meant to supply, so the screening log can be read by subject. One
# string per section was the design rule: S7 and S8 were missing from the first run, which is why
# the review's heterogeneity and personalization sections had no search behind them.
SEARCHES: list[tuple[str, str, str]] = [
    ("S1", "client selection", '"federated learning" "client selection"'),
    ("S2", "intermittent availability", '"federated learning" intermittent availability'),
    ("S3", "stragglers and dropped clients", '"federated learning" straggler dropout'),
    ("S4", "fairness and participation", '"federated learning" fairness participation'),
    ("S5", "healthcare demand forecasting", '"federated learning" healthcare demand forecasting'),
    ("S6", "medicine stockouts", "medicine demand forecasting stockout health facility"),
    ("S7", "statistical heterogeneity", '"federated learning" "non-iid"'),
    ("S8", "personalization", '"federated learning" personalization'),
    ("S9", "medicine forecasting methods", "medicine demand forecasting machine learning"),
]


@dataclass(frozen=True)
class Retrieved:
    """One record as it arrived from a source, reduced to the fields a screen needs."""

    title: str
    year: int | None
    doi: str
    venue: str
    source_id: str


def normalise_doi(value: str | None) -> str:
    """Return a bare DOI, lowercased, or '' when the record has none."""
    if not value:
        return ""
    text = value.strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
    return text.strip()


def api_key() -> str:
    """Return the OpenAlex key from the environment, else from a gitignored ``.env``, else ''.

    A key is optional: without one the searches still run, on the smaller anonymous budget. The key
    is never written into this file or into a log — only whether one was used is recorded.
    """
    key = os.environ.get("OPENALEX_API_KEY", "").strip()
    if key:
        return key
    env_file = REPO_ROOT / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, _, value = line.strip().partition("=")
            if name.strip() == "OPENALEX_API_KEY":
                return value.strip().strip('"').strip("'")
    return ""


def request_json(
    url: str, headers: dict[str, str] | None = None, attempts: int = 3
) -> dict[str, Any]:
    """Fetch JSON, retrying a throttled or garbled response rather than recording it as empty."""
    last: Exception | None = None
    request_headers = {"User-Agent": "fl-thesis-literature/1"}
    request_headers.update(headers or {})
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers=request_headers)
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError) as error:
            last = error
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"request failed after {attempts} attempts: {last}")


def fetch_openalex(query: str) -> tuple[int, list[Retrieved], bool]:
    """Return the reported total, every matching record, and whether the paging finished.

    Cursor paging is the only way to get past the first page, and a key is required for it, so a
    keyed run retrieves the whole result set instead of the top of the relevance ranking.
    """
    key = api_key()
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    quoted = urllib.parse.quote(query)
    filters = f"title_and_abstract.search:{quoted},language:en"
    base = (
        f"https://api.openalex.org/works?filter={filters}"
        f"&per-page={PAGE_SIZE}&sort=relevance_score:desc"
    )
    url = f"{base}&cursor=*"
    total = 0
    records: list[Retrieved] = []
    pages = 0
    while url and pages < MAX_PAGES:
        payload = request_json(url, headers=headers)
        total = int(payload.get("meta", {}).get("count", 0))
        for work in payload.get("results", []):
            location = work.get("primary_location") or {}
            source = location.get("source") or {}
            records.append(
                Retrieved(
                    title=(work.get("title") or work.get("display_name") or "").strip(),
                    year=work.get("publication_year"),
                    doi=normalise_doi(work.get("doi")),
                    venue=(source.get("display_name") or "").strip()
                    if isinstance(source, dict)
                    else "",
                    source_id=work.get("id", ""),
                )
            )
        pages += 1
        cursor = (payload.get("meta") or {}).get("next_cursor")
        if not cursor or len(records) >= total:
            break
        url = f"{base}&cursor={cursor}"
        time.sleep(0.2)
    return total, records, len(records) >= total


def fetch_crossref(query: str) -> tuple[int, list[Retrieved], bool]:
    """Return the reported total, the first page of Crossref results, and False for completeness.

    Crossref's bibliographic query is not paged here: paging a relevance ranking that reorders
    between requests buys nothing, and its reported total counts every record sharing any term.
    """
    params = urllib.parse.urlencode(
        {
            "query.bibliographic": query,
            "rows": PAGE_SIZE,
            "select": "DOI,title,issued,container-title,type",
        }
    )
    payload = request_json(f"https://api.crossref.org/works?{params}")
    message = payload.get("message", {})
    total = int(message.get("total-results", 0))
    records: list[Retrieved] = []
    for item in message.get("items", []):
        titles = item.get("title") or []
        venues = item.get("container-title") or []
        parts = (item.get("issued") or {}).get("date-parts") or [[None]]
        year = parts[0][0] if parts and parts[0] else None
        records.append(
            Retrieved(
                title=(titles[0] if titles else "").strip(),
                year=year if isinstance(year, int) else None,
                doi=normalise_doi(item.get("DOI")),
                venue=(venues[0] if venues else "").strip(),
                source_id=item.get("DOI", ""),
            )
        )
    return total, records, False


SOURCES = {
    "openalex": (
        "title_and_abstract.search, language:en, relevance order",
        fetch_openalex,
    ),
    "crossref": (
        "query.bibliographic, first page in relevance order",
        fetch_crossref,
    ),
}


def identifier(record: Retrieved) -> str:
    """Return the stable key a record is deduplicated on: its DOI, else a title-and-year key."""
    if record.doi:
        return record.doi
    slug = re.sub(r"[^a-z0-9]+", "-", record.title.lower()).strip("-")
    return f"title:{slug}:{record.year or 'nd'}"


def run_search(search_id: str, topic: str, query: str) -> list[dict[str, Any]]:
    """Run one string against every source and write one JSON file per source."""
    written: list[dict[str, Any]] = []
    today = date.today().isoformat()
    for source, (filters, fetcher) in SOURCES.items():
        path = RAW_DIR / f"{search_id}-{source}.json"
        entry: dict[str, object] = {
            "search_id": search_id,
            "source": source,
            "topic": topic,
            "exact_string": query,
            "filters": filters,
            "date_run": today,
            "page_size": PAGE_SIZE,
            "authenticated": "yes" if source == "openalex" and api_key() else "no",
        }
        try:
            total, records, complete = fetcher(query)
        except RuntimeError as error:
            entry.update(
                {"error": str(error), "reported_total": None, "records": [], "complete": "no"}
            )
            print(f"  {search_id} {source}: FAILED — {error}")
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
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(entry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        written.append(entry)
    return written


def write_search_log() -> Path:
    """Write ``02-search-log.csv`` from the stored result files, and return its path.

    The log is generated from the result files rather than typed beside them: a hand-written row
    and a stored response drift apart quietly, and the check compares the two to catch it.
    """
    rows = []
    for path in sorted(RAW_DIR.glob("*.json")):
        entry = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            {
                "search_id": entry["search_id"],
                "source": entry["source"],
                "topic": entry["topic"],
                "exact_string": entry["exact_string"],
                "filters": entry["filters"],
                "date_run": entry["date_run"],
                "reported_total": ""
                if entry.get("reported_total") is None
                else entry["reported_total"],
                "retrieved": len(entry.get("records", [])),
                "complete": entry.get("complete", "no"),
                "authenticated": entry.get("authenticated", "no"),
                "error": entry.get("error", ""),
            }
        )
    rows.sort(key=lambda row: (row["search_id"], row["source"]))
    target = RAW_DIR.parent / "02-search-log.csv"
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return target


def normalise_title(text: str) -> str:
    """Return a title reduced to lowercase words, for matching across sources."""
    text = text.replace("{", "").replace("}", "")
    text = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    return " ".join(text.split())


def link_included() -> Path:
    """Rewrite ``found_by_search`` and ``search_ids`` in ``04-included.csv`` from the responses.

    Those two columns are derived, and derived columns drift when they are maintained by hand.
    Matching is by DOI first and then by the significant words of the title, because Crossref
    records often lack a DOI and titles carry subtitles and case differences.
    """
    by_doi: dict[str, set[str]] = {}
    titles: list[tuple[str, str]] = []
    for path in sorted(RAW_DIR.glob("*.json")):
        entry = json.loads(path.read_text(encoding="utf-8"))
        source_id = f"{entry['search_id']}-{entry['source']}"
        for record in entry.get("records", []):
            if record.get("doi"):
                by_doi.setdefault(record["doi"].lower(), set()).add(source_id)
            titles.append((source_id, normalise_title(record.get("title", ""))))

    target = RAW_DIR.parent / "04-included.csv"
    with target.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = list(reader)

    found = 0
    for row in rows:
        hits: set[str] = set()
        doi = row["doi"].strip().lower()
        if doi:
            hits |= by_doi.get(doi, set())
        words = [word for word in normalise_title(row["title"]).split() if len(word) > 3][:6]
        # Three significant words minimum: a two-word title matches half a topic's titles.
        if len(words) >= 3:
            hits |= {sid for sid, title in titles if all(word in title for word in words)}
        row["found_by_search"] = "yes" if hits else "no"
        row["search_ids"] = ";".join(sorted(hits))
        found += bool(hits)

    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{target.name}: {found} of {len(rows)} included works found by the search")
    return target


def main() -> int:
    """Run every search in the note's table, or rebuild the log from stored results with --log."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if "--log" in sys.argv:
        if not any(RAW_DIR.glob("*.json")):
            print(f"no stored results under {RAW_DIR}; run the searches first")
            return 1
        target = write_search_log()
        print(f"wrote {target.relative_to(REPO_ROOT)} from stored results")
        return 0
    print(f"writing to {RAW_DIR.relative_to(REPO_ROOT)}")
    if "--link" in sys.argv:
        if not any(RAW_DIR.glob("*.json")):
            print(f"no stored results under {RAW_DIR}; run the searches first")
            return 1
        write_search_log()
        link_included()
        return 0
    failures = 0
    for search_id, topic, query in SEARCHES:
        print(f"{search_id} {topic}: {query}")
        for entry in run_search(search_id, topic, query):
            if entry.get("error"):
                failures += 1
    files = sorted(RAW_DIR.glob("*.json"))
    print(f"\n{len(files)} result files written, {failures} failed searches")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
