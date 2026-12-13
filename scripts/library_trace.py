"""Give every held PDF the same traceability the cited works got.

The 35 cited works are traceable: 28 resolve by DOI, 7 have a recorded web query with its engine and
date. The library behind them had none of that, and the searches that found those PDFs were never
logged — that fact cannot be undone now. What can be done is to give each file the strongest locator
it actually has:

* a DOI, from the PDF itself or from OpenAlex by title;
* an arXiv identifier, from the stamp arXiv prints down the margin;
* and, where a web query for that work was recorded in ``06-web-location.csv``, that query.

An identifier is a better locator than a search string: it resolves to the item itself instead of a
result page that may reorder tomorrow. Where no identifier exists the row says so rather than
implying a search that was never recorded.

Run from the repository root:

    uv run python scripts/library_trace.py

Writes ``docs/literature/method/10-library-trace.csv``.
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
METHOD = REPO_ROOT / "docs" / "literature" / "method"
PROVENANCE = METHOD / "09-library-provenance.csv"
WEB = METHOD / "06-web-location.csv"
OUTPUT = METHOD / "10-library-trace.csv"
KEY_FILE = Path("/home/yashindo/Git/API/openalex/apikey.txt")

FIELDS = [
    "file",
    "publisher",
    "doi",
    "venue",
    "record_type",
    "arxiv_id",
    "locator",
    "locator_kind",
    "published",
    "found_by",
    "query",
    "date_run",
    "status",
]


def api_key() -> str:
    """Return the OpenAlex key, or '' when it is not on disk."""
    try:
        return KEY_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def page_text(path: Path, pages: int = 1) -> str:
    """Return the opening pages as text; '' when extraction fails."""
    try:
        done = subprocess.run(
            ["pdftotext", "-f", "1", "-l", str(pages), str(path), "-"],
            capture_output=True,
            check=False,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return done.stdout.decode("utf-8", "ignore")


def arxiv_in(text: str) -> str:
    """Return the arXiv identifier printed on the page, or ''."""
    match = re.search(r"arXiv:\s*(\d{4}\.\d{4,5})(?:v\d+)?", text)
    if not match:
        match = re.search(r"(?:abs|pdf)/(\d{4}\.\d{4,5})", text)
    return match.group(1) if match else ""


def tokens(text: str) -> set[str]:
    """Return the significant words of a title."""
    return {word for word in re.findall(r"[a-z]{4,}", text.lower())}


def openalex_record(title: str) -> tuple[str, str, str]:
    """Return the (doi, venue, type) OpenAlex holds for a title, or three empties."""
    query = " ".join(title.split()[:10])
    if not query:
        return "", "", ""
    url = (
        "https://api.openalex.org/works?search="
        + urllib.parse.quote(query)
        + "&per_page=1&select=doi,title,type,primary_location"
    )
    headers = {"User-Agent": "fl-thesis-trace/1"}
    key = api_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    try:
        with urllib.request.urlopen(
            urllib.request.Request(url, headers=headers), timeout=40
        ) as response:
            payload = json.load(response)
    except (urllib.error.URLError, TimeoutError, ValueError):
        return "", "", ""
    results = payload.get("results") or []
    if not results:
        return "", "", ""
    hit = results[0]
    # a title search returns something for anything, so a close match is required
    overlap = len(tokens(query) & tokens(hit.get("title") or "")) / max(len(tokens(query)), 1)
    if overlap < 0.7:
        return "", "", ""
    doi = (hit.get("doi") or "").replace("https://doi.org/", "")
    source = (hit.get("primary_location") or {}).get("source") or {}
    return doi, source.get("display_name") or "", hit.get("type") or ""


PREPRINT_SERVERS = {"arxiv", "hal", "ssrn", "research square", "biorxiv", "medrxiv"}


def published_where(venue: str, record_type: str) -> str:
    """Return 'yes' when the work is published, 'no' when only a preprint exists."""
    if venue.strip().lower() in PREPRINT_SERVERS or record_type == "preprint" or not venue:
        return "no"
    return "yes"


def title_from_name(name: str) -> str:
    """Return the title a PDF's filename carries."""
    stem = name.rsplit(".pdf", 1)[0]
    return stem.split(" - ", 1)[1] if " - " in stem else stem


def main() -> int:
    """Build the trace log for every held PDF."""
    rows = list(csv.DictReader(PROVENANCE.open(newline="", encoding="utf-8")))
    web_rows = list(csv.DictReader(WEB.open(newline="", encoding="utf-8")))
    by_url = {row["url"].lower(): row for row in web_rows if row["url"]}

    traced = []
    for row in rows:
        path = next(REPO_ROOT.rglob(row["file"]), None)
        text = page_text(path) if path else ""
        doi = row["doi"] or ""
        arxiv_id = arxiv_in(text)
        venue, record_type = "", ""
        if not doi or row["publisher"] == "arXiv":
            found_doi, venue, record_type = openalex_record(title_from_name(row["file"]))
            doi = doi or found_doi
            time.sleep(0.12)
        if doi and not doi.startswith("10.48550"):
            locator, kind = f"https://doi.org/{doi}", "publisher DOI"
        elif arxiv_id:
            locator, kind = f"https://arxiv.org/abs/{arxiv_id}", "arXiv id"
        elif doi:
            locator, kind = f"https://doi.org/{doi}", "arXiv DOI"
        else:
            locator, kind = "", "none"

        recorded = by_url.get(locator.lower()) if locator else None
        traced.append(
            {
                "file": row["file"],
                "publisher": row["publisher"],
                "doi": doi,
                "venue": venue,
                "record_type": record_type,
                "arxiv_id": arxiv_id,
                "published": published_where(venue, record_type),
                "locator": locator,
                "locator_kind": kind,
                "found_by": recorded["engine"] if recorded else "not recorded",
                "query": recorded["query"] if recorded else "(no query was logged)",
                "date_run": recorded["date_run"] if recorded else "",
                "status": (
                    "locator recorded" if locator else "no identifier; findable by title only"
                ),
            }
        )

    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(traced)

    tally: dict[str, int] = {}
    for row in traced:
        tally[row["status"]] = tally.get(row["status"], 0) + 1
    print(f"{OUTPUT.relative_to(REPO_ROOT)}: {len(traced)} files")
    for status, count in sorted(tally.items(), key=lambda item: -item[1]):
        print(f"  {status:<44} {count:>4}")
    for kind in ("publisher DOI", "arXiv id", "arXiv DOI", "none"):
        count = sum(1 for row in traced if row["locator_kind"] == kind)
        print(f"  locator {kind:<36} {count:>4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
