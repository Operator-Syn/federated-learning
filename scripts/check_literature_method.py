"""Check the literature method record: the search log, the included works, and the screening log.

The method note says how the papers were identified and why each one the review relies on is in it.
Three CSV files and a folder of stored search results carry that claim, and this check is what
stops the four from drifting apart:

- ``02-search-log.csv`` must equal the stored responses in ``raw/``, row for row. A log that
  disagrees with the response it records is a log nobody can reproduce a search from.
- ``04-included.csv`` must satisfy the recency rule the project settled on: a work published before
  the window is admitted only by naming what it defines, and a work that says it was found by the
  search must actually appear in the stored results.
- ``03-screening-log.csv`` must account for every PDF held under ``docs/``, and no row may name a
  file that is not there.

Content gaps are printed as findings and do not fail the run, because they are the author's
decisions: a cited work that predates the recency window, an included work with no PDF. Structure
that contradicts itself fails.

Run from the repository root:

    uv run python scripts/check_literature_method.py
"""

from __future__ import annotations

import csv
import json
import re
import sys
from datetime import date
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
METHOD = REPO_ROOT / "docs" / "literature" / "method"
DOCS = REPO_ROOT / "docs"
RAW = METHOD / "raw"
SEARCH_LOG = METHOD / "02-search-log.csv"
SCREENING_LOG = METHOD / "03-screening-log.csv"
INCLUDED = METHOD / "04-included.csv"
MATCH_LOG = METHOD / "05-openalex-match.csv"
WEB_LOG = METHOD / "06-web-location.csv"
FIGURE = METHOD / "literature-flow.svg"
NOTE = METHOD / "01-method.md"
DIAGRAM = METHOD / "literature-process.mmd"
PROVENANCE = METHOD / "09-library-provenance.csv"
TRACE = METHOD / "10-library-trace.csv"
LIBRARY_LOG = METHOD / "11-library-search-log.csv"
LIBRARY_RECOVERY = METHOD / "11-library-recovery.csv"

WINDOW_START = 2022
SOURCES = {"openalex", "crossref"}

SEARCH_FIELDS = [
    "search_id",
    "source",
    "topic",
    "exact_string",
    "filters",
    "date_run",
    "reported_total",
    "retrieved",
    "complete",
    "authenticated",
    "error",
]
INCLUDED_FIELDS = [
    "n",
    "source_file",
    "title",
    "first_author",
    "year",
    "year_status",
    "doi",
    "bib_key",
    "found_by_search",
    "search_ids",
    "provenance",
    "anchors",
    "notes",
]
SCREENING_FIELDS = [
    "source_file",
    "title",
    "year",
    "category",
    "doi",
    "decision",
    "reason",
    "notes",
]

SCREENING_REASONS = {"cited_in_spec_only", "outside_review_scope", "not_cited_in_review"}

MATCH_FIELDS = [
    "n",
    "first_author",
    "year",
    "title",
    "doi",
    "verdict",
    "matched_source",
    "matched_title",
    "matched_year",
    "matched_doi",
    "note",
]
MATCH_VERDICTS = {
    "exact",
    "version_mismatch",
    "metadata_differs",
    "doi_missing",
    "no_doi_entry",
    "not_indexed",
}

WEB_FIELDS = [
    "n",
    "first_author",
    "year",
    "title",
    "date_run",
    "trace_kind",
    "engine",
    "query",
    "url",
    "evidence",
    "reproduction",
]


def read_csv(path: Path, expected: list[str], problems: list[str]) -> list[dict[str, str]]:
    """Read one log, failing when its header is not the agreed one."""
    if not path.is_file():
        problems.append(f"{path.name}: missing")
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        if header != expected:
            problems.append(f"{path.name}: header {header} != {expected}")
            return []
        return list(reader)


def require_rows(path: Path, rows: list[dict[str, str]], problems: list[str]) -> None:
    """A log that exists with a header and no rows is empty, not complete.

    Every check below only runs over the rows it is given, so an emptied log used to pass by having
    nothing to object to. The trace log was truncated to its header during this session and the run
    stayed green, which is exactly the silent pass the whole file exists to prevent.
    """
    if path.is_file() and not rows:
        problems.append(f"{path.name}: exists but holds no rows")


def stored_results(problems: list[str]) -> dict[str, dict[str, Any]]:
    """Return the stored search responses keyed by ``<search_id>-<source>``."""
    results: dict[str, dict[str, Any]] = {}
    for path in sorted(RAW.glob("*.json")):
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            problems.append(f"raw/{path.name}: unreadable ({error})")
            continue
        results[path.stem] = entry
    return results


def check_search_log(
    rows: list[dict[str, str]], results: dict[str, dict[str, Any]], problems: list[str]
) -> None:
    """Every logged search must match the response it claims to summarise, and vice versa."""
    today = date.today()
    seen: set[str] = set()
    for row in rows:
        key = f"{row['search_id']}-{row['source']}"
        if key in seen:
            problems.append(f"02-search-log.csv: duplicate row {key}")
        seen.add(key)
        if row["source"] not in SOURCES:
            problems.append(f"02-search-log.csv: {key} has unknown source {row['source']!r}")
        if not row["exact_string"].strip():
            problems.append(f"02-search-log.csv: {key} records no search string")
        try:
            ran = date.fromisoformat(row["date_run"])
        except ValueError:
            problems.append(f"02-search-log.csv: {key} has no ISO date ({row['date_run']!r})")
        else:
            if ran > today:
                problems.append(f"02-search-log.csv: {key} is dated {ran}, which is in the future")
        try:
            count = int(row["retrieved"])
        except ValueError:
            problems.append(
                f"02-search-log.csv: {key} retrieved count {row['retrieved']!r} is not a number"
            )
            continue

        entry = results.get(key)
        if entry is None:
            problems.append(f"raw/{key}.json: no stored result for a logged search")
            continue
        for field in ("complete", "authenticated"):
            if row[field] not in {"yes", "no"}:
                problems.append(f"02-search-log.csv: {key} has {field} {row[field]!r}")
        if entry.get("exact_string") != row["exact_string"]:
            problems.append(f"{key}: logged string differs from the stored response")
        if entry.get("date_run") != row["date_run"]:
            problems.append(f"{key}: logged date differs from the stored response")
        if len(entry.get("records", [])) != count:
            problems.append(
                f"{key}: log says {count} retrieved, stored response holds "
                f"{len(entry.get('records', []))}"
            )
        if entry.get("error"):
            problems.append(
                f"{key}: the stored response records a failed search ({entry['error']})"
            )

    for key in sorted(set(results) - seen):
        problems.append(f"raw/{key}.json: stored result with no row in 02-search-log.csv")


def check_included(
    rows: list[dict[str, str]],
    results: dict[str, dict[str, Any]],
    problems: list[str],
    findings: list[str],
) -> None:
    """The included works must obey the recency rule and agree with the stored searches."""
    retrieved_ids: set[str] = set()
    retrieved_titles: list[str] = []
    for entry in results.values():
        for record in entry.get("records", []):
            retrieved_ids.add(record.get("id", ""))
            retrieved_titles.append(record.get("title", "").lower())

    seen: set[str] = set()
    for row in rows:
        number = row["n"]
        if number in seen:
            problems.append(f"04-included.csv: duplicate row {number}")
        seen.add(number)
        try:
            year = int(row["year"])
        except ValueError:
            problems.append(f"04-included.csv: row {number} has year {row['year']!r}")
            continue
        status = row["year_status"]
        if status not in {"in_window", "foundational", "outside_window", "not_subject_to_window"}:
            problems.append(f"04-included.csv: row {number} has status {status!r}")
        elif status == "in_window" and year < WINDOW_START:
            problems.append(f"04-included.csv: row {number} is {year} but marked in_window")
        elif status == "foundational" and not row["anchors"].strip():
            problems.append(f"04-included.csv: row {number} is foundational with nothing defined")
        elif status == "foundational" and year >= WINDOW_START:
            problems.append(f"04-included.csv: row {number} is {year} and needs no exception")
        elif status == "outside_window" and year >= WINDOW_START:
            problems.append(f"04-included.csv: row {number} is {year} but marked outside_window")
        elif status == "not_subject_to_window" and not row["notes"].strip():
            # The escape hatch for a statute or an official release: the rule is about the currency
            # of research, and a law is cited as the law. It may not be used silently.
            problems.append(
                f"04-included.csv: row {number} claims the window does not apply without saying why"
            )
        if status == "outside_window":
            findings.append(
                f"cited outside the {WINDOW_START} window: {row['first_author']} {year}"
            )
        if not row["bib_key"].strip():
            # A cited work with no entry in the generated bibliography is either a defect the
            # note explains (and the explanation is what a reader needs) or an unexplained gap.
            if row["notes"].strip():
                findings.append(
                    f"cited with no bibliography entry: {row['first_author']} {year} "
                    f"({row['notes']})"
                )
            else:
                problems.append(
                    f"04-included.csv: row {number} ({row['first_author']} {year}) has no "
                    "bibliography entry and no note saying why"
                )
        if not row["source_file"].strip():
            findings.append(f"cited but not held: {row['first_author']} {year}")

        found = row["found_by_search"].strip().lower()
        if found not in {"yes", "no"}:
            problems.append(f"04-included.csv: row {number} has found_by_search {found!r}")
            continue
        title_key = row["title"].lower().strip()
        # Three significant words minimum, matching the rule the search linker uses: a two-word
        # title sits inside hundreds of unrelated titles and would "match" by accident.
        words = [word for word in title_key.split() if len(word) > 3][:6]
        in_results = bool(row["doi"]) and row["doi"].lower() in retrieved_ids
        if len(words) >= 3:
            in_results = in_results or any(
                all(word in title for word in words) for title in retrieved_titles
            )
        if found == "yes" and not in_results:
            problems.append(
                f"04-included.csv: row {number} claims the search found it, but no stored "
                "response holds that DOI or title"
            )
        if found == "no" and in_results:
            findings.append(f"row {number} is marked not found but a stored response holds it")


def check_screening(
    rows: list[dict[str, str]], included: list[dict[str, str]], problems: list[str]
) -> None:
    """Every PDF held must have one row, and every included work must be marked included."""
    held = sorted(path.name for path in DOCS.rglob("*.pdf") if path.parent.name == "pdf")
    held += sorted(path.name for path in (DOCS / "reference").glob("*.pdf"))
    logged = [row["source_file"] for row in rows if row["source_file"] != "(not held)"]

    for name in sorted(set(held) - set(logged)):
        problems.append(f"03-screening-log.csv: {name} is held in docs/ with no row")
    for name in sorted(set(logged) - set(held)):
        problems.append(f"03-screening-log.csv: row {name} names a file that is not in docs/")

    for row in rows:
        decision = row["decision"]
        if decision == "include":
            if row["reason"].strip():
                problems.append(
                    f"03-screening-log.csv: {row['source_file']} is included with a reason"
                )
        elif decision == "held_not_cited":
            if row["reason"] not in SCREENING_REASONS:
                problems.append(
                    f"03-screening-log.csv: {row['source_file']} has reason {row['reason']!r}"
                )
        else:
            problems.append(f"03-screening-log.csv: {row['source_file']} has decision {decision!r}")

    included_files = {row["source_file"] for row in included if row["source_file"].strip()}
    included_rows = {row["source_file"] for row in rows if row["decision"] == "include"}
    for name in sorted(included_files - included_rows):
        problems.append(
            f"03-screening-log.csv: {name} is an included work but is not marked include"
        )


def check_match(
    rows: list[dict[str, str]],
    included: list[dict[str, str]],
    problems: list[str],
    findings: list[str],
) -> None:
    """The database match report must cover exactly the works the review includes, or it is stale.

    The report is produced by a network run, so it is optional: a repository without one still
    checks. What it may not be is partial, because a report covering some of the included works
    reads as a clean sweep of all of them.
    """
    included_numbers = {row["n"] for row in included}
    reported = {row["n"] for row in rows}
    for number in sorted(included_numbers - reported, key=lambda value: int(value or 0)):
        problems.append(f"05-openalex-match.csv: included row {number} has no match verdict")
    for number in sorted(reported - included_numbers, key=lambda value: int(value or 0)):
        problems.append(f"05-openalex-match.csv: row {number} is not an included work")
    for row in rows:
        if row["verdict"] not in MATCH_VERDICTS:
            problems.append(f"05-openalex-match.csv: row {row['n']} has verdict {row['verdict']!r}")
        elif row["verdict"] != "exact":
            findings.append(
                f"{row['verdict']}: {row['first_author']} {row['year']} — {row['note']}"
            )


def check_web_counts(rows: list[dict[str, str]], problems: list[str], note: Path) -> None:
    """The note's sentence about how many works are traced by DOI must match the trace log.

    It read "twenty-eight ... seven" while the log held 29 and 6, because it was the one count the
    checks skipped. A typed count nobody compares is a count that goes stale.
    """
    if not note.is_file():
        return
    body = " ".join(note.read_text(encoding="utf-8").split())
    registry = sum(1 for row in rows if row["trace_kind"] == "registry")
    web = sum(1 for row in rows if row["trace_kind"] == "web")
    same = sum(
        1
        for row in rows
        if row["trace_kind"] == "web" and row["reproduction"].startswith("same URL")
    )
    for phrase in (
        f"{registry} are traced by DOI",
        f"{web} by a web search",
        f"{same} returned the identical URL",
    ):
        if phrase not in body:
            problems.append(f"01-method.md: expected {phrase!r}; the note and the trace disagree")


def check_web(
    rows: list[dict[str, str]],
    included: list[dict[str, str]],
    problems: list[str],
    findings: list[str],
) -> None:
    """Every included work must be traceable to something a reader can open.

    A trace is one of two things: a DOI that resolves in its registry, or a web page found with a
    named engine and a query that was actually sent. Recording a URL without saying how it was
    found is a summary, not a trace, and re-running a paraphrase is impossible.
    """
    included_numbers = {row["n"] for row in included}
    traced = {row["n"] for row in rows}
    for number in sorted(included_numbers - traced, key=lambda value: int(value or 0)):
        problems.append(f"06-web-location.csv: included row {number} has no trace")
    for number in sorted(traced - included_numbers, key=lambda value: int(value or 0)):
        problems.append(f"06-web-location.csv: row {number} is not an included work")

    for row in rows:
        kind = row["trace_kind"]
        url = row["url"].strip()
        if kind not in {"registry", "web"}:
            problems.append(f"06-web-location.csv: row {row['n']} has trace_kind {kind!r}")
        elif kind == "registry" and not url.startswith("https://doi.org/"):
            problems.append(
                f"06-web-location.csv: row {row['n']} is a registry trace without a DOI URL"
            )
        elif kind == "web" and not url.startswith(("http://", "https://")):
            problems.append(
                f"06-web-location.csv: row {row['n']} is a web trace without an http URL"
            )
        for field in ("engine", "query", "evidence", "reproduction"):
            if not row[field].strip():
                problems.append(f"06-web-location.csv: row {row['n']} has no {field}")
        try:
            ran = date.fromisoformat(row["date_run"])
        except ValueError:
            problems.append(f"06-web-location.csv: row {row['n']} has no ISO search date")
        else:
            if ran > date.today():
                problems.append(f"06-web-location.csv: row {row['n']} is dated in the future")


def check_prose(held: int, uncited: int, problems: list[str]) -> None:
    """The note's own sentences about the library must match the logs.

    The figures are generated and checked, but the paragraph describing them was typed, and a typed
    count goes stale silently: it read 124 PDFs while 127 were held. Each phrase below carries a
    library count, and each is compared against the log the number comes from.
    """
    if not NOTE.is_file():
        return
    body = " ".join(NOTE.read_text(encoding="utf-8").split())
    expected = [f"{held} PDFs are held", f"the other {uncited} are read"]
    if not PROVENANCE.is_file():
        problems.append("09-library-provenance.csv: missing; run make literature-provenance")
    else:
        with PROVENANCE.open(newline="", encoding="utf-8") as handle:
            tally: dict[str, int] = {}
            for row in csv.DictReader(handle):
                tally[row["publisher"]] = tally.get(row["publisher"], 0) + 1
        for name in ("arXiv", "IEEE", "Elsevier", "ACM"):
            expected.append(f"{tally.get(name, 0)} from {name}")
        expected.append(
            f"{tally.get('Monash University working paper', 0)} from a Monash University "
            "working-paper series"
        )
    if not TRACE.is_file():
        problems.append("10-library-trace.csv: missing; run make literature-trace")
    else:
        with TRACE.open(newline="", encoding="utf-8") as handle:
            traced = list(csv.DictReader(handle))
        kinds: dict[str, int] = {}
        for row in traced:
            kinds[row["locator_kind"]] = kinds.get(row["locator_kind"], 0) + 1
        on_arxiv = [row for row in traced if row["publisher"] == "arXiv"]
        published = sum(1 for row in on_arxiv if row["published"] == "yes")
        expected += [
            f"Over {len(traced)} files:",
            f"| publisher DOI | {kinds.get('publisher DOI', 0)} |",
            f"| arXiv identifier | {kinds.get('arXiv id', 0)} |",
            f"| none | {kinds.get('none', 0)} |",
            f"{published} of the {len(on_arxiv)} are published",
            f"{len(on_arxiv) - published} exist only as preprints",
        ]
    for phrase in expected:
        if phrase not in body:
            problems.append(f"01-method.md: expected {phrase!r}; the note and the logs disagree")


def check_library_search(problems: list[str]) -> None:
    """The note's numbers for the library search must match the log it was generated from.

    The library search exists so the discovery is repeatable rather than asserted, which only holds
    if the rate it quotes is the rate the log shows.
    """
    if not (LIBRARY_LOG.is_file() and LIBRARY_RECOVERY.is_file()):
        problems.append("11-library-*.csv: missing; run make literature-library-search")
        return
    if not NOTE.is_file():
        return
    body = " ".join(NOTE.read_text(encoding="utf-8").split())
    with LIBRARY_LOG.open(newline="", encoding="utf-8") as handle:
        log = list(csv.DictReader(handle))
    recovered = list(csv.DictReader(LIBRARY_RECOVERY.open(newline="", encoding="utf-8")))
    retrieved = sum(int(row["retrieved"]) for row in log)
    strings = len({row["search_id"] for row in log})
    found = sum(1 for row in recovered if row["recovered"] == "yes")
    cut = next(
        (row for row in log if row["source"] == "openalex" and row["complete"] != "yes"), None
    )
    thin = next(
        (
            int(row["retrieved"])
            for row in log
            if row["search_id"] == "L7" and row["source"] == "openalex"
        ),
        0,
    )
    expected = [
        f"| strings | {strings},",
        f"| responses | {len(log)},",
        f"| records retrieved | {retrieved:,},",
        f"| held files the strings return | **{found} of {len(recovered)}** |",
    ]
    if cut is not None:
        expected.append(
            f"returned {int(cut['retrieved']):,} of the {int(cut['reported_total']):,} "
            "records OpenAlex holds"
        )
    expected.append(f"L10 returns a single record and L7 {thin}")
    for phrase in expected:
        if phrase not in body:
            problems.append(f"01-method.md: expected {phrase!r}; the note and the log disagree")


def check_diagram(problems: list[str]) -> None:
    """The note's Mermaid block must equal the generated diagram.

    The diagram is the simplified view a reader follows first, and it is the easiest place for a
    count to go stale because nothing renders it during a check. Comparing the fenced block with
    ``literature-process.mmd`` catches a hand-edited number the way the figure check catches a
    hand-drawn one.
    """
    if not DIAGRAM.is_file():
        problems.append("literature-process.mmd: missing; run make literature-diagram")
        return
    if not NOTE.is_file():
        problems.append("01-method.md: missing, so the diagram cannot be in the note")
        return
    match = re.search(r"```mermaid\n(.*?)\n```", NOTE.read_text(encoding="utf-8"), re.S)
    if match is None:
        problems.append("01-method.md: no mermaid block; run make literature-diagram")
        return
    if match.group(1).rstrip() != DIAGRAM.read_text(encoding="utf-8").rstrip():
        problems.append(
            "01-method.md: the mermaid block disagrees with literature-process.mmd; "
            "run make literature-diagram"
        )


def check_figure(
    retrieved: int,
    duplicates: int,
    included: int,
    registry: int,
    web: int,
    in_window: int,
    outside: int,
    problems: list[str],
) -> None:
    """The generated figure must carry the counts the logs hold now.

    A figure is a second copy of a number, and the copy a reader sees first is the one in the
    picture. Rebuilding it is `make literature-figure`; this stops a stale one shipping.
    """
    if not FIGURE.is_file():
        problems.append("literature-flow.svg: missing; run make literature-figure")
        return
    # Compare against the visible text, not the markup: the figure wraps a sentence across several
    # <text> elements, so a phrase is contiguous to a reader and not to a raw string search.
    svg = " ".join(re.sub(r"<[^>]+>", " ", FIGURE.read_text(encoding="utf-8")).split())
    expected = {
        # Each count must appear with its noun. A bare "n = 4" beside a flow of boxes read as a
        # total number of references, so the figure states "4 is outside with no justification yet"
        # and this check holds it to that phrasing.
        "records retrieved": f"{retrieved:,} records retrieved",
        "duplicates": f"{duplicates:,} duplicates",
        "included works": f"{included} works",
        "registry traces": f"{registry} resolve by DOI",
        "web traces": f"{web} sit outside every index",
        "works in the window": f"{in_window} are inside the four-year window",
        "works outside it": f"{outside} is outside with no justification yet",
    }
    for label, needle in expected.items():
        if needle not in svg:
            problems.append(
                f"literature-flow.svg: {label} should read {needle!r}; rebuild the figure"
            )


def main() -> int:
    """Check the three logs and their stored responses; print the funnel and the findings."""
    problems: list[str] = []
    findings: list[str] = []

    results = stored_results(problems)
    search_rows = read_csv(SEARCH_LOG, SEARCH_FIELDS, problems)
    included_rows = read_csv(INCLUDED, INCLUDED_FIELDS, problems)
    screening_rows = read_csv(SCREENING_LOG, SCREENING_FIELDS, problems)
    for path, rows in (
        (SEARCH_LOG, search_rows),
        (INCLUDED, included_rows),
        (SCREENING_LOG, screening_rows),
    ):
        require_rows(path, rows, problems)

    if search_rows:
        check_search_log(search_rows, results, problems)
    if included_rows:
        check_included(included_rows, results, problems, findings)
    if screening_rows and included_rows:
        check_screening(screening_rows, included_rows, problems)

    match_rows: list[dict[str, str]] = []
    web_rows: list[dict[str, str]] = []
    if MATCH_LOG.is_file() and included_rows:
        match_rows = read_csv(MATCH_LOG, MATCH_FIELDS, problems)
        require_rows(MATCH_LOG, match_rows, problems)
        if match_rows:
            check_match(match_rows, included_rows, problems, findings)
            matched = sum(1 for row in match_rows if row["verdict"] == "exact")
            print(f"works matched exactly in the registry: {matched} of {len(match_rows)}")
    elif included_rows:
        findings.append(
            "no 05-openalex-match.csv: the works were not checked against the databases"
        )

    if WEB_LOG.is_file() and included_rows:
        web_rows = read_csv(WEB_LOG, WEB_FIELDS, problems)
        require_rows(WEB_LOG, web_rows, problems)
        if web_rows:
            check_web(web_rows, included_rows, problems, findings)
            kinds: dict[str, int] = dict.fromkeys(("registry", "web"), 0)
            for row in web_rows:
                kinds[row["trace_kind"]] = kinds.get(row["trace_kind"], 0) + 1
            same = sum(1 for row in web_rows if row["reproduction"].strip() == "same URL")
            print(
                f"traced works: {len(web_rows)} "
                f"({kinds['registry']} by DOI, {kinds['web']} by web search); "
                f"{same} web queries reproduced the same URL on re-run"
            )

    retrieved = sum(len(entry.get("records", [])) for entry in results.values())
    unique = {
        record.get("id", "") for entry in results.values() for record in entry.get("records", [])
    }
    included = len(included_rows)
    found = sum(1 for row in included_rows if row["found_by_search"].strip().lower() == "yes")
    held = sum(1 for row in screening_rows if row["decision"] == "include")

    print(
        f"searches logged: {len(search_rows)}; "
        f"records retrieved: {retrieved}; unique: {len(unique)}"
    )
    print(f"held in the library: {len(screening_rows) - held}; included by the review: {included}")
    print(f"included works the verification search recovered: {found} of {included}")

    if included_rows:
        registry = sum(1 for row in web_rows if row["trace_kind"] == "registry")
        web = sum(1 for row in web_rows if row["trace_kind"] == "web")
        check_diagram(problems)
        check_library_search(problems)
        check_web_counts(web_rows, problems, NOTE)
        # `held` is what the review included; the library is every row in the screening log
        check_prose(held=len(screening_rows), uncited=len(screening_rows) - held, problems=problems)
        check_figure(
            retrieved=retrieved,
            duplicates=retrieved - len(unique),
            included=included,
            registry=registry,
            web=web,
            in_window=sum(1 for row in included_rows if row["year_status"] == "in_window"),
            outside=sum(1 for row in included_rows if row["year_status"] == "outside_window"),
            problems=problems,
        )

    for finding in findings:
        print(f"finding: {finding}")
    for problem in problems:
        print(f"problem: {problem}", file=sys.stderr)
    if problems:
        print(f"\n{len(problems)} problem(s)", file=sys.stderr)
        return 1
    print("\nThe literature method record is consistent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
