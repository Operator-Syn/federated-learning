"""Check that each work the review relies on is the same record the databases hold.

The screening log records whether a search returned a work, which is not the same claim as that the
work in the library is the work in the database. Titles carry subtitles, preprints become journal
articles, and an index can attach a DOI to the wrong record. This script asks about each included
work directly and writes ``05-openalex-match.csv`` with a verdict for each one.

Crossref answers for a DOI, because it is the DOI registry. OpenAlex is asked too, and where the two
disagree the report says so rather than blaming our record. A work with no DOI is looked up by
title, and the DOI the index offers is written down so it can be added to Zotero.

Verdicts:

- ``exact`` — the registry's title and year agree with the record.
- ``version_mismatch`` — same work, different year: the record cites one version, the registry holds
  another. This is the case the four-year window turns on.
- ``metadata_differs`` — the registry disagrees on the title itself.
- ``doi_missing`` — no DOI recorded, found by title, and the index offers one to add.
- ``no_doi_entry`` — no DOI recorded and no bibliography entry.
- ``not_indexed`` — no DOI recorded and no title search finds it in either database.

Run from the repository root (needs the network, and optionally OPENALEX_API_KEY):

    uv run python scripts/openalex_match.py
"""

from __future__ import annotations

import csv
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
METHOD = REPO_ROOT / "docs" / "literature" / "method"
INCLUDED = METHOD / "04-included.csv"
OUTPUT = METHOD / "05-openalex-match.csv"
TIMEOUT = 45

FIELDS = [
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


def api_key() -> str:
    """Return the OpenAlex key, or '' when the run is anonymous."""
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


def get_json(url: str, keyed: bool = False) -> dict[str, Any] | None:
    """Return the JSON body, or None for a 404. Any other failure is loud."""
    headers = {"User-Agent": "fl-thesis-match/1"}
    if keyed:
        key = api_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise RuntimeError(f"{url} answered {error.code}") from error
    except (urllib.error.URLError, TimeoutError, ValueError) as error:
        raise RuntimeError(f"request failed: {error}") from error


def normalise(text: str) -> str:
    """Reduce a title to comparable words."""
    text = text.replace("{", "").replace("}", "")
    text = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    return " ".join(text.split())


def similar(left: str, right: str) -> bool:
    """True when every significant word of the shorter title appears in the longer one.

    Both directions are tried because a registry sometimes holds the short form: ACM's record for
    FedBalancer is titled "FedBalancer" alone, and comparing that against the full title one way
    round would call the same paper two different works.
    """
    first = [word for word in normalise(left).split() if len(word) > 3]
    second = [word for word in normalise(right).split() if len(word) > 3]
    if not first or not second:
        return False
    short, long = (first, second) if len(first) <= len(second) else (second, first)
    return all(word in long for word in short)


def crossref_record(doi: str) -> dict[str, Any] | None:
    """Return title and year for a DOI from Crossref, or None when Crossref does not hold it."""
    payload = get_json(f"https://api.crossref.org/works/{urllib.parse.quote(doi)}")
    if payload is None:
        return None
    message = payload.get("message", {})
    titles = message.get("title") or [""]
    parts = (message.get("issued") or {}).get("date-parts") or [[None]]
    year = parts[0][0] if parts and parts[0] else None
    return {"title": titles[0], "year": str(year) if year else "", "source": "crossref"}


def datacite_record(doi: str) -> dict[str, Any] | None:
    """Return title and year for a DOI from DataCite, where arXiv and repository DOIs live."""
    payload = get_json(f"https://api.datacite.org/dois/{urllib.parse.quote(doi)}")
    if payload is None:
        return None
    attributes = (payload.get("data") or {}).get("attributes") or {}
    titles = attributes.get("titles") or []
    title = titles[0].get("title", "") if titles and isinstance(titles[0], dict) else ""
    year = attributes.get("publicationYear")
    return {"title": title, "year": str(year) if year else "", "source": "datacite"}


def registry_record(doi: str) -> dict[str, Any] | None:
    """Return the DOI's own record, asking Crossref and then DataCite.

    A DOI is registered with exactly one agency, and which one is not visible from its shape: an
    arXiv DOI starts as 10.48550 and lives in DataCite, while an IEEE DOI lives in Crossref. Asking
    only one agency reports every paper in the other as unresolvable.
    """
    return crossref_record(doi) or datacite_record(doi)


def close_in_length(left: str, right: str, slack: int = 6) -> bool:
    """True when two titles are of comparable length in significant words.

    The word-containment test alone accepts a four-word title as present inside a fourteen-word
    paper about it, which is how the statute "Universal Health Care Act" matched an article on the
    Act's implementation.
    """
    first = len([word for word in normalise(left).split() if len(word) > 3])
    second = len([word for word in normalise(right).split() if len(word) > 3])
    return abs(first - second) <= slack


def openalex_by_title(title: str, year: str) -> dict[str, Any] | None:
    """Return a confident title match from OpenAlex, or None.

    A DOI-less record is only accepted when the index's title contains ours *and* the years are
    within one of each other. Without the year guard, "Essential medicines" matches a 2016 Lancet
    paper of that name and the statute "Universal Health Care Act" matches an article about it.
    """
    payload = get_json(
        "https://api.openalex.org/works?search="
        f"{urllib.parse.quote(title)}&per-page=5&select=id,doi,title,publication_year",
        keyed=True,
    )
    for work in (payload or {}).get("results", []):
        found_year = str(work.get("publication_year") or "")
        found_title = str(work.get("title") or "")
        if not similar(title, found_title) or not close_in_length(title, found_title):
            continue
        try:
            close = year and found_year and abs(int(year) - int(found_year)) <= 1
        except ValueError:
            close = False
        if not close:
            continue
        return {
            "title": work.get("title") or "",
            "year": found_year,
            "doi": re.sub(r"^https?://(dx\.)?doi\.org/", "", str(work.get("doi") or "")),
        }
    return None


def judge(row: dict[str, str]) -> dict[str, str]:
    """Return the verdict row for one included work."""
    result = {field: "" for field in FIELDS}
    result.update(
        {
            "n": row["n"],
            "first_author": row["first_author"],
            "year": row["year"],
            "title": row["title"],
            "doi": row["doi"],
        }
    )

    doi = row["doi"].strip()
    if doi:
        registry = registry_record(doi)
        if registry is None:
            result["verdict"] = "not_indexed"
            result["note"] = "the recorded DOI does not resolve in Crossref or DataCite"
            return result
        result["matched_source"] = str(registry["source"])
        result["matched_title"] = str(registry["title"])
        result["matched_year"] = str(registry["year"])
        result["matched_doi"] = doi
        title_ok = similar(row["title"], result["matched_title"])
        year_ok = result["matched_year"] == row["year"]
        if title_ok and year_ok:
            result["verdict"] = "exact"
        elif title_ok:
            result["verdict"] = "version_mismatch"
            result["note"] = (
                f"the record cites {row['year']}, the registry holds {result['matched_year']}"
            )
        else:
            result["verdict"] = "metadata_differs"
            result["note"] = "the registry's title is a different work"
        return result

    found = openalex_by_title(row["title"], row["year"])
    if found is None:
        result["verdict"] = "not_indexed"
        result["note"] = (
            "no DOI in the citation and no confident title match: a web or legal item cited by "
            "URL, or a paper the index does not hold"
        )
        return result
    result["matched_source"] = "openalex"
    result["matched_title"] = str(found["title"])
    result["matched_year"] = str(found["year"])
    result["matched_doi"] = str(found["doi"])
    if row["bib_key"].strip():
        result["verdict"] = "doi_missing"
        result["note"] = "add the DOI to the Zotero record" if found["doi"] else "no DOI offered"
    else:
        result["verdict"] = "no_doi_entry"
        result["note"] = "no DOI, no bibliography entry; indexed under the DOI shown"
    return result


def main() -> int:
    """Match every included work against the databases and write the report."""
    if not INCLUDED.is_file():
        print(f"{INCLUDED.name} is missing; run scripts/literature_screening.py first")
        return 1
    with INCLUDED.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    results: list[dict[str, str]] = []
    for index, row in enumerate(rows, start=1):
        try:
            results.append(judge(row))
        except RuntimeError as error:
            print(f"  {row['first_author']} {row['year']}: FAILED — {error}")
            return 1
        print(
            f"  [{index}/{len(rows)}] {row['first_author']} {row['year']}: {results[-1]['verdict']}"
        )
        time.sleep(0.15)

    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(results)

    counts: dict[str, int] = {}
    for result in results:
        counts[result["verdict"]] = counts.get(result["verdict"], 0) + 1
    print(f"\n{OUTPUT.name}: {len(results)} works {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
