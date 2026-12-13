"""Record the citation relations among the works the review relies on.

This is the log PRISMA-S item 5 asks for. The works in the review were reached by reading and by
following the citation record, and until now that claim was a sentence. This resolves each included
DOI in OpenAlex, reads the reference list it holds, and records which of the other included works
each one cites, so a reader can see the snowball structure the chapter rests on.

It does not claim to record the order the papers were read: that is not recoverable, and inventing
it would be the same fault as inventing a search. It records the relation, which is what can be
checked, and marks each work as one that cites another included work, one cited by another, or
neither.

Run from the repository root (needs the network, and optionally OPENALEX_API_KEY):

    uv run python scripts/literature_snowball.py

Writes ``docs/literature/method/07-snowballing.csv``.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
METHOD = REPO_ROOT / "docs" / "literature" / "method"
INCLUDED = METHOD / "04-included.csv"
OUTPUT = METHOD / "07-snowballing.csv"
TIMEOUT = 45

FIELDS = [
    "n",
    "first_author",
    "year",
    "title",
    "doi",
    "openalex_id",
    "cites_in_set",
    "cited_by_in_set",
    "role",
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


def get_json(url: str) -> dict | None:
    """Return the JSON body, or None on 404."""
    headers = {"User-Agent": "fl-thesis-snowball/1"}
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


def main() -> int:
    """Read every included work's reference list and record the edges between them."""
    if not INCLUDED.is_file():
        print(f"{INCLUDED.name} is missing", file=sys.stderr)
        return 1
    with INCLUDED.open(newline="", encoding="utf-8") as handle:
        works = list(csv.DictReader(handle))

    resolved: dict[str, dict] = {}
    for row in works:
        doi = (row["doi"] or "").strip()
        if not doi:
            resolved[row["n"]] = {"id": "", "refs": [], "note": "no DOI, so no reference list"}
            continue
        payload = get_json(
            f"https://api.openalex.org/works/https://doi.org/{urllib.parse.quote(doi)}"
            "?select=id,doi,referenced_works"
        )
        if payload is None:
            resolved[row["n"]] = {"id": "", "refs": [], "note": "the DOI does not resolve"}
        else:
            resolved[row["n"]] = {
                "id": payload.get("id", ""),
                "refs": payload.get("referenced_works") or [],
                "note": "",
            }
        time.sleep(0.12)

    by_id = {entry["id"]: number for number, entry in resolved.items() if entry["id"]}
    rows = []
    for row in works:
        number = row["n"]
        entry = resolved[number]
        cites = sorted(
            {by_id[ref] for ref in entry["refs"] if ref in by_id and by_id[ref] != number},
            key=int,
        )
        cited_by = sorted(
            {
                other
                for other, other_entry in resolved.items()
                if entry["id"] and entry["id"] in other_entry["refs"]
            }
            - {number},
            key=int,
        )
        if cites and cited_by:
            role = "both"
        elif cites:
            role = "cites another included work"
        elif cited_by:
            role = "cited by another included work"
        else:
            role = "no relation inside the set"
        rows.append(
            {
                "n": number,
                "first_author": row["first_author"],
                "year": row["year"],
                "title": row["title"],
                "doi": row["doi"],
                "openalex_id": entry["id"].rsplit("/", 1)[-1] if entry["id"] else "",
                "cites_in_set": ";".join(cites),
                "cited_by_in_set": ";".join(cited_by),
                "role": role,
                "note": entry["note"],
            }
        )

    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    counts: dict[str, int] = {}
    for row in rows:
        counts[row["role"]] = counts.get(row["role"], 0) + 1
    edges = sum(len(row["cites_in_set"].split(";")) for row in rows if row["cites_in_set"])
    print(
        f"{OUTPUT.relative_to(REPO_ROOT)}: {len(rows)} works, {edges} citation edges inside the set"
    )
    for role, count in sorted(counts.items(), key=lambda item: -item[1]):
        print(f"  {role:<32} {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
