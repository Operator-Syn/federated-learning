#!/usr/bin/env python3
"""Compare Chapter 2 Draft citations with the three-matrix work set.

Inputs are local snapshots; this script performs no Google API calls.
  - rrl_doc_raw.json: documents.get(..., includeTabsContent=True) for the RRL doc
  - ../sheets-matrix-2026-11-26/distinct_works.json: the matrix audit result

The Chapter 2 tab is t.d0rfswjmdkw. Its body has narrative paragraphs followed
by a bibliography block. Narrative citations and bibliography entries are
extracted separately because a work can be cited in prose without a reference
entry (and vice versa).

Algorithm
---------
1. Find the requested tab, walk its body, and concatenate each paragraph's
   text runs. Record paragraph index and style.
2. Classify a paragraph as a bibliography entry when it matches
   "Authors. YEAR. “Title.”" and contains a quoted title. The first such
   paragraph marks the bibliography start; everything before it is narrative.
   Headings and empty paragraphs are skipped.
3. Extract narrative citations by scanning for known first-author surnames
   (longest first) with an optional initial, optional "et al."/"and Coauthor",
   and a four-digit year. Resolve each hit to one matrix work:
     a. an explicit initial disambiguates Huang/Li (C./T., Q./X.);
     b. an exact or RRL publication year selects among same-surname works;
     c. otherwise a unique surname match is accepted.
4. Parse bibliography entries (authors, year, quoted title) and match them to
   matrix works by title similarity (>= 0.85), then surname+year.
5. Report distinct counts, citation-instance counts (duplicates), unmatched
   citations, works missing from the bibliography, and both set differences
   against the matrix set. Also report the source-backed subset (22) and the
   shared row subset (21) so the comparison basis is explicit.

Run after analyze_distinct_works.py: python analyze_rrl_ch2.py
"""

from __future__ import annotations

import csv
import difflib
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
MATRIX = HERE.parent / "sheets-matrix-2026-11-26" / "distinct_works.json"
RAW = HERE / "rrl_doc_raw.json"
TAB_ID = "t.d0rfswjmdkw"

# RRL uses the published year for two works whose matrix row carries the
# preprint year. These are the only year overrides needed for resolution.
RRL_YEAR = {
    "li2021_niid": "2022",
    "mu2021": "2023",
    "huang2021": "2021",
    "joshi2022": "2022",
    "wei2023": "2023",
}

INITIAL_MAP = {
    ("q", "li"): "li2021_niid",
    ("x", "li"): "li2021_fedbn",
    ("c", "huang"): "huang2022",
    ("t", "huang"): "huang2021",
}


def find_tab(tabs: list[dict], tab_id: str) -> dict | None:
    """Depth-first search the tab tree for one tab id."""
    for tab in tabs:
        if tab["tabProperties"]["tabId"] == tab_id:
            return tab
        found = find_tab(tab.get("childTabs", []), tab_id)
        if found:
            return found
    return None


def paragraph_text(paragraph: dict) -> str:
    """Concatenate the text runs of one paragraph."""
    return "".join(
        element.get("textRun", {}).get("content", "")
        for element in paragraph.get("elements", [])
    )


def load_paragraphs(tab: dict) -> list[dict]:
    """Return [{index, style, text}] for every body paragraph in the tab."""
    out = []
    for index, element in enumerate(tab["documentTab"]["body"]["content"]):
        if "paragraph" not in element:
            continue
        paragraph = element["paragraph"]
        out.append({
            "index": index,
            "style": paragraph.get("paragraphStyle", {}).get("namedStyleType", ""),
            "text": paragraph_text(paragraph).strip(),
        })
    return out


def first_surname(authors: str) -> str:
    """Return the first author's lower-case surname from a matrix record.

    "Johnson & Ebakivie" -> "johnson"; "C. Huang, Huang & Liu" -> "huang";
    "Ogier du Terrail et al." -> "ogier du terrail".
    """
    first = re.split(r",|&|\band\b", authors.replace(" et al.", ""))[0]
    return re.sub(r"^(?:[A-Z]\.\s*)+", "", first).strip().lower()


def publication_years(work: dict) -> set[str]:
    """Return every year attached to a matrix work, plus its RRL override."""
    years = set(re.findall(r"\d{4}", work["year"]))
    if work["id"] in RRL_YEAR:
        years.add(RRL_YEAR[work["id"]])
    return years


def build_citation_regex(works: list[dict]) -> re.Pattern:
    """Build a surname-first citation regex, longest surname first."""
    surnames = sorted({first_surname(w["authors"]) for w in works}, key=len, reverse=True)
    names = "|".join(re.escape(name) for name in surnames)
    return re.compile(
        r"(?:(?P<initial>[A-Z])\.\s*)?"
        r"\b(?P<surname>" + names + r")\b"
        r"(?:\s+(?:et al\.|and\s+[A-Z][A-Za-zÀ-ÿ'’\-]+|&\s+[A-Z][A-Za-zÀ-ÿ'’\-]+))?"
        r"\s*,?\s*\(?(?P<year>(?:19|20)\d{2})\)?",
        re.IGNORECASE,
    )


def resolve_citation(match: re.Match, works: list[dict]) -> str | None:
    """Resolve one surname/year hit to a matrix work id.

    Explicit initials win; otherwise a candidate whose publication years
    include the cited year wins; a unique surname is the fallback.
    """
    initial = (match.group("initial") or "").lower()
    surname = match.group("surname").lower()
    year = match.group("year")
    if (initial, surname) in INITIAL_MAP:
        return INITIAL_MAP[(initial, surname)]
    candidates = [w for w in works if first_surname(w["authors"]) == surname]
    if len(candidates) == 1:
        return candidates[0]["id"]
    year_matches = [w for w in candidates if year in publication_years(w)]
    if len(year_matches) == 1:
        return year_matches[0]["id"]
    return None


def is_bibliography_entry(text: str) -> bool:
    """True when the paragraph looks like 'Authors. YEAR. “Title.” ...'."""
    return bool(re.match(r"^.+\b(?:19|20)\d{2}\.\s+[“\"]", text))


def parse_bibliography_entry(text: str) -> dict:
    """Split a bibliography paragraph into authors, year and quoted title."""
    match = re.match(
        r"^(?P<authors>.+?)\.?\s+(?P<year>(?:19|20)\d{2})\.\s+"
        r"[“\"](?P<title>.+?)[.”\"]",
        text,
    )
    if not match:
        return {"authors": "", "year": "", "title": "", "raw": text}
    return {
        "authors": match.group("authors").strip(),
        "year": match.group("year"),
        "title": match.group("title").strip(),
        "raw": text,
    }


def normalise(text: str) -> str:
    """Lowercase and strip punctuation for title comparison."""
    text = text.lower().replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def match_entry(entry: dict, works: list[dict]) -> str | None:
    """Match a bibliography entry to a matrix work by title, then surname."""
    if entry["title"]:
        scored = [
            (difflib.SequenceMatcher(None, normalise(entry["title"]), normalise(w["title"])).ratio(), w)
            for w in works
        ]
        score, work = max(scored, key=lambda pair: pair[0])
        if score >= 0.85:
            return work["id"]
    surname = entry["authors"].split(",")[0].strip().lower()
    candidates = [w for w in works if first_surname(w["authors"]) == surname]
    if len(candidates) == 1:
        return candidates[0]["id"]
    year_matches = [w for w in candidates if entry["year"] in publication_years(w)]
    return year_matches[0]["id"] if len(year_matches) == 1 else None


def main() -> None:
    matrix = json.loads(MATRIX.read_text(encoding="utf-8"))
    works = matrix["works"]
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    tab = find_tab(raw["tabs"], TAB_ID)
    if tab is None:
        raise SystemExit(f"tab {TAB_ID} not found")

    paragraphs = load_paragraphs(tab)
    bib_start = next(
        (p["index"] for p in paragraphs if p["style"] != "HEADING_2" and is_bibliography_entry(p["text"])),
        None,
    )
    if bib_start is None:
        raise SystemExit("bibliography start not found")

    narrative = [p for p in paragraphs if p["index"] < bib_start and p["text"]]
    bibliography = [p for p in paragraphs if p["index"] >= bib_start and p["text"]]

    # Narrative citations: one instance per surname-year hit, grouped citations
    # naturally yield several hits because the regex scans repeatedly.
    citation_re = build_citation_regex(works)
    instances = []
    unmatched = []
    for paragraph in narrative:
        for match in citation_re.finditer(paragraph["text"]):
            work_id = resolve_citation(match, works)
            record = {
                "paragraph": paragraph["index"],
                "match": match.group(0),
                "surname": match.group("surname"),
                "initial": match.group("initial") or "",
                "year": match.group("year"),
                "work_id": work_id,
            }
            instances.append(record)
            if work_id is None:
                unmatched.append(record)

    narrative_counts = Counter(item["work_id"] for item in instances if item["work_id"])
    narrative_ids = sorted(narrative_counts)

    # Bibliography entries.
    entries = []
    bib_unmatched = []
    for paragraph in bibliography:
        entry = parse_bibliography_entry(paragraph["text"])
        entry["paragraph"] = paragraph["index"]
        entry["work_id"] = match_entry(entry, works)
        entries.append(entry)
        if entry["work_id"] is None:
            bib_unmatched.append(entry)
    bib_counts = Counter(entry["work_id"] for entry in entries if entry["work_id"])
    bib_ids = sorted(bib_counts)

    matrix_ids = {w["id"] for w in works}
    source_backed = {w["id"] for w in works if not w["prose_only"]}
    row_backed = {w["id"] for w in works if w["n_tabs"] > 0 and not w["prose_only"] and w["id"] != "croston1972"}

    narrative_only = sorted(set(narrative_ids) - set(bib_ids))
    bib_only = sorted(set(bib_ids) - set(narrative_ids))
    matrix_vs_narrative = sorted(matrix_ids - set(narrative_ids))
    matrix_vs_bib = sorted(matrix_ids - set(bib_ids))
    narrative_vs_matrix = sorted(set(narrative_ids) - matrix_ids)
    bib_vs_matrix = sorted(set(bib_ids) - matrix_ids)

    def titles(ids: list[str]) -> list[dict]:
        """Expand ids to title/authors records for the report."""
        by_id = {w["id"]: w for w in works}
        return [
            {"id": work_id, "title": by_id[work_id]["title"], "authors": by_id[work_id]["authors"], "year": by_id[work_id]["year"]}
            for work_id in ids
        ]

    report = {
        "document_id": raw.get("documentId", ""),
        "document_title": raw.get("title", ""),
        "tab_id": TAB_ID,
        "tab_title": tab["tabProperties"]["title"],
        "read_only": True,
        "matrix_basis": {
            "headline_distinct": len(matrix_ids),
            "source_backed_distinct": len(source_backed),
            "shared_row_distinct": len(row_backed),
        },
        "narrative": {
            "distinct_works": len(narrative_ids),
            "citation_instances": len(instances),
            "duplicate_mentions": len(instances) - len(narrative_ids),
            "counts": dict(sorted(narrative_counts.items())),
            "instances": instances,
            "unmatched": unmatched,
        },
        "bibliography": {
            "entries": len(entries),
            "distinct_works": len(bib_ids),
            "duplicates": len(entries) - len(bib_ids),
            "counts": dict(sorted(bib_counts.items())),
            "entries": entries,
            "unmatched": bib_unmatched,
        },
        "internal_rrl": {
            "narrative_only_not_in_bibliography": titles(narrative_only),
            "bibliography_only_not_in_narrative": titles(bib_only),
            "works_in_both": len(set(narrative_ids) & set(bib_ids)),
        },
        "matrix_vs_rrl": {
            "matrix_only_vs_narrative": titles(matrix_vs_narrative),
            "rrl_narrative_only_vs_matrix": titles(narrative_vs_matrix),
            "matrix_only_vs_bibliography": titles(matrix_vs_bib),
            "rrl_bibliography_only_vs_matrix": titles(bib_vs_matrix),
        },
        "matrix_only_if_source_backed_22": {
            "vs_narrative": titles(sorted(source_backed - set(narrative_ids))),
            "vs_bibliography": titles(sorted(source_backed - set(bib_ids))),
            "rrl_only_vs_narrative": titles(sorted(set(narrative_ids) - source_backed)),
            "rrl_only_vs_bibliography": titles(sorted(set(bib_ids) - source_backed)),
        },
    }
    (HERE / "rrl_ch2_comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    with (HERE / "rrl_narrative_citations.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["paragraph", "match", "surname", "initial", "year", "work_id"])
        for item in instances:
            writer.writerow([item["paragraph"], item["match"], item["surname"], item["initial"], item["year"], item["work_id"] or "UNMATCHED"])

    with (HERE / "rrl_bibliography.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["paragraph", "authors", "year", "title", "work_id"])
        for entry in entries:
            writer.writerow([entry["paragraph"], entry["authors"], entry["year"], entry["title"], entry["work_id"] or "UNMATCHED"])

    print("Matrix basis:", report["matrix_basis"])
    print(f"Narrative: {len(narrative_ids)} distinct works, {len(instances)} citation instances "
          f"({len(instances) - len(narrative_ids)} duplicate mentions)")
    print(f"Bibliography: {len(entries)} entries, {len(bib_ids)} distinct works, "
          f"{len(entries) - len(bib_ids)} duplicates")
    print("Narrative-only (cited but no bibliography entry):", narrative_only)
    print("Bibliography-only (entry but no narrative citation):", bib_only)
    print("Matrix-only vs narrative:", matrix_vs_narrative)
    print("Matrix-only vs bibliography:", matrix_vs_bib)
    print("RRL-only vs matrix:", sorted(set(narrative_vs_matrix) | set(bib_vs_matrix)))
    print("Unmatched narrative:", unmatched)
    print("Unmatched bibliography:", [e["title"][:60] for e in bib_unmatched])


if __name__ == "__main__":
    main()
