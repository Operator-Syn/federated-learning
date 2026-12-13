#!/usr/bin/env python3
"""Read-only citation and bibliography audit of one Google Docs tab.

Input is the verbatim ``documents.get(includeTabsContent=True)`` response saved
by ``fetch_doc.py``. No API call and no write happens here; the report is the
only output.

The tab is authored in author-date Chicago. A live Zotero field shows up in the
Docs API as a text run whose ``textStyle.link.url`` is
``https://www.zotero.org/google-docs/?<fieldId>``. Citation fields and the
bibliography field are separate ids, so a paragraph's link is what tells a live
Zotero object from static typed text.

Algorithm
---------
1. Locate the requested tab in the tab tree and flatten its body into
   paragraphs, each with its text plus a character-offset -> link map built by
   concatenating the runs in order.
2. Read the bibliography block as the maximal run of paragraphs shaped like
   ``Authors. YEAR. "Title." Venue``. Each entry records whether any of its
   characters carry a Zotero link (live) or none do (static).
3. Everything before the block that is neither a heading nor blank is thematic
   prose. Scan it twice for citations:
     a. parenthetical groups ``(... YYYY ...)``, split on ``;``, each item
        parsed as ``[Initial. ]Surname[ et al.| and Coauthor][,] YYYY``;
     b. narrative ``Surname[ et al.] (YYYY)``.
   A parenthetical that is only a year is the tail of a narrative citation and
   is skipped, so each citation is counted once.
4. Resolve each citation to a bibliography entry by (surname, year), using the
   explicit initial when two entries share a surname. Unresolved citations are
   kept as prose-only works.
5. Count instances per work, list set differences in both directions, detect
   duplicate titles inside the bibliography, and scan the other tabs for the
   same titles outside a Zotero field (a static duplicate of the live list).
6. Write the evidence JSON beside the snapshot and print the counts.

Usage: python analyze_citations_bib.py [live_doc_full.json] [--tab TAB_ID]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ZOTERO_LINK = re.compile(r"^https://www\.zotero\.org/google-docs/\?(?P<field>[^&/]+)$")

# A citation item inside a parenthetical: optional initial, surname, optional
# "et al."/"and Coauthor", optional comma, four-digit year. The surname part is
# filled in by ``surname_pattern`` so multi-token names ("Ogier du Terrail")
# match whole.
PAREN = re.compile(r"\(([^()]*?(?:19|20)\d{2}[^()]*?)\)")
ITEM_TEMPLATE = (
    r"^(?:(?P<initial>[A-Z])\.\s*)?"
    r"(?P<surname>{surnames})"
    r"(?:\s+(?:et al\.|and\s+[A-Z][A-Za-zÀ-ÿ’'\-]+|&\s+[A-Z][A-Za-zÀ-ÿ’'\-]+))?"
    r"\s*,?\s*(?P<year>(?:19|20)\d{2})$"
)
# Narrative form: "Surname et al. (YYYY)".
NARRATIVE_TEMPLATE = (
    r"(?:(?P<initial>[A-Z])\.\s+)?"
    r"(?P<surname>{surnames})"
    r"(?:\s+et al\.)?\s*\((?P<year>(?:19|20)\d{2})\)"
)
GENERIC_SURNAME = r"[A-Z][A-Za-zÀ-ÿ’'\-]+(?:\s+[a-z][A-Za-zÀ-ÿ’'\-]+)*"
# "Authors. YEAR. “Title.”" — the shape of one bibliography entry.
ENTRY = re.compile(r"^(?P<authors>.+?)\.?\s+(?P<year>(?:19|20)\d{2})\.\s+[“\"](?P<title>.+?)[.”\"]")


def find_tab(tabs: list[dict], tab_id: str) -> dict | None:
    """Depth-first search the tab tree for one tab id."""
    for tab in tabs:
        if tab["tabProperties"]["tabId"] == tab_id:
            return tab
        found = find_tab(tab.get("childTabs", []), tab_id)
        if found:
            return found
    return None


def paragraphs_of(tab: dict) -> list[dict]:
    """Return every body paragraph with text and its character->link map.

    ``link_at[i]`` is the Zotero field id (or None) covering character ``i`` of
    ``text``, so a citation match maps back to the field it belongs to.
    """
    out = []
    for index, element in enumerate(tab["documentTab"]["body"]["content"]):
        paragraph = element.get("paragraph")
        if paragraph is None:
            continue
        text = ""
        link_at: list[str | None] = []
        for run in paragraph.get("elements", []):
            content = run.get("textRun", {}).get("content", "")
            url = run.get("textRun", {}).get("textStyle", {}).get("link", {}).get("url", "")
            match = ZOTERO_LINK.match(url)
            field = match.group("field") if match else None
            text += content
            link_at.extend([field] * len(content))
        out.append(
            {
                "index": index,
                "style": paragraph.get("paragraphStyle", {}).get("namedStyleType", ""),
                "text": text,
                "link_at": link_at,
            }
        )
    return out


def is_entry(text: str) -> bool:
    """True when the paragraph parses as one author-date bibliography entry."""
    return bool(ENTRY.match(text.strip()))


def parse_entry(text: str) -> dict:
    """Split one bibliography entry into authors, year, title and raw text."""
    match = ENTRY.match(text.strip())
    if not match:
        return {"authors": "", "year": "", "title": "", "raw": text.strip()}
    return {
        "authors": match.group("authors").strip(),
        "year": match.group("year"),
        "title": match.group("title").strip(),
        "raw": text.strip(),
    }


def first_surname(authors: str) -> str:
    """Return the first author's surname from an entry's author list.

    ``Ogier du Terrail, Jean, …`` -> ``Ogier du Terrail``;
    ``Johnson, Laquanda Leaven, and …`` -> ``Johnson``.
    """
    head = re.split(r",|&|\band\b", authors.replace(" et al.", ""))[0]
    return re.sub(r"^(?:[A-Z]\.\s*)+", "", head).strip()


def given_initial(authors: str) -> str:
    """Return the first author's given-name initial, lower-case.

    Chicago inverts only the first author, so ``Huang, Tiansheng, Weiwei …``
    yields ``t`` and ``Li, Qinbin, …`` yields ``q``. That initial — not the
    surname's — is what a citation writes as ``T. Huang`` / ``Q. Li``.
    """
    parts = [part.strip() for part in authors.split(",")]
    if len(parts) < 2:
        return ""
    return parts[1][:1].lower()


def normalise(text: str) -> str:
    """Fold a title to lower-case alphanumerics for duplicate comparison."""
    text = text.lower().replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def field_of(paragraph: dict, start: int) -> str | None:
    """Return the Zotero field id covering character ``start``."""
    link_at = paragraph["link_at"]
    return link_at[start] if 0 <= start < len(link_at) else None


def extract_citations(paragraph: dict, item_re: re.Pattern, narrative_re: re.Pattern) -> list[dict]:
    """Return every citation instance in one prose paragraph.

    Parenthetical items are scanned first; a parenthetical holding only a year
    is skipped because it is the bracket of a narrative citation, which the
    narrative pass already records. Overlaps are avoided by recording the
    character span of each instance and dropping exact repeats.
    """
    text = paragraph["text"]
    found: list[dict] = []
    spans: set[tuple[int, int]] = set()

    for group in PAREN.finditer(text):
        content = group.group(1).strip()
        if re.fullmatch(r"(?:19|20)\d{2}", content):
            continue
        offset = group.start(1)
        cursor = 0
        for part in content.split(";"):
            item = part.strip()
            item_start = offset + cursor + (len(part) - len(part.lstrip()))
            cursor += len(part) + 1
            match = item_re.match(item)
            if not match:
                continue
            key = (item_start, item_start + len(item))
            if key in spans:
                continue
            spans.add(key)
            found.append(
                {
                    "form": "parenthetical",
                    "label": item,
                    "surname": match.group("surname"),
                    "initial": match.group("initial") or "",
                    "year": match.group("year"),
                    "start": item_start,
                }
            )

    for match in narrative_re.finditer(text):
        key = (match.start(), match.end())
        if key in spans:
            continue
        spans.add(key)
        found.append(
            {
                "form": "narrative",
                "label": match.group(0),
                "surname": match.group("surname"),
                "initial": match.group("initial") or "",
                "year": match.group("year"),
                "start": match.start(),
            }
        )

    for item in found:
        item["field_id"] = field_of(paragraph, item["start"])
    return found


def resolve(item: dict, by_surname: dict[str, list[dict]]) -> dict | None:
    """Resolve one citation to a bibliography entry by surname and year.

    An explicit initial narrows same-surname candidates by their given-name
    initial; the cited year then selects among the remainder. A citation that
    matches no entry stays unresolved and is reported as a prose-only work.
    """
    candidates = by_surname.get(item["surname"].lower(), [])
    if not candidates:
        return None
    year_matches = [entry for entry in candidates if entry["year"] == item["year"]]
    if item["initial"]:
        initial = item["initial"].lower()
        year_matches = [
            entry for entry in year_matches if given_initial(entry["authors"]) == initial
        ]
    return year_matches[0] if year_matches else None


def scan_other_tabs(document: dict, tab_id: str, titles: list[str]) -> dict:
    """Look for this bibliography rendered outside a Zotero field elsewhere.

    A static duplicate is a run of bibliography-shaped paragraphs whose text
    matches known titles and carries no Zotero link. Notes that merely mention
    a title are not duplicates, so only entry-shaped paragraphs are counted.
    Every tab is reported, so an empty ``static_duplicate_lists`` is positive
    evidence that no second copy of the list exists.
    """

    def walk(tabs: list[dict]):
        for tab in tabs:
            yield tab
            yield from walk(tab.get("childTabs", []))

    known = {normalise(title): title for title in titles if title}
    tabs_report = []
    for tab in walk(document["tabs"]):
        tab_id_here = tab["tabProperties"]["tabId"]
        if tab_id_here == tab_id:
            continue
        static_matches = []
        live_matches = []
        for paragraph in paragraphs_of(tab):
            if not is_entry(paragraph["text"]):
                continue
            entry_titles = {
                known[normalised]
                for normalised in known
                if normalised and normalised in normalise(paragraph["text"])
            }
            if not entry_titles:
                continue
            fields = sorted({field for field in paragraph["link_at"] if field})
            record = {
                "paragraph": paragraph["index"],
                "titles": sorted(entry_titles),
                "zotero_field_ids": fields,
            }
            (live_matches if fields else static_matches).append(record)
        if static_matches or live_matches:
            tabs_report.append(
                {
                    "tab_id": tab_id_here,
                    "tab_title": tab["tabProperties"]["title"],
                    "static_entry_paragraphs": static_matches,
                    "live_entry_paragraphs": live_matches,
                }
            )
    return {
        "known_titles": len(known),
        "tabs": tabs_report,
        "static_duplicate_lists": [
            tab
            for tab in tabs_report
            if len(tab["static_entry_paragraphs"]) + len(tab["live_entry_paragraphs"]) >= 2
            and tab["static_entry_paragraphs"]
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", nargs="?", default=str(HERE / "live_doc_full.json"))
    parser.add_argument("--tab", default="t.d0rfswjmdkw")
    parser.add_argument("--out", default=str(HERE / "citation_bib_audit.json"))
    args = parser.parse_args()

    raw_path = Path(args.raw)
    document = json.loads(raw_path.read_text(encoding="utf-8"))
    tab = find_tab(document["tabs"], args.tab)
    if tab is None:
        raise SystemExit(f"tab {args.tab} not found")

    paragraphs = paragraphs_of(tab)

    # 2. Bibliography block: first bibliography-shaped paragraph starts it, the
    # block ends at the first paragraph that is not one.
    start = next(
        (i for i, p in enumerate(paragraphs) if p["style"] != "HEADING_2" and is_entry(p["text"])),
        None,
    )
    if start is None:
        raise SystemExit("bibliography block not found")
    end = start
    while end < len(paragraphs) and is_entry(paragraphs[end]["text"]):
        end += 1

    entries = []
    for paragraph in paragraphs[start:end]:
        item = parse_entry(paragraph["text"])
        fields = sorted({field for field in paragraph["link_at"] if field})
        item.update(
            {
                "paragraph": paragraph["index"],
                "live": bool(fields),
                "zotero_field_ids": fields,
                "first_author_surname": first_surname(item["authors"]),
            }
        )
        entries.append(item)

    # 3. Prose: everything before the block, minus headings and blanks.
    prose = [
        p for p in paragraphs[:start] if p["text"].strip() and not p["style"].startswith("HEADING")
    ]

    by_surname: dict[str, list[dict]] = defaultdict(list)
    for entry in entries:
        by_surname[entry["first_author_surname"].lower()].append(entry)

    # Multi-token surnames are matched whole by alternating the bibliography's
    # own surnames longest-first, with a generic single-token fallback so a
    # citation of an unlisted work is still found and reported.
    known = sorted({entry["first_author_surname"] for entry in entries}, key=len, reverse=True)
    surnames = "|".join(re.escape(name) for name in known) + "|" + GENERIC_SURNAME
    item_re = re.compile(ITEM_TEMPLATE.replace("{surnames}", surnames))
    narrative_re = re.compile(NARRATIVE_TEMPLATE.replace("{surnames}", surnames))

    instances = []
    for paragraph in prose:
        for item in extract_citations(paragraph, item_re, narrative_re):
            entry = resolve(item, by_surname)
            instances.append(
                {
                    "paragraph": paragraph["index"],
                    "form": item["form"],
                    "label": item["label"],
                    "surname": item["surname"],
                    "year": item["year"],
                    "title": entry["title"] if entry else None,
                    "bibliography_paragraph": entry["paragraph"] if entry else None,
                    "zotero_field_id": item["field_id"],
                }
            )

    # Group by the resolved bibliography entry, so two spellings of the same
    # work ("Huang et al. (2021)" and "T. Huang et al. 2021") stay one work.
    grouped: dict[str, list[dict]] = defaultdict(list)
    for instance in instances:
        key = (
            f"bib:{instance['bibliography_paragraph']}"
            if instance["bibliography_paragraph"] is not None
            else f"prose:{instance['surname']} {instance['year']}"
        )
        grouped[key].append(instance)

    works = []
    for hits in sorted(grouped.values(), key=lambda group: group[0]["label"].lower()):
        first = hits[0]
        works.append(
            {
                "work": f"{first['surname']} {first['year']}",
                "title": first["title"],
                "in_bibliography": first["bibliography_paragraph"] is not None,
                "bibliography_paragraph": first["bibliography_paragraph"],
                "instances": len(hits),
                "paragraphs": sorted({hit["paragraph"] for hit in hits}),
                "live_instances": sum(1 for hit in hits if hit["zotero_field_id"]),
                "labels": [hit["label"] for hit in hits],
            }
        )

    prose_only = [work for work in works if not work["in_bibliography"]]
    cited_paragraphs = {
        work["bibliography_paragraph"]
        for work in works
        if work["bibliography_paragraph"] is not None
    }
    bib_only = [
        {
            "paragraph": entry["paragraph"],
            "title": entry["title"],
            "authors": entry["authors"],
            "year": entry["year"],
        }
        for entry in entries
        if entry["paragraph"] not in cited_paragraphs
    ]

    title_counts = Counter(normalise(entry["title"]) for entry in entries)
    duplicate_titles = {title: count for title, count in title_counts.items() if count > 1}

    live_citation_fields = sorted(
        {instance["zotero_field_id"] for instance in instances if instance["zotero_field_id"]}
    )
    bibliography_fields = sorted(
        {field for entry in entries for field in entry["zotero_field_ids"]}
    )

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "read_only": True,
        "source": {
            "document_id": document.get("documentId", ""),
            "document_title": document.get("title", ""),
            "revision_id": document.get("revisionId", ""),
            "tab_id": args.tab,
            "tab_title": tab["tabProperties"]["title"],
            "snapshot": str(raw_path),
            "fetched_via": "documents.get(includeTabsContent=True), school account",
        },
        "prose": {
            "distinct_works": len(works),
            "citation_instances": len(instances),
            "duplicate_mentions": len(instances) - len(works),
            "live_instances": sum(1 for i in instances if i["zotero_field_id"]),
            "static_instances": sum(1 for i in instances if not i["zotero_field_id"]),
            "works": works,
            "instances": instances,
        },
        "bibliography": {
            "entries": len(entries),
            "live_entries": sum(1 for entry in entries if entry["live"]),
            "static_entries": sum(1 for entry in entries if not entry["live"]),
            "distinct_titles": len(title_counts),
            "duplicate_entries": sum(count - 1 for count in duplicate_titles.values()),
            "duplicate_titles": duplicate_titles,
            "field_ids": bibliography_fields,
            "entries_detail": entries,
        },
        "live_field_inventory": {
            "citation_field_ids": live_citation_fields,
            "bibliography_field_ids": bibliography_fields,
            "distinct_citation_fields": len(live_citation_fields),
        },
        "set_differences": {
            "prose_not_in_bibliography": prose_only,
            "bibliography_not_in_prose": bib_only,
            "in_both": len(works) - len(prose_only),
        },
        "static_duplicate_scan": scan_other_tabs(
            document, args.tab, [entry["title"] for entry in entries]
        ),
    }

    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"tab: {report['source']['tab_title']} ({args.tab})")
    print(
        f"prose: {len(works)} distinct works, {len(instances)} instances "
        f"({report['prose']['live_instances']} live fields, "
        f"{report['prose']['static_instances']} static)"
    )
    print(
        f"bibliography: {len(entries)} entries, "
        f"{report['bibliography']['live_entries']} live, "
        f"{report['bibliography']['static_entries']} static, "
        f"{len(title_counts)} distinct titles, "
        f"{report['bibliography']['duplicate_entries']} duplicates"
    )
    print(f"prose-only: {[(w['work'], w['instances']) for w in prose_only]}")
    print(f"bibliography-only: {[w['title'][:50] for w in bib_only]}")
    print(f"static-duplicate scan: {report['static_duplicate_scan']['tabs']}")
    print(f"evidence -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
