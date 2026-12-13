"""Record where each held PDF came from.

The library is not a pile of paper that was already on a shelf: every file was searched for, found
and downloaded. This reads each PDF's opening pages and its DOI, works out whether it came from IEEE
Xplore, arXiv, Elsevier, a government site or an institutional repository, and writes that down.

The evidence column carries what decided the call, so a reader can disagree with one row without
having to trust the script.

Run from the repository root:

    uv run python scripts/library_provenance.py

Writes ``docs/literature/method/09-library-provenance.csv``.
"""

from __future__ import annotations

import csv
import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
METHOD = REPO_ROOT / "docs" / "literature" / "method"
OUTPUT = METHOD / "09-library-provenance.csv"
FIELDS = ["file", "category", "publisher", "doi", "evidence"]

# DOI prefixes that name a publisher outright. Checked before the text heuristics, because a
# publisher's name in the header is sometimes only a logo the text extractor drops.
PREFIXES = {
    "10.1109": "IEEE",
    "10.1145": "ACM",
    "10.1016": "Elsevier",
    "10.1007": "Springer",
    "10.1186": "Springer",
    "10.1007/978": "Springer",
    "10.48550": "arXiv",
    "10.3390": "MDPI",
    "10.1111": "Wiley",
    "10.1002": "Wiley",
    "10.1080": "Taylor & Francis",
    "10.1177": "SAGE",
    "10.1371": "PLOS",
    "10.3389": "Frontiers",
    "10.1038": "Nature",
    "10.1039": "Royal Society of Chemistry",
    "10.1093": "Oxford University Press",
    "10.1088": "IOP Publishing",
    "10.1155": "Hindawi",
    "10.5281": "Zenodo",
    "10.1146": "Annual Reviews",
    "10.47852": "Bon View Publishing",
    "10.3402": "Taylor & Francis",
    "10.2196": "JMIR Publications",
    "10.1101": "medRxiv",
    "10.7717": "PeerJ",
    "10.1136": "BMJ",
    "10.5815": "MECS Press",
    "10.1515": "De Gruyter",
    "10.18280": "IIETA",
    "10.1126": "AAAS (Science)",
    "10.1057": "Palgrave Macmillan",
    "10.47760": "IJCSMC",
}

# Text signals, in the order they are trusted. The first hit wins.
SIGNALS: list[tuple[str, tuple[str, ...]]] = [
    # first, because a file that is not a paper at all often cites publishers inside it
    ("Course material, not a source", ("csc198", "topic brief")),
    ("arXiv", ("arxiv:", "arxiv.org", "arxiv e-print")),
    ("IEEE", ("ieeexplore", "institute of electrical and electronics engineers", "ieee xplore")),
    ("ACM", ("association for computing machinery", "acm digital library", "acm isbn")),
    ("Elsevier", ("sciencedirect", "elsevier", "procedia")),
    ("Springer", ("springer nature", "springer-verlag", "springer international")),
    ("MDPI", ("mdpi", "multidisciplinary digital publishing institute")),
    ("Wiley", ("wiley", "john wiley & sons", "wiley-vch")),
    ("Taylor & Francis", ("taylor & francis", "routledge")),
    ("SAGE", ("sage publications", "sagepub")),
    ("PLOS", ("plos one", "public library of science", "plos.org")),
    ("Frontiers", ("frontiers media", "frontiersin.org")),
    ("Elsevier", ("science direct",)),
    ("World Health Organization", ("world health organization", "who.int")),
    ("Philippine Statistics Authority", ("philippine statistics authority", "psa.gov.ph")),
    ("Philippine Information Agency", ("philippine information agency", "pia.gov.ph")),
    ("Official Gazette", ("officialgazette.gov.ph", "official gazette")),
    (
        "Philippine Institute for Development Studies",
        ("pids.gov.ph", "philippine institute for development studies"),
    ),
    ("NBER", ("national bureau of economic research", "nber.org")),
    (
        "University repository",
        ("dspace", "repository", "universitet", "universität", "universidade"),
    ),
    ("Monash University working paper", ("monash university", "business and economic statistics")),
    ("University repository", ("escholarship",)),
    ("Philippine Health Insurance Corporation", ("philhealth",)),
    ("Philippine government", ("congress of the philippines", "republic act no")),
    ("UIJRT", ("united international journal for research",)),
    ("IJASEIT", ("insightsociety", "2088-5334", "advanced science, engineering and information")),
    ("JSTOR", ("jstor", "operational research quarterly")),
]


def first_page(path: Path, pages: int = 2) -> str:
    """Return the text of the opening pages, lowercased; '' when extraction fails."""
    try:
        done = subprocess.run(
            ["pdftotext", "-f", "1", "-l", str(pages), "-layout", str(path), "-"],
            capture_output=True,
            check=False,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return done.stdout.decode("utf-8", "ignore").lower()


def doi_in(text: str) -> str:
    """Return the first DOI the page text carries, or ''."""
    match = re.search(r"\b(10\.\d{4,9}/[^\s\"<>,;]+)", text)
    if not match:
        return ""
    return match.group(1).rstrip(").,;:")


def classify(text: str, doi: str) -> tuple[str, str]:
    """Return the publisher and the evidence that decided it."""
    for prefix, name in sorted(PREFIXES.items(), key=lambda item: -len(item[0])):
        if doi.startswith(prefix):
            return name, f"DOI prefix {prefix}"
    for name, needles in SIGNALS:
        for needle in needles:
            if needle in text:
                return name, f"page text: {needle!r}"
    if doi:
        return "Other, DOI registered", f"DOI {doi} with no recognised prefix"
    return "Unidentified", "no DOI and no publisher signal in the first two pages"


def main() -> int:
    """Walk the library, classify each PDF, and write the provenance log."""
    pdfs = sorted(
        p
        for p in (REPO_ROOT / "docs").rglob("*.pdf")
        if p.parent.name in {"pdf", "reference"} and "method" not in p.parts
    )
    rows = []
    for path in pdfs:
        text = first_page(path)
        doi = doi_in(text)
        # a file that is not a paper at all can cite publishers inside it, so its own name decides
        if "csc198" in path.name.lower() or "topic brief" in path.name.lower():
            publisher, evidence = "Course material, not a source", "filename"
        else:
            publisher, evidence = classify(text, doi)
        if publisher == "Unidentified":
            # a web-printed page opens with navigation, so look further before giving up
            deeper = first_page(path, pages=6)
            if deeper:
                doi = doi or doi_in(deeper)
                publisher, evidence = classify(deeper, doi)
        rows.append(
            {
                "file": path.name,
                "category": path.parent.parent.name,
                "publisher": publisher,
                "doi": doi,
                "evidence": evidence,
            }
        )

    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    tally: dict[str, int] = {}
    for row in rows:
        tally[row["publisher"]] = tally.get(row["publisher"], 0) + 1
    print(f"{OUTPUT.relative_to(REPO_ROOT)}: {len(rows)} PDFs")
    for name, count in sorted(tally.items(), key=lambda item: (-item[1], item[0])):
        print(f"  {name:<42} {count:>4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
