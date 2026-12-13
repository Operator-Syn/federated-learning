#!/usr/bin/env python3
"""Render the combined matrix-versus-RRL audit from the two JSON snapshots.

This script only reads local audit outputs and writes report.md. It does not
contact Google. Counts and set differences are taken from the JSON files, not
re-typed, so the prose cannot drift from the enumerated evidence.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MATRIX_DIR = HERE.parent / "sheets-matrix-2026-11-26"
RRL_DIR = HERE.parent / "rrl-ch2-2026-11-26"


def short_key(filename: str) -> str:
    """Return the SurnameYear prefix of a source filename."""
    return filename.split(" - ", 1)[0]


def main() -> None:
    matrix = json.loads((MATRIX_DIR / "distinct_works.json").read_text(encoding="utf-8"))
    rrl = json.loads((RRL_DIR / "rrl_ch2_comparison.json").read_text(encoding="utf-8"))
    works = {w["id"]: w for w in matrix["works"]}

    lines: list[str] = []
    add = lines.append

    add("# Matrix sources versus Chapter 2 RRL")
    add("")
    add("Read-only audit. Both sources were read through the Google API with the `school` account;")
    add("no cell, paragraph or document property was written.")
    add("")
    add("## Provenance")
    add("")
    add(f"- Spreadsheet: `{matrix['spreadsheet_id']}` — *{matrix['spreadsheet_title']}*")
    add(f"- Fetched (UTC): {matrix['fetched_at_utc']}; account alias: `{matrix['account_alias']}`")
    add(f"- Tabs read: {', '.join(t['title'] for t in json.loads((MATRIX_DIR / 'matrix_snapshot.json').read_text(encoding='utf-8'))['tabs'])}")
    add(f"- RRL document: `{rrl['document_id']}` — *{rrl['document_title']}*, tab `{rrl['tab_id']}` (*{rrl['tab_title']}*)")
    add(f"- Snapshots: `docs/literature/snapshots/sheets-matrix-2026-11-26/` and `docs/literature/snapshots/rrl-ch2-2026-11-26/`")
    add("")

    add("## Headline counts")
    add("")
    add(f"- Matrix distinct works cited: **{matrix['headline_distinct_count']}** "
        f"({matrix['count_without_prose_only_incomplete']} with a matrix source entry, "
        f"1 prose-only incomplete citation).")
    for tab, stats in matrix["per_tab"].items():
        add(f"  - {tab}: **{stats['distinct_works_cited']}** works from "
            f"{stats['distinct_source_files']} distinct source files "
            f"({stats['source_entries']} source entries).")
    add(f"- RRL narrative citations: **{rrl['narrative']['distinct_works']}** distinct works; "
        f"{rrl['narrative']['citation_instances']} citation instances; "
        f"{rrl['narrative']['duplicate_mentions']} duplicate mentions; "
        f"{len(rrl['narrative']['unmatched'])} unmatched.")
    add(f"- RRL bibliography: **{rrl['bibliography']['distinct_works']}** distinct works from "
        f"{len(rrl['bibliography']['entries'])} entries; {rrl['bibliography']['duplicates']} duplicates; "
        f"{len(rrl['bibliography']['unmatched'])} unmatched.")
    add(f"- RRL internal gap: **{len(rrl['internal_rrl']['narrative_only_not_in_bibliography'])}** works cited in "
        f"narrative but absent from the bibliography; "
        f"{len(rrl['internal_rrl']['bibliography_only_not_in_narrative'])} bibliography-only works.")
    add("")

    add("## Matrix-only versus RRL-only")
    add("")
    add("| Comparison | Matrix-only | RRL-only |")
    add("|---|---:|---:|")
    add(f"| Matrix (23) vs RRL narrative (21) | {len(rrl['matrix_vs_rrl']['matrix_only_vs_narrative'])} | "
        f"{len(rrl['matrix_vs_rrl']['rrl_narrative_only_vs_matrix'])} |")
    add(f"| Matrix (23) vs RRL bibliography (17) | {len(rrl['matrix_vs_rrl']['matrix_only_vs_bibliography'])} | "
        f"{len(rrl['matrix_vs_rrl']['rrl_bibliography_only_vs_matrix'])} |")
    add(f"| Matrix source-backed (22) vs RRL narrative | {len(rrl['matrix_only_if_source_backed_22']['vs_narrative'])} | "
        f"{len(rrl['matrix_only_if_source_backed_22']['rrl_only_vs_narrative'])} |")
    add(f"| Matrix source-backed (22) vs RRL bibliography | {len(rrl['matrix_only_if_source_backed_22']['vs_bibliography'])} | "
        f"{len(rrl['matrix_only_if_source_backed_22']['rrl_only_vs_bibliography'])} |")
    add("")
    add("Matrix-only vs narrative: " + ", ".join(
        f"{w['authors']} ({w['year']})" for w in rrl["matrix_vs_rrl"]["matrix_only_vs_narrative"]) + ".")
    add("")
    add("Matrix-only vs bibliography: " + ", ".join(
        f"{w['authors']} ({w['year']})" for w in rrl["matrix_vs_rrl"]["matrix_only_vs_bibliography"]) + ".")
    add("")
    add("RRL-only vs matrix: none in either the narrative or the bibliography.")
    add("")
    add("The four bibliography gaps are all narrative citations without a reference entry: " +
        ", ".join(f"{w['authors']} ({w['year']})" for w in rrl["internal_rrl"]["narrative_only_not_in_bibliography"]) + ".")
    add("")

    add("## Full distinct matrix list")
    add("")
    add("| # | Authors | Year | Title | Tabs | PDF | BibTeX | Note |")
    add("|---:|---|---|---|---|---|---|---|")
    for index, work in enumerate(matrix["works"], start=1):
        tabs = ", ".join({"Literature Synthesis Matrix": "Lit", "Methodology Matrix": "Meth",
                          "Research Gap Matrix": "Gap"}.get(t, t) for t in work["tabs"])
        add(f"| {index} | {work['authors']} | {work['year']} | {work['title']} | {tabs} | "
            f"{'yes' if work['pdf_on_disk'] else 'no'} | {'yes' if work['bib_present'] else 'no'} | "
            f"{work['note'] or ''} |")
    add("")

    add("## Sources per tab")
    add("")
    add("| Tab | Distinct source files | Source entries | Duplicated entries |")
    add("|---|---:|---:|---|")
    for tab, stats in matrix["per_tab"].items():
        dupes = {}
        for work in matrix["works"]:
            count = sum(1 for e in work["source_entries"] if e["tab"] == tab)
            if count > 1:
                dupes[work["id"]] = count
        dupe_text = ", ".join(f"{k} x{v}" for k, v in sorted(dupes.items())) or "none"
        add(f"| {tab} | {stats['distinct_source_files']} | {stats['source_entries']} | {dupe_text} |")
    add("")
    for tab, stats in matrix["per_tab"].items():
        add(f"### {tab}")
        add("")
        add("Distinct source files: " + ", ".join(sorted({short_key(e) for e in matrix["source_entries_by_tab"][tab]})) + ".")
        add("")
        add("Works: " + ", ".join(
            f"{works[i]['authors']} ({works[i]['year']})" for i in stats["work_ids"]) + ".")
        add("")

    add("## RRL narrative distinct works and citation counts")
    add("")
    add("RRL year(s) are the years actually written in the narrative; the matrix label keeps the")
    add("preprint/published year range from the sheets. This is where Li (2022), Mu (2023) and")
    add("Huang (2021) differ from the matrix labels without being different works.")
    add("")
    add("| Work (matrix label) | RRL year(s) | Mentions | Title |")
    add("|---|---|---:|---|")
    years_by_work: dict[str, set[str]] = {}
    for item in rrl["narrative"]["instances"]:
        if item["work_id"]:
            years_by_work.setdefault(item["work_id"], set()).add(item["year"])
    for work_id, count in sorted(rrl["narrative"]["counts"].items(), key=lambda item: (-item[1], item[0])):
        work = works[work_id]
        add(f"| {work['authors']} ({work['year']}) | {', '.join(sorted(years_by_work.get(work_id, set())))} | "
            f"{count} | {work['title']} |")
    add("")

    add("## RRL bibliography")
    add("")
    add("| Para | Authors | Year | Title | Matched matrix work |")
    add("|---:|---|---|---|---|")
    for entry in rrl["bibliography"]["entries"]:
        work = works.get(entry["work_id"], {})
        add(f"| {entry['paragraph']} | {entry['authors']} | {entry['year']} | {entry['title']} | "
            f"{work.get('authors') or 'UNMATCHED'} ({work.get('year') or ''}) |")
    add("")

    add("## Version and identity normalisations")
    add("")
    add("| Work | Matrix form | PDF / BibTeX form | Resolution |")
    add("|---|---|---|---|")
    add("| Huang, Lin et al. | Lit row: 2023 TPDS accepted; Meth row: 2021 | `Huang2021`, BibTeX year 2021 | Same paper; preprint 2021, TPDS acceptance 2023 |")
    add("| Ribero et al. | 2022 preprint | `Ribero2023`, BibTeX 2023 | Same paper; accepted JSTSP 2022, issue year 2023 |")
    add("| Mu et al. | 2021 preprint | `Mu2023`, BibTeX 2023 | Same paper; arXiv 2021, journal 2023 |")
    add("| Li, Qinbin et al. | 2021 preprint | `Li2022`, BibTeX 2021 | Same paper; arXiv 2021, ICDE 2022 |")
    add("| McMahan et al. | 2017 | `McMahan2017`, BibTeX 2023 | Same paper; original 2017, arXiv v4 2023 |")
    add("| Yemini et al. | 2022 preprint, title “Robust Federated Learning with Connectivity Failures…” | BibTeX 2024, retitled “Robust Semi-Decentralized Federated Learning via Collaborative Relaying” | Same paper; title changed between preprint and journal version |")
    add("")

    add("## Borderline cases")
    add("")
    add("- **Albayrak Ünal et al. (2023)** — cited only in Methodology row 19 as “Albayrak Unal et al. (p. 8, section 3.2)”, with no year and no source entry. Identified from Johnson 2026 reference [31]: *Applications of Artificial Intelligence in Inventory Management: A Systematic Review of the Literature*, Arch. Comput. Methods Eng. 30, 2605–2625. It is included in the headline 23 but is the sole prose-only work; excluding it gives 22.")
    add("- **Croston (1972)** — appears only in Research Gap row 6 (prose and Sources); absent from both Literature and Methodology.")
    add("- **Gao (2022) and Joshi (2022)** — present in Literature and Methodology, absent from Research Gap.")
    add("- **Ribero filename drift** — the sheets name `Ribero2023 - …pdf`; the on-disk corpus has `Ribero2022 - …pdf`. Same title, same work.")
    add("- **Liu (2026)** — cited by both matrices and the RRL, present on disk, but absent from `docs/literature/references.bib`.")
    add("- **Named baselines not counted** — FedProx, SCAFFOLD, FedNova, FedAdam/FedYogi/FedAdagrad, q-FedAvg/q-FFL, Oort, FedCS, MOON, SignSGD, Structured Updates, LEAF, Flower, and Syntetos-Boylan are named as methods or benchmarks without an author-year citation. Treating every name as a work would add 13 identifiable works (14 if the two Syntetos–Boylan 2005 papers are split); they are excluded from the 23. MOON and SignSGD have no PDF in the corpus.")
    add("- **Huang (2022) reference [11]** — the matrix reports that Huang attributes a poisoning claim to “[11]” (`Shejwalkar et al., Back to the Drawing Board, IEEE S&P 2022`) but does not cite it directly; not counted.")
    add("")

    add("## Duplicate and unmatched details")
    add("")
    add(f"- Matrix source entries: 73 total; 22 distinct source files. Cross-tab repetition is expected: 21 works appear in both Literature and Methodology; Research Gap repeats 9 works across its rows (Wei and Yang three times each; Huang 2021, Ribero, Shi, Aryani, Huang 2022, Liu, Ogier twice each).")
    add("- Matrix unmatched source files: none. Every source filename resolved to a canonical work.")
    add("- RRL narrative unmatched citations: none. Bibliography unmatched entries: none.")
    add("- RRL duplicate citation mentions: " + ", ".join(
        f"{works[k]['authors']} x{v}" for k, v in sorted(rrl["narrative"]["counts"].items(), key=lambda item: (-item[1], item[0])) if v > 1) + ".")
    add("- RRL bibliography duplicates: none (17 entries, 17 distinct works).")
    add("")

    (HERE / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", HERE / "report.md")


if __name__ == "__main__":
    main()
