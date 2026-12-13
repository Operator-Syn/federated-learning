#!/usr/bin/env python3
"""Count distinct works cited across the three live literature matrices.

Input is the read-only Sheets API snapshot produced beside this script. The
script never contacts Google. It enumerates every populated cell in all three
tabs, extracts three independent kinds of evidence, normalises them to one
canonical work record, checks each record against the local PDF corpus and
docs/literature/references.bib, and writes the audit outputs.

Algorithm
---------
1. Load the snapshot (spreadsheet id, fetch time, tab names, every row).
2. For each work in CANONICAL_WORKS, collect evidence:
   a. row identity - the work is the "Author(s) & Year" of a matrix row;
   b. source entry - its PDF filename appears in that tab's source column;
   c. prose mention - an author-year or unambiguous system alias appears in
      any other populated cell.
3. Normalise source filenames by title similarity first (difflib ratio >=
   0.90 against the canonical title), then by first-author surname + year.
   Title-first matching is what collapses the known filename-year drift
   (Mu2023 vs Mu 2021, Ribero2023 vs Ribero 2022, Li2022 vs Li 2021).
4. Treat exact author-year pairs as one work; map aliases (RBCS-F, MIFA,
   F3AST, COLREL, FairFedCS, FedBalancer, FedBuff, FedProc, FedBN, FLamby,
   FLASH) to their canonical record. Ambiguous "Li et al. (2021)" is resolved
   by the explicit forename ("Xiaoxiao" vs "Qinbin") or the system alias.
5. Add prose-only citations that never appear as a row or source file. The
   only such citation found is Albayrak Unal et al. (identified from the
   Johnson 2026 PDF reference [31] as the 2023 Archives of Computational
   Methods in Engineering review).
6. Emit per-work evidence, per-tab distinct counts, union count, corpus and
   BibTeX status, and borderline cases. Named baseline methods without an
   author-year citation are reported separately and are not folded into the
   headline count.

Run: python analyze_distinct_works.py
"""

from __future__ import annotations

import csv
import difflib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE / "matrix_snapshot.json"
REPO = HERE.parents[3]
CORPUS_DIR = REPO / "docs"
BIB = REPO / "docs/literature/references.bib"

# One record per distinct work. `aliases` are matched case-sensitively against
# populated cells; `ambiguous` aliases are deliberately omitted (plain "Li et
# al. (2021)" is resolved only by forename or by FedBN/NIID-Bench).
CANONICAL_WORKS = [
    {
        "id": "cho2020",
        "title": "Client Selection in Federated Learning: Convergence Analysis and Power-of-Choice Selection Strategies",
        "authors": "Cho, Wang & Joshi",
        "year": "2020",
        "pdf": "Cho2020 - Client Selection in Federated Learning: Convergence Analysis and Power-of-Choice Selection Strategies.pdf",
        "bib": "choClientSelectionFederated2020",
        "aliases": ["Cho et al.", "Cho, Wang & Joshi", "Power-of-Choice"],
        "identity_aliases": ['Cho, Wang & Joshi (2020']
    },
    {
        "id": "gu2021",
        "title": "Fast Federated Learning in the Presence of Arbitrary Device Unavailability",
        "authors": "Gu, Huang, Zhang & Huang",
        "year": "2021",
        "pdf": "Gu2021 - Fast Federated Learning in the Presence of Arbitrary Device Unavailability.pdf",
        "bib": "guFastFederatedLearning2021",
        "aliases": ["Gu et al.", "Gu, Huang, Zhang & Huang", "MIFA"],
        "identity_aliases": ['Gu, Huang, Zhang & Huang (2021']
    },
    {
        "id": "huang2021",
        "title": "An Efficiency-boosting Client Selection Scheme for Federated Learning with Fairness Guarantee",
        "authors": "Huang, Lin, Wu, He, Li & Zomaya",
        "year": "2021/2023",
        "pdf": "Huang2021 - An Efficiency-boosting Client Selection Scheme for Federated Learning with Fairness Guarantee.pdf",
        "bib": "huangEfficiencyboostingClientSelection2021",
        "aliases": ["Huang et al. (2021", "Huang et al. (2023", "RBCS-F"],
        "identity_aliases": ['Huang et al. (2023', 'Huang, Lin, Wu, He, Li & Zomaya (2021']
    },
    {
        "id": "joshi2022",
        "title": "Federated Learning for Healthcare Domain - Pipeline, Applications and Challenges",
        "authors": "Joshi, Pal & Sankarasubbu",
        "year": "2022",
        "pdf": "Joshi2022 - Federated Learning for Healthcare Domain - Pipeline, Applications and Challenges.pdf",
        "bib": "joshiFederatedLearningHealthcare2022",
        "aliases": ["Joshi, Pal & Sankarasubbu", "Joshi et al."],
        "identity_aliases": ['Joshi, Pal & Sankarasubbu (2022']
    },
    {
        "id": "li2021_fedbn",
        "title": "FedBN: Federated Learning on Non-IID Features via Local Batch Normalization",
        "authors": "Li, Jiang, Zhang, Kamp & Dou",
        "year": "2021",
        "pdf": "Li2021 - FedBN: Federated Learning on Non-IID Features via Local Batch Normalization.pdf",
        "bib": "liFedBNFederatedLearning2021",
        "aliases": ["Xiaoxiao Li et al.", "Li, Jiang, Zhang, Kamp & Dou", "FedBN"],
        "identity_aliases": ['Xiaoxiao Li et al. (2021', 'Li, Jiang, Zhang, Kamp & Dou (2021']
    },
    {
        "id": "li2021_niid",
        "title": "Federated Learning on Non-IID Data Silos: An Experimental Study",
        "authors": "Li, Diao, Chen & He",
        "year": "2021",
        "pdf": "Li2022 - Federated Learning on Non-IID Data Silos: An Experimental Study.pdf",
        "bib": "liFederatedLearningNonIID2021",
        "aliases": ["Qinbin Li et al.", "Li, Diao, Chen & He", "NIID-Bench"],
        "identity_aliases": ['Qinbin Li et al. (2021', 'Li, Diao, Chen & He (2021']
    },
    {
        "id": "mcmahan2017",
        "title": "Communication-Efficient Learning of Deep Networks from Decentralized Data",
        "authors": "McMahan, Moore, Ramage, Hampson & Agüera y Arcas",
        "year": "2017",
        "pdf": "McMahan2017 - Communication-Efficient Learning of Deep Networks from Decentralized Data.pdf",
        "bib": "mcmahanCommunicationEfficientLearningDeep2023",
        "aliases": ["McMahan et al.", "McMahan, Moore", "FedAvg", "FedSGD", "FederatedAveraging"],
        "identity_aliases": ['McMahan et al. (2017', 'McMahan, Moore, Ramage, Hampson']
    },
    {
        "id": "mu2021",
        "title": "FedProc: Prototypical Contrastive Federated Learning on Non-IID data",
        "authors": "Mu, Shen, Cheng, Geng, Fu, Zhang & Zhang",
        "year": "2021/2023",
        "pdf": "Mu2023 - FedProc: Prototypical Contrastive Federated Learning on Non-IID data.pdf",
        "bib": "muFedProcPrototypicalContrastive2023",
        "aliases": ["Mu et al.", "Mu, Shen, Cheng", "FedProc"],
        "identity_aliases": ['Mu et al. (2021', 'Mu, Shen, Cheng, Geng, Fu, Zhang & Zhang (2021']
    },
    {
        "id": "nguyen2022",
        "title": "Federated Learning with Buffered Asynchronous Aggregation",
        "authors": "Nguyen, Malik, Zhan, Yousefpour, Rabbat, Malek & Huba",
        "year": "2022",
        "pdf": "Nguyen2022 - Federated Learning with Buffered Asynchronous Aggregation.pdf",
        "bib": "nguyenFederatedLearningBuffered2022",
        "aliases": ["Nguyen et al.", "Nguyen, Malik", "FedBuff"],
        "identity_aliases": ['Nguyen et al. (2022', 'Nguyen, Malik, Zhan']
    },
    {
        "id": "ribero2022",
        "title": "Federated Learning Under Intermittent Client Availability and Time-Varying Communication Constraints",
        "authors": "Ribero, Vikalo & de Veciana",
        "year": "2022/2023",
        "pdf": "Ribero2022 - Federated Learning Under Intermittent Client Availability and Time-Varying Communication Constraints.pdf",
        "bib": "riberoFederatedLearningIntermittent2023",
        "aliases": ["Ribero et al.", "Ribero, Vikalo", "F3AST"],
        "identity_aliases": ['Ribero, Vikalo & de Veciana (2022']
    },
    {
        "id": "shi2023",
        "title": "Fairness-Aware Client Selection for Federated Learning",
        "authors": "Shi, Liu, Shi & Yu",
        "year": "2023",
        "pdf": "Shi2023 - Fairness-Aware Client Selection for Federated Learning.pdf",
        "bib": "shiFairnessAwareClientSelection2023",
        "aliases": ["Shi et al.", "Shi, Liu, Shi & Yu", "FairFedCS"],
        "identity_aliases": ['Shi, Liu, Shi & Yu (2023']
    },
    {
        "id": "shin2022",
        "title": "FedBalancer: Data and Pace Control for Efficient Federated Learning on Heterogeneous Clients",
        "authors": "Shin, Li, Liu & Lee",
        "year": "2022",
        "pdf": "Shin2022 - FedBalancer: Data and Pace Control for Efficient Federated Learning on Heterogeneous Clients.pdf",
        "bib": "shinFedBalancerDataPace2022",
        "aliases": ["Shin et al.", "Shin, Li, Liu & Lee", "FedBalancer"],
        "identity_aliases": ['Shin, Li, Liu & Lee (2022']
    },
    {
        "id": "wei2023",
        "title": "Federated Blood Supply Chain Demand Forecasting: A Case Study",
        "authors": "Wei, Li, Wu, Zhou & Drew",
        "year": "2023",
        "pdf": "Wei2023 - Federated Blood Supply Chain Demand Forecasting: A Case Study.pdf",
        "bib": "weiFederatedBloodSupply2023",
        "aliases": ["Wei et al.", "Wei, Li, Wu, Zhou & Drew", "Wei (p."],
        "identity_aliases": ['Wei, Li, Wu, Zhou & Drew (2023']
    },
    {
        "id": "yemini2022",
        "title": "Robust Federated Learning with Connectivity Failures: A Semi-Decentralized Framework with Collaborative Relaying",
        "authors": "Yemini, Saha, Ozfatura, Gündüz & Goldsmith",
        "year": "2022/2024",
        "pdf": "Yemini2022 - Robust Federated Learning with Connectivity Failures: A Semi-Decentralized Framework with Collaborative Relaying.pdf",
        "bib": "yeminiRobustSemiDecentralizedFederated2024",
        "aliases": ["Yemini et al.", "Yemini, Saha", "COLREL", "ColRel"],
        "identity_aliases": ['Yemini et al. (2022', 'Yemini, Saha, Ozfatura']
    },
    {
        "id": "aryani2026",
        "title": "Determinants, Models, performances, and strategies of supply chain to address medicine stockouts in primary health care: a scoping review",
        "authors": "Aryani, Destiani, Satibi, Harsanto & Pradipta",
        "year": "2026",
        "pdf": "Aryani2026 - Determinants, Models, performances, and strategies of supply chain to address medicine stockouts in primary health care: a scoping review.pdf",
        "bib": "aryaniDeterminantsModelsPerformances2026",
        "aliases": ["Aryani et al.", "Aryani, Destiani"],
        "identity_aliases": ['Aryani, Destiani, Satibi']
    },
    {
        "id": "gao2022",
        "title": "A Survey on Heterogeneous Federated Learning",
        "authors": "Gao, Yao & Yang",
        "year": "2022",
        "pdf": "Gao2022 - A Survey on Heterogeneous Federated Learning.pdf",
        "bib": "gaoSurveyHeterogeneousFederated2022",
        "aliases": ["Gao et al.", "Gao, Yao & Yang"],
        "identity_aliases": ['Gao, Yao & Yang (2022']
    },
    {
        "id": "huang2022",
        "title": "Cross-Silo Federated Learning: Challenges and Opportunities",
        "authors": "C. Huang, Huang & Liu",
        "year": "2022",
        "pdf": "Huang2022 - Cross-Silo Federated Learning: Challenges and Opportunities.pdf",
        "bib": "huangCrossSiloFederatedLearning2022",
        "aliases": ["C. Huang et al.", "Huang et al. (2022"],
        "identity_aliases": ['C. Huang et al. (2022']
    },
    {
        "id": "johnson2026",
        "title": "Triple A: How Analytics, AI, and Algorithms Are Improving Inventory Management in Healthcare",
        "authors": "Johnson & Ebakivie",
        "year": "2026",
        "pdf": "Johnson2026 - Triple A: How Analytics, AI, and Algorithms Are Improving Inventory Management in Healthcare.pdf",
        "bib": "johnsonTripleHowAnalytics2026",
        "aliases": ["Johnson & Ebakivie", "Johnson and Ebakivie", "Johnson et al."],
        "identity_aliases": ['Johnson & Ebakivie (2026']
    },
    {
        "id": "liu2026",
        "title": "Optimising hospital pharmacy inventory for high-value, intermittent-demand drugs using a machine-learning approach with LightGBM-Tweedie regression: a single-centre, retrospective study",
        "authors": "Liu, Zhou, Yu, An, Nie, Ji & Wang",
        "year": "2026",
        "pdf": "Liu2026 - Optimising hospital pharmacy inventory for high-value, intermittent-demand drugs using a machine-learning approach with LightGBM-Tweedie regression: a single-centre, retrospective study.pdf",
        "bib": None,
        "aliases": ["Liu et al.", "Liu, Zhou, Yu"],
        "identity_aliases": ['Liu, Zhou, Yu, An, Nie, Ji & Wang (2026']
    },
    {
        "id": "ogier2023",
        "title": "FLamby: Datasets and Benchmarks for Cross-Silo Federated Learning in Realistic Healthcare Settings",
        "authors": "Ogier du Terrail et al.",
        "year": "2023",
        "pdf": "Ogier du Terrail2023 - FLamby: Datasets and Benchmarks for Cross-Silo Federated Learning in Realistic Healthcare Settings.pdf",
        "bib": "terrailFLambyDatasetsBenchmarks2023",
        "aliases": ["Ogier du Terrail et al.", "FLamby"],
        "identity_aliases": ['Ogier du Terrail et al. (2023']
    },
    {
        "id": "yang2024",
        "title": "FLASH: Heterogeneity-Aware Federated Learning at Scale",
        "authors": "Yang et al.",
        "year": "2024",
        "pdf": "Yang2024 - FLASH: Heterogeneity-Aware Federated Learning at Scale.pdf",
        "bib": "yangFLASHHeterogeneityAwareFederated2024",
        "aliases": ["Yang et al.", "FLASH"],
        "identity_aliases": ['Yang et al. (2024']
    },
    {
        "id": "croston1972",
        "title": "Forecasting and Stock Control for Intermittent Demands",
        "authors": "Croston",
        "year": "1972",
        "pdf": "Croston1972 - Forecasting and Stock Control for Intermittent Demands.pdf",
        "bib": "crostonForecastingStockControl1972",
        "aliases": ["Croston (1972", "Croston, J."],
    },
    {
        "id": "albayrak2023",
        "title": "Applications of Artificial Intelligence in Inventory Management: A Systematic Review of the Literature",
        "authors": "Albayrak Ünal, Erkayman & Usanmaz",
        "year": "2023",
        "pdf": None,
        "bib": None,
        "aliases": ["Albayrak Unal et al.", "Albayrak Ünal et al."],
        "prose_only": True,
        "note": "Incomplete in-sheet citation (no year, no source entry); identified from Johnson 2026 reference [31].",
    },
]

# Named methods/systems that appear only as experimental baselines, never with
# an author-year citation. Kept out of the headline count; listed so the reader
# can see what a looser "everything named" definition would add.
NAMED_METHODS = [
    ("FedProx", "Federated Optimization in Heterogeneous Networks", "Li et al., 2020", "Li2020 - Federated Optimization in Heterogeneous Networks.pdf"),
    ("SCAFFOLD", "SCAFFOLD: Stochastic Controlled Averaging for Federated Learning", "Karimireddy et al., 2020", "Karimireddy2020 - SCAFFOLD: Stochastic Controlled Averaging for Federated Learning.pdf"),
    ("FedNova", "Tackling the Objective Inconsistency Problem in Heterogeneous Federated Optimization", "Wang et al., 2020", "Wang2020 - Tackling the Objective Inconsistency Problem in Heterogeneous Federated Optimization.pdf"),
    ("FedAdam/FedYogi/FedAdagrad", "Adaptive Federated Optimization", "Reddi et al., 2021", "Reddi2021 - Adaptive Federated Optimization.pdf"),
    ("q-FedAvg/q-FFL", "Fair Resource Allocation in Federated Learning", "Li et al., 2020", "Li2020 - Fair Resource Allocation in Federated Learning.pdf"),
    ("Oort", "Oort: Efficient Federated Learning via Guided Participant Selection", "Lai et al., 2021", "Lai2021 - Oort: Efficient Federated Learning via Guided Participant Selection.pdf"),
    ("FedCS", "Client Selection for Federated Learning with Heterogeneous Resources in Mobile Edge", "Nishio & Yoneyama, 2019", "Nishio2019 - Client Selection for Federated Learning with Heterogeneous Resources in Mobile Edge.pdf"),
    ("MOON", "Model-Contrastive Federated Learning", "Li, Wang & Chen, 2021", None),
    ("SignSGD", "signSGD: Compressed Optimisation for Non-Convex Problems", "Bernstein et al., 2018", None),
    ("Structured Updates", "Federated Learning: Strategies for Improving Communication Efficiency", "Konečný et al., 2016", "Konečný2016 - Federated Learning: Strategies for Improving Communication Efficiency.pdf"),
    ("LEAF", "LEAF: A Benchmark for Federated Settings", "Caldas et al., 2018", "Caldas2018 - LEAF: A Benchmark for Federated Settings.pdf"),
    ("Flower", "Flower: A Friendly Federated Learning Framework", "Beutel et al., 2022", "Beutel2022 - Flower: A Friendly Federated Learning Framework.pdf"),
    ("Syntetos-Boylan", "On the categorization of demand patterns / The accuracy of intermittent demand estimates", "Syntetos & Boylan, 2005 (two papers)", "Syntetos2005 - On the categorization of demand patterns.pdf"),
]


def norm(text: str) -> str:
    """Lowercase, strip punctuation/braces, collapse whitespace for matching."""
    text = text.replace("{", "").replace("}", "")
    text = text.lower().replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def title_similarity(a: str, b: str) -> float:
    """Return difflib ratio between two normalised titles."""
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def load_corpus() -> dict[str, Path]:
    """Map every PDF basename under docs/ to its path."""
    return {p.name: p for p in CORPUS_DIR.rglob("*.pdf")}


def load_bib_keys() -> set[str]:
    """Return the set of citation keys in references.bib."""
    text = BIB.read_text(encoding="utf-8")
    return set(re.findall(r"@\w+\{([^,]+),", text))


def split_sources(cell: str) -> list[str]:
    """Split a source cell on newlines/semicolons into individual filenames."""
    return [part.strip() for part in re.split(r"[\n;]+", cell) if part.strip()]


def match_source(filename: str, works: list[dict]) -> str | None:
    """Resolve one source filename to a canonical work id.

    Title similarity is tried first because three filenames carry a different
    year from the citation (Mu2023/2021, Ribero2023/2022, Li2022/2021).
    Surname+year is the fallback for titles that differ between versions
    (Yemini's 2024 retitle).
    """
    stem = filename[:-4] if filename.lower().endswith(".pdf") else filename
    title = stem.split(" - ", 1)[1] if " - " in stem else stem
    best = max(works, key=lambda w: title_similarity(title, w["title"]))
    if title_similarity(title, best["title"]) >= 0.90:
        return best["id"]
    prefix = stem.split(" - ", 1)[0]
    m = re.match(r"([A-Za-zÀ-ÿ'’\-]+)(\d{4})", prefix)
    if m:
        surname, year = m.group(1).lower(), m.group(2)
        for w in works:
            first = re.split(r"[ ,]", w["authors"])[0].lower()
            years = set(re.findall(r"\d{4}", w["year"]))
            if first == surname and year in years:
                return w["id"]
    return None


def author_surnames(authors: str) -> list[str]:
    """Split an author string into lower-case surnames.

    Handles "Li, Diao, Chen & He", "Ogier du Terrail et al." and
    "McMahan, Moore, ...". Initials and "et al." are discarded.
    """
    cleaned = authors.replace(" et al.", "")
    parts = re.split(r",|&", cleaned)
    out = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        # Drop a leading initial such as "C." or "H. Brendan".
        part = re.sub(r"^(?:[A-Z]\.\s*)+", "", part).strip()
        if part:
            out.append(part.lower())
    return out


def parse_identity(cell: str, works: list[dict]) -> str | None:
    """Resolve an "Author(s) & Year" cell to a canonical work id.

    The cell carries only authors and a year, so two Li 2021 papers collide.
    First try each record's exact identity strings (which carry the forename or
    full author list). If none match, score candidates by how many surnames
    occur in the cell and keep the highest score among works whose year
    intersects. The exact strings are what separate "Xiaoxiao Li" (FedBN) from
    "Qinbin Li" (NIID-Bench).
    """
    low = cell.lower()
    for w in works:
        if any(alias.lower() in low for alias in w.get("identity_aliases", [])):
            return w["id"]
    years = set(re.findall(r"\b(?:19|20)\d{2}\b", cell))
    best_id, best_score = None, -1
    for w in works:
        if not years & set(re.findall(r"\d{4}", w["year"])):
            continue
        score = sum(
            1
            for surname in author_surnames(w["authors"])
            if re.search(r"\b" + re.escape(surname) + r"\b", low)
        )
        if score > best_score:
            best_id, best_score = w["id"], score
    return best_id if best_score > 0 else None


def alias_hit(cell: str, aliases: list[str]) -> bool:
    """Case-sensitive alias test; aliases include their disambiguating year."""
    return any(a in cell for a in aliases)


def main() -> None:
    snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    works = [dict(w) for w in CANONICAL_WORKS]
    corpus = load_corpus()
    bib_keys = load_bib_keys()

    # Initialise evidence containers.
    for w in works:
        w["tabs"] = {}
        w["source_entries"] = []
        w["prose_hits"] = []
        w["row_tabs"] = []

    source_entries_by_tab: dict[str, list[str]] = {}
    unmatched_sources: list[dict] = []

    for tab in snapshot["tabs"]:
        title = tab["title"]
        rows = tab["rows"]
        header = rows[0]
        source_col = header.index("Source PDF") if "Source PDF" in header else header.index("Sources")
        source_entries_by_tab[title] = []
        for row_no, row in enumerate(rows[1:], start=2):
            if not any(cell.strip() for cell in row):
                continue
            # (a) row identity
            ident = row[0] if row else ""
            wid = parse_identity(ident, works)
            if wid:
                w = next(x for x in works if x["id"] == wid)
                w["row_tabs"].append(title)
                w["tabs"].setdefault(title, {"row": False, "source": False, "prose": False})
                w["tabs"][title]["row"] = True
            # (b) source entries
            if source_col < len(row):
                for filename in split_sources(row[source_col]):
                    source_entries_by_tab[title].append(filename)
                    sid = match_source(filename, works)
                    if sid:
                        w = next(x for x in works if x["id"] == sid)
                        w["source_entries"].append((title, row_no, filename))
                        w["tabs"].setdefault(title, {"row": False, "source": False, "prose": False})
                        w["tabs"][title]["source"] = True
                    else:
                        unmatched_sources.append({"tab": title, "row": row_no, "filename": filename})
            # (c) prose mentions in every column except identity/source
            for col_no, cell in enumerate(row):
                if col_no in (0, source_col) or not cell.strip():
                    continue
                for w in works:
                    if alias_hit(cell, w["aliases"]):
                        w["tabs"].setdefault(title, {"row": False, "source": False, "prose": False})
                        w["tabs"][title]["prose"] = True
                        w["prose_hits"].append((title, row_no, col_no, header[col_no]))

    # Corpus and BibTeX status, plus explicit version notes.
    for w in works:
        on_disk = w["pdf"] in corpus if w["pdf"] else False
        w["pdf_on_disk"] = on_disk
        w["bib_present"] = bool(w["bib"] and w["bib"] in bib_keys)
        w["tabs_present"] = sorted(w["tabs"])
        w["n_tabs"] = len(w["tabs"])
        w["evidence"] = {
            tab: {
                "row": v["row"],
                "source": v["source"],
                "prose": v["prose"],
            }
            for tab, v in sorted(w["tabs"].items())
        }

    # Per-tab distinct counts. A work counts in a tab if any evidence exists.
    per_tab = {}
    for tab in snapshot["tabs"]:
        title = tab["title"]
        ids = [w["id"] for w in works if w["tabs"].get(title)]
        per_tab[title] = {
            "distinct_works_cited": len(ids),
            "source_entries": len(source_entries_by_tab[title]),
            "distinct_source_files": len(set(source_entries_by_tab[title])),
            "work_ids": ids,
        }

    union_ids = [w["id"] for w in works if w["tabs"]]
    prose_only = [w["id"] for w in works if w.get("prose_only") and w["tabs"]]

    output = {
        "spreadsheet_id": snapshot["spreadsheet_id"],
        "spreadsheet_title": snapshot["title"],
        "fetched_at_utc": snapshot["fetched_at"],
        "account_alias": snapshot["account_alias"],
        "read_only": True,
        "headline_distinct_count": len(union_ids),
        "count_without_prose_only_incomplete": len([i for i in union_ids if i not in prose_only]),
        "per_tab": per_tab,
        "source_entries_by_tab": source_entries_by_tab,
        "unmatched_source_files": unmatched_sources,
        "prose_only_work_ids": prose_only,
        "works": [
            {
                "id": w["id"],
                "title": w["title"],
                "authors": w["authors"],
                "year": w["year"],
                "pdf": w["pdf"],
                "pdf_on_disk": w["pdf_on_disk"],
                "bib_key": w["bib"],
                "bib_present": w["bib_present"],
                "tabs": w["tabs_present"],
                "n_tabs": w["n_tabs"],
                "evidence": w["evidence"],
                "source_entries": [
                    {"tab": tab, "row": row, "filename": filename}
                    for tab, row, filename in w["source_entries"]
                ],
                "prose_hits": [
                    {"tab": tab, "row": row, "column": col, "header": header}
                    for tab, row, col, header in w["prose_hits"]
                ],
                "prose_only": bool(w.get("prose_only")),
                "note": w.get("note", ""),
            }
            for w in works
        ],
        "named_methods_not_counted": [
            {"name": n, "title": t, "identification": i, "pdf": p, "pdf_on_disk": bool(p and p in corpus)}
            for n, t, i, p in NAMED_METHODS
        ],
    }
    (HERE / "distinct_works.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    with (HERE / "distinct_works.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["n", "title", "authors", "year", "tabs", "pdf_on_disk", "bib_present", "note"])
        for n, w in enumerate(works, start=1):
            writer.writerow([
                n, w["title"], w["authors"], w["year"], "; ".join(w["tabs_present"]),
                w["pdf_on_disk"], w["bib_present"], w.get("note", ""),
            ])

    print(f"headline distinct works: {len(union_ids)}")
    for tab, stats in per_tab.items():
        print(f"  {tab}: {stats['distinct_works_cited']} works; "
              f"{stats['distinct_source_files']} distinct source files from {stats['source_entries']} entries")
    print("prose-only:", prose_only)
    print("unmatched source files:", unmatched_sources)
    print("works missing from disk:", [w["id"] for w in works if not w["pdf_on_disk"]])
    print("works missing from bib:", [w["id"] for w in works if not w["bib_present"]])


if __name__ == "__main__":
    main()
