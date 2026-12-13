---
title: "How the related literature was identified"
type: method
status: active
created: 2026-12-13
updated: 2026-12-13
source: "Adviser instruction 2026-12-13; OpenAlex and Crossref responses stored under raw/"
---

# How the related literature was identified

The review of related literature has to say where its papers came from, and it cannot say it was a
systematic review. Doing one properly means fixing the protocol before screening starts, screening
independently twice, and reporting a flow whose counts reconcile. The chapter was written first.
What this note does instead is record the identification in the form a reader can repeat: the
sources, the exact search strings, the date, the criteria each work was admitted under, and a count
at every step.

Two things follow from that and are worth saying at the top. The searches below were run on
2026-12-13, after the chapter was drafted, so they are a verification pass and not the step that
produced the collection. And the works the chapters cite mostly did not come from these strings,
the numbers below state rather than hide.

## What was actually done

The papers were collected by reading by topic, by following citations out of papers already in
hand, and from reading lists assembled outside this project. No record of the searches behind those
lists survives: not a string, not a database, not a date. That is the honest position, and it is
why the distinction between the two arms below matters.

So the record has two arms, and they are reported separately rather than merged into one flattering
funnel:

- **The library.** 124 PDFs are held under `docs/`. They were identified by the reading described
  above. Twenty-seven of them carry a citation in Chapter 1 or Chapter 2; the other 97 are read for
  background, used by the technical specification, or outside the review's topics.
- **The included works.** The 31 works cited in the reference lists of the two chapter tabs in the
  shared document — Chapter 1 and Chapter 2 — take precedence over any earlier list. Those two lists
  are the authority for what the review includes, and `04-included.csv` is built from them.
- **The verification search.** Nine strings, run on 2026-12-13 against two databases, recorded with
  their exact text, filters, date, and the number of records each returned. Its purpose is to show
  what the same terms find today, so that someone extending the review has a starting point that
  can be repeated.

## The record in one picture

```mermaid
flowchart TD
    subgraph db["Database arm: nine strings, run 2026-12-13"]
        A["18 searches<br/>nine strings, OpenAlex and Crossref"]
        B["11,267 records retrieved"]
        C["9,753 distinct<br/>duplicates removed by DOI, title and year"]
        A --> B --> C
    end

    subgraph lib["Library arm: reading, not search"]
        H["126 PDFs held"]
        K{"Cited in Chapter 1 or 2?"}
        H --> K
        U["97 held and not cited<br/>a statement about use, not eligibility"]
        K -->|"no"| U
    end

    C --> R{"Returns a cited work?"}
    R -->|"yes, 11 of 31"| I
    R -->|"no: 20 came from reading"| NOTE["not the route by which they were found"]
    K -->|"yes, 31"| I["31 works included"]

    I --> M{"Does the registry hold it?"}
    M -->|"21 exact"| OK["title, year and DOI agree"]
    M -->|"2 no DOI in the citation"| D1["DOI supplied by OpenAlex"]
    M -->|"2 version mismatch"| D2["record cites one year, registry another"]
    M -->|"6 not indexed"| T["traced to a web page<br/>engine, query, date, evidence"]
```

The left branch is what a reader can re-run. The right branch is what produced the bibliography, and
the figure is drawn so the two are never mistaken for each other: the search confirms 11 of the 31,
and the other 20 are in the review because they were read.

## Criteria

These are the criteria the 30 included works were checked against, one row at a time, in
`04-included.csv`.

1. **Language: English.** Applied as a source filter where the database supports it, and checked in
   the title otherwise.
2. **Topic.** The work examines federated learning, medicine or drug demand forecasting, or
   participation and availability in a distributed training setting. The search strings match on
   title and abstract terms because that is the field a database can search; the held works were
   read.
3. **Recency.** Published within four years, unless the work introduces or defines the thing it is
   cited for. In 2026 the window is 2022 onward. Three works stand outside it as foundational, and
   each row names what it defines: FedBN (2021) for keeping batch-normalization layers local,
   McMahan et al. (2017) for federated averaging, and Croston (1972) for intermittent demand.
4. **Citable.** A bibliography entry must exist, because an included work with no entry cannot
   appear in the chapter.
5. **Full text held.** Except where the row says otherwise.

## The verification search

Both sources were queried on 2026-12-13. OpenAlex was queried with an API key, and a key is what
makes cursor paging possible, so a search that fits inside the page guard is retrieved in full
rather than at the top of its ranking. Crossref needs no key and was read one page deep per string.

| id | topic | exact string | OpenAlex holds | OpenAlex retrieved | Crossref |
|---|---|---|---|---|---|
| S1 | client selection | `"federated learning" "client selection"` | 1,598 | 1,598 | 100 |
| S2 | intermittent availability | `"federated learning" intermittent availability` | 91 | 91 | 100 |
| S3 | stragglers and dropped clients | `"federated learning" straggler dropout` | 35 | 35 | 100 |
| S4 | fairness and participation | `"federated learning" fairness participation` | 386 | 386 | 100 |
| S5 | healthcare demand forecasting | `"federated learning" healthcare demand forecasting` | 54 | 54 | 100 |
| S6 | medicine stockouts | `medicine demand forecasting stockout health facility` | 4 | 4 | 100 |
| S7 | statistical heterogeneity | `"federated learning" "non-iid"` | 7,140 | 4,000 | 100 |
| S8 | personalization | `"federated learning" personalization` | 6,877 | 4,000 | 100 |
| S9 | medicine forecasting methods | `medicine demand forecasting machine learning` | 199 | 199 | 100 |

*OpenAlex: title-and-abstract search, English, relevance order, cursor-paged 100 records at a time.
Crossref: bibliographic query, first page in relevance order. The design rule was one string per
section of the review; S7 and S8 were added after a first pass showed that the chapter's
heterogeneity and personalization sections had no search behind them.*

Two rows fall short of their totals. S7 and S8 stop at 4,000 records, which is a page guard rather
than a budget limit, and the log marks both `complete=no` so the truncation cannot be read as a full
set. Every other OpenAlex search returned everything the source held.

Crossref's totals are worth one line, because quoting them would mislead. Its reported total for a
bibliographic query counts every record that shares any term, which is why the numbers run into
millions; it is recorded in the log and used for nothing. Its contribution is the page of results in
relevance order, and those results include figure captions and supplementary files, which is what a
screening stage is for.

**Counts.** The 18 searches retrieved 11,267 records, of which 9,753 are distinct after removing
duplicates by DOI and by normalized title and year.

**Recovery.** Of the 31 works the chapters cite, 11 appear in the retrieved records: Biadigilign et
al. (2026), Cho et al. (2020), Gao et al. (2022), Huang et al. (2021), FedBN, Li et al. (2022), Liu
et al. (2026), FedProc, Ribero et al. (2023), Shi et al. (2023) and FLASH.

The other 19 did not, and the reason is vocabulary rather than relevance, which is worth stating
because it is the limitation a reader should carry away. These strings require both halves of a
phrase pair to match. Several cited works describe the same idea in other words: Yemini et al. write
"connectivity failures", not "intermittent availability"; FedBalancer writes "heterogeneous clients",
not "client selection"; Gu et al. write "arbitrary device unavailability". Others are surveys,
dataset papers or reviews whose abstracts name no effect, and five of the cited works are not
research papers at all — a statute, a press release, a statistics release and two web pages — which
no title-and-abstract search over a research index will return. A phrase search finds papers written
with the same words as the searcher, and a chapter's evidence base is chosen by reading, not by
wording.

This is the number a reader should take away. Repeating these searches will not reproduce the
chapters' bibliography, and the note says so rather than implying that it will.

## Why this is not a systematic review

| What PRISMA asks for | What this record has |
|---|---|
| A protocol fixed before screening begins | No: criteria were written after the chapter was drafted, and this is recorded |
| Two independent screeners | No: one reader |
| A flow diagram whose counts reconcile | A count table over the library and the search, reconciled by the check below |
| Exclusions with a reason from a fixed list | Reasons recorded for held works the review does not cite |
| Searchable strings, filters, dates | Yes, with the responses stored beside the log |

Nothing here should be described as PRISMA-compliant in the paper. The borrowed part is the
reporting shape, not the method.

## The files

| file | what it holds |
|---|---|
| `02-search-log.csv` | one row per search per source: string, filters, date, reported total, records retrieved, whether the run finished and whether it was authenticated |
| `03-screening-log.csv` | one row per PDF held under `docs/`: whether the review relies on it, and if not, why |
| `04-included.csv` | the 31 works cited in Chapters 1 and 2, with the recency rule applied row by row |
| `05-openalex-match.csv` | one verdict per included work, from the DOI registries and the index |
| `06-web-location.csv` | the engine, exact query, date, URL and page evidence for every included work: a DOI where one resolves, a traced web page where none exists |
| `raw/` | the stored responses `02-search-log.csv` is generated from |

`scripts/literature_search.py` runs the searches and can rewrite the log from stored responses
(`--log`, or `--link` to also refresh the found-by-search columns). `scripts/literature_screening.py`
rebuilds the screening log from the library and the included list. `scripts/openalex_match.py`
produces the match report. `scripts/check_literature_method.py`, run by `make literature-check` and by
`make check`, fails when a log disagrees with the responses it summarises, when a search carries no
string or a future date, when an included work is marked in a recency band its year does not belong
to, when a held PDF has no row, or when the match report covers only some of the included works.

## Do the cited works match the databases?

The screening log answers a different question from the one a reader will ask. It records whether a
search returned a work; it does not record whether the work cited in the chapter is the work the
database holds. Titles carry subtitles, preprints become journal articles, and a DOI can be copied
wrong. So each of the 31 is asked about directly, by DOI where the citation gives one and by title
search where none is. The DOI's own registry answers for a DOI — Crossref for publishers, DataCite
for arXiv and repositories — and OpenAlex is the fallback that finds works with no DOI.

Twenty-one of the 31 match exactly: same title, same year, DOI resolving to that work. The other
ten:

| work | verdict | what to do |
|---|---|---|
| Gu et al. (2021) | no DOI in the citation | add `10.48550/arXiv.2106.04159` to the Zotero record |
| Nguyen et al. (2022) | no DOI in the citation | add `10.48550/arXiv.2106.06639` |
| McMahan et al. (2017) | version | cited 2017 (AISTATS), registry holds 2016 (arXiv) |
| Ogier du Terrail et al. (2023) | version | cited 2023, registry holds 2022 for the preprint |
| Wei et al. (2023) | not indexed | an OpenReview workshop paper with no DOI; cite the URL and expect a reader's search to fail |
| Republic Act No. 11223 (2019) | not indexed | a statute; cited by its URL, which is correct practice |
| World Health Organization (2026) | not indexed | a web fact sheet; cited by its URL |
| Philippine Statistics Authority (2025) | not indexed | an official release; cited by its URL |
| Antonio (2025) | not indexed | a news report; cited by its URL, held as a PDF since 2026-12-13 |
| Bagumbaran (2025) | not indexed | a news report on a medical mission in Digkilaan; cited by its URL |

Five of those ten are not research papers, so "not indexed" is the right answer rather than a
defect: a statute, a fact sheet, a statistics release and a press release are cited by their own
URLs, and a workshop paper with no DOI is cited by its proceedings or OpenReview address. Two need a
DOI added to their Zotero records. Two are version years rather than errors — McMahan cited 2017
against a 2016 arXiv record, Ogier du Terrail cited 2023 against a 2022 preprint — and each is a
choice about which version the sentence means. They matter because the recency rule counts years, so
the version cited decides whether a foundational justification is needed.

### Every work traced

`06-web-location.csv` now carries a row for all 31 included works rather than only the unindexed
ones, because "traceable" means every citation can be opened, not that the failures have been
noticed. Twenty-five are traced by DOI, which the registry answers for directly, and six by a web
search: the statute, the WHO fact sheet, the two PIA reports, the PSA release and the workshop paper.

Those six were re-run on 2026-12-13 with the stored query, and the result is worth recording because
it limits what a trace can promise. Three returned the identical URL. Two returned a different page
that satisfies the same citation: the statute's query now surfaces the Supreme Court E-Library copy
before the Official Gazette, and the workshop paper's query surfaces the accepted-papers listing
before OpenReview. One, the report added late in the day, was traced once and not re-run. A semantic
search re-ranks, so the record says which page the work is cited from and what the query returns,
rather than promising that the same click lands there next time. Where a stable identifier exists the
DOI is used for exactly that reason.

The DOI links were checked against the handle system rather than by fetching the publisher:
`doi.org/api/handles/<doi>` returned a target for all 25. Six of those 25 answer 403 to a plain HTTP
client at the publisher, which is a bot wall and not a missing paper — the same lesson as the three
government sites that refuse automated requests while rendering normally in a browser.

One finding belongs to this record rather than to the chapters. An earlier run of the match check
reported that Ribero's DOI resolved to a different paper, and the fault was here: the included list
carried another entry's DOI, because the title matcher had matched two papers sharing the words
"intermittent client". That is fixed, and it is the reason the match report exists.

## What the record found

These came out of building it and are not yet fixed.

- **Three cited works predate the window with no recorded justification.** Cho et al. (2020), Gu
  et al. (2021) and Huang et al. (2021) are outside 2022 onward under no reading of the rule. Two
  works predate it with one: FedBN (2021) for keeping batch-normalization layers local, and McMahan
  et al. (2017) for federated averaging. The statute is marked as not subject to the window, since a
  law is cited as the law.
- **Two cited works have no PDF in the library.** The WHO essential-medicines fact sheet and the
  Antonio (2025) news report on upland connectivity. A third, Yemini et al., is held under the title
  of its preprint rather than the journal title used in the chapter.
- **Two cited works have no DOI in the bibliography**, and the index supplies both: Gu et al. and
  Nguyen et al., listed above.
- **One work the earlier list carried is no longer cited.** Croston (1972) and Albayrak Ünal et al.
  (2023) appear in the synthesis matrices but in neither chapter's reference list, so they left the
  included set when the chapters became the authority. If either is meant to be cited, it has to be
  put back into the chapter first.

## What this record does not claim

- That the review is systematic, complete, or reproducible as a review.
- That records retrieved by the search and not already held were screened individually. The search
  is a verification pass; its records are stored so a later pass can start from them.
- That the 97 held works the review does not cite were found ineligible. They were read and not
  used, which is a different statement, and the log makes it in those words.
