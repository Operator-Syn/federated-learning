---
title: "Adding a reference"
type: method
status: active
created: 2026-12-15
updated: 2026-12-15
source: "Repository practice; scripts/check_literature_method.py is what enforces it"
---

# Adding a reference

When I add a work to the review, five things have to move together: the paper goes into the library,
the library records where the file came from, the method logs record whether the work is cited and
how it was found, the bibliography exports it, and the counts in `01-method.md` change with them. If
one of those is skipped the record still looks finished and is not.

`make literature-check` is what stops that from happening quietly. It reads the logs and the stored
search responses and refuses anything half-done, so the last step of adding a reference is that
command, not my memory of what I did.

## What the check refuses

| I do this | It says |
|---|---|
| Put a PDF in `docs/` and nothing else | `03-screening-log.csv: <file> is held in docs/ with no row` |
| Name a file in the screening log that is not in `docs/` | `03-screening-log.csv: row <file> names a file that is not in docs/` |
| Add an included row with no match verdict | `05-openalex-match.csv: included row N has no match verdict` |
| Add an included row with no trace | `06-web-location.csv: included row N has no trace` |
| Mark a year status the script does not know | `04-included.csv: row N has status 'recent'` |
| Mark a 2021 paper `in_window` | `04-included.csv: row N is 2021 but marked in_window` |
| Mark a work `foundational` and leave `notes` empty | `04-included.csv: row N is foundational with nothing defined` |
| Put anything but `yes` or `no` in `found_by_search` | `04-included.csv: row N has found_by_search 'maybe'` |
| Leave a count in `01-method.md` behind | `01-method.md: expected '<phrase>'; the note and the logs disagree` |

The last row is the useful one. The check prints the sentence the note is supposed to contain, so
updating the note is a copy of its own message rather than arithmetic of my own.

## The order

### 1. Zotero first

Add the item to the Thesis_BJY group in Zotero and attach the PDF to it. `references.bib` is an
export of that library, so the citation key and the entry come from Zotero and from nowhere else. An
entry typed into the `.bib` by hand is overwritten by the next export, and then simply missing.

### 2. File the PDF

`docs/literature/<category>/pdf/SurnameYear - Full Title.pdf`, following the naming rule and the
category list in `docs/README.md`. A compound surname keeps its spaces, and a colon in the title
becomes ` - ` in the file name, because Windows cannot store it. Update that index in the same
pass: the total in the prose, the row in the category table and the bullet in the section all move
together, and changing only the bullets leaves two numbers that contradict the list underneath them.

### 3. Record where the file came from

```bash
make literature-provenance
```

This rereads every PDF, works out whether it came from arXiv, IEEE, Elsevier, a government site or a
repository, and rewrites `09-library-provenance.csv`. The evidence column carries what decided the
call, so one row can be argued with without distrusting the rest.

### 4. Give it a locator

```bash
make literature-trace
```

This asks OpenAlex for a DOI or an arXiv identifier and rewrites `10-library-trace.csv`. An
identifier is the better locator because it resolves to the item itself rather than to a page that
may reorder tomorrow.

### 5. Add the row to `04-included.csv`

This is the only step I write by hand. One row, with these columns:

`n, source_file, title, first_author, year, year_status, doi, bib_key, found_by_search, search_ids,
provenance, anchors, notes`

`year_status` is one of four values, and each is held to its own evidence:

| Value | Means | What the check wants |
|---|---|---|
| `in_window` | published 2022 or later | nothing more |
| `foundational` | earlier, and introduces or defines the method, measure or concept it is cited for | `notes` saying what it defines; being old or well known is not enough |
| `not_subject_to_window` | a statute or an official release | `notes` saying which; this escape hatch may not be used silently |
| `outside_window` | earlier, with no foundational claim | a stated reason in `notes` |

`found_by_search` is `yes` only if one of the nine strings actually returned the work. The check
tests that against the stored responses, so a hopeful `yes` fails the build. If the work was reached
by reading or citation chaining, it is `no`, and that is the honest answer for most of the review.

### 6. Give it a trace in `06-web-location.csv`

Every included work needs a row here, not only the ones without a DOI. Of the 35 works in the record,
29 carry `trace_kind: registry` and 6 carry `trace_kind: web`; the six are the ones whose entry is a
news page or an agency release rather than a paper. A web row carries the engine, the exact query,
the run date, the URL and the evidence that the page is the right work.

A URL on its own is a summary, not a trace: without the engine and the query, re-running the search
is impossible and nobody can tell whether the page was the search result or the eighth link under it.

### 7. Rebuild the screening log

```bash
uv run python scripts/literature_screening.py
```

This rewrites `03-screening-log.csv` with one row per PDF in `docs/`, saying for each whether the
review relies on it and, where it does not, why not. A new row takes its title from the file name.
When the title has a colon, write it back in the `title` column; later runs keep it. A work that is held and not cited gets a row
saying exactly that. The script does not decide eligibility, and the distinction matters: a paper
read for background was not screened out for failing a criterion.

### 8. Check it against the registries

```bash
make literature-match
```

This rewrites `05-openalex-match.csv` with a verdict for each included work. Read the verdicts rather
than only the exit status. A title matcher can attach the DOI of a different paper that shares a
phrase, and that has happened here once already.

### 9. Export the bibliography

```bash
uv run python scripts/refresh-references.py
```

This rebuilds `references.bib` from the Zotero library. It needs Zotero running with its local API
and Better BibTeX installed; it exits non-zero and leaves the file untouched rather than writing a
partial bibliography.

### 10. Move the counts and the figure

```bash
make literature-figure
```

This rebuilds the flow figure and the process diagram from the logs, so no number on either is typed
by hand. Then run the check below and paste into `01-method.md` whatever phrase it asks for.

### 11. Run the check

```bash
make literature-check
```

Nothing is added until this passes. Its output is also the record of what changed, so it belongs in
the commit message.

### 12. Cite it in the chapter

Only now add the citation, through Zotero in the shared document, and re-render the bibliography
field there. Doing this before step 11 puts a citation in the chapter for a work the record does not
yet carry.

## If the work came from a new search string

The nine strings are not typed into a log; they are the `SEARCHES` list at the top of
`scripts/literature_search.py`, and `02-search-log.csv` is generated from the responses those strings
returned. A new string is a new tuple there — search id, the topic it supplies, and the exact query:

```python
(("S10", "inclusion-aware aggregation", '"federated learning" "inclusion-aware"'),)
```

Then `make literature` runs every string against OpenAlex and Crossref, stores one response per
search under `raw/<search_id>.json`, and rewrites `02-search-log.csv` from those files. Because the
log is written from the responses rather than beside them, a string that was never run cannot appear
in it, and a stored response with no logged row fails the check.

Keep the design rule while adding one: one string per section of the review. S7 and S8 were missing
from the first run, which left the heterogeneity and personalization sections with no search behind
them, and that is the failure this rule exists to prevent.

## What this does not do

- It does not decide eligibility. The included set is the works the chapters actually cite.
- It does not screen. The records the strings returned are stored, not read one at a time.
- It does not make the review systematic. `01-method.md` says so in its own words, under "What this
  record does not claim".
