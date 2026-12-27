# 05. Data Pipeline (module `data`)

Source: Ch3 3.3 to 3.3.3, Table 3.1, Appendix A, `data-check/` scripts, EDA prompt of Dec 17.

## From the workbooks to the station files

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    RAW(["31 workbooks<br/>data/raw/"])
    READ["1 Read every block<br/>data/ingest.py"]
    FIX(["Recorded decisions about typos<br/>corrections.yaml"])
    CLEAN["2, 3 Clean, set month and year<br/>data/clean.py, data/relabel.py"]
    WINDOW["4 Keep 2024 and 2025<br/>data/window.py"]
    LABEL["5, 7 Give each month a level<br/>data/labels.py, data/splits.py"]
    FEATURE["6 Inputs from earlier months only<br/>data/features.py"]
    CLIENT["8 One folder per station<br/>data/clients.py"]
    OUT(["47 station folders, and all stations<br/>together for validation and test"])
    REPORT(["9 T-data-1, T-data-2, T-data-3<br/>ambagai data report"])
    CHECKS["10 Counts compared with the thesis<br/>data/checks.py"]
    LOG(["cleaning_log.md"])
    QUALITY(["Odd cells, listed and not changed<br/>quality_report.md"])

    RAW --> READ
    READ -->|"753 blocks, 35,391 cells"| CLEAN
    FIX --> CLEAN
    CLEAN --> WINDOW
    WINDOW -->|"729 blocks, 34,263 cells"| LABEL
    LABEL -->|"12,133 months with a level"| FEATURE
    FEATURE --> CLIENT
    CLIENT --> OUT
    LABEL --> REPORT
    CLIENT --> CHECKS
    CHECKS --> LOG
    WINDOW --> QUALITY

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class FIX,QUALITY later
```

Read it from the top; the numbers are the stages of the table below, and the counts on the arrows are what `ambagai
data build` finds. The 12,133 months are 8,009 for training, 2,058 for validation and 2,066 for testing. The checks
look at the output of every stage, not only at the last one. Yellow boxes were added after the original plan
([16](16-traceability.md#how-to-read-the-diagrams)).

## Stages

| Stage | Module | Input | Output |
|---|---|---|---|
| 1. Ingest | `data/ingest.py` | `data/raw/*.xlsx` (31 files) | `interim/cells.parquet`: file, sheet, band, row0, col0, header, med_label, station, allocation_raw, distributed_raw, registered_raw, stock_balance_raw |
| 2. Clean | `data/clean.py` | cells | typed numerics, `is_blank_*`, `is_zero_*`, `out_of_stock`, `refused`, trimmed station names, `station_id` |
| 3. Relabel years | `data/relabel.py` | clean | `year`, `month` per row; misspellings fixed; band relabels applied |
| 4. Window | `data/window.py` | relabelled | rows in Jan 2024 to Dec 2025, one row per (station, medicine, month) |
| 5. Label | `data/labels.py` | window | `y` in {0, 1, 2} or missing, with `label_reason` (labelled, no_history, blank_current, zero_excluded) |
| 6. Features | `data/features.py` | labelled | one row per target (station, medicine, month) with lagged features; flat and sequence views |
| 7. Split | `data/splits.py` | features | `split` in {history, train, val, test} by target month |
| 8. Clients | `data/clients.py` | split | 47 client datasets (`processed/clients/<station_id>/{train,val,test}.parquet`), pooled val and test sets |
| 9. Characterize | `data/characterize.py` | clients | per-station table for RQ2 (see below) |
| 10. Checks | `data/checks.py` | every stage | assertions; cleaning log listing every check, including checks that found nothing |

Each stage writes Parquet plus a small JSON manifest (row counts, config hash, input hashes) so later
stages can skip work when nothing changed. `ambagai data build` runs the chain.

Each build also writes a log (chapter 12, "Event log"): why each stage ran or was reused, how many rows went in,
how many were left out and for which reason, down to the training rows per station. The numbers add up from the
workbooks to the station files. `labels_by_station_and_medicine` says why a station or a medicine has few rows.
A reused stage is described from its files, so the log of any build explains the data on the disk. The cleaning
log stays the list of checks. A change to `data/stage_events.py`, which only writes the log, builds nothing again.

Superseded reference outputs: `reference/data-check-outputs/tiers.txt`, `station_zero_share.txt`,
`demand_levels.txt`, `surge.txt` and `label_rules.txt` come from older windows or label rules (for example
tier shares 0.880 / 0.794 / 0.477). Do not use them as regression targets; use the expected counts below,
`ch3_current_rule.py` for tiers and `reference/ch3_labels_now_output.txt` for labels.

## 1. Ingestion rules (port from `parse_blocks.py`)

- Layout: year bands of 12 month blocks, 9 columns per block. A block starts where a cell reads
  "Name of BHS"; the month-year header is two rows above, the medicine label one row above; station rows
  follow until a blank name. Columns inside a block (offsets from the block's first column):
  station `+0`, allocation `+2`, distributed `+4`, registered `+6`. Confirm the stock balance offset
  when porting (Appendix A lists Stock Balance as a fourth field).
- Find blocks by every "Name of BHS" cell, not by parsing header text, so misspelled headers are not lost.
- Read the month from the block's position in its band; read the year from the header unless relabelled.
- Medicine name comes from the file name (`Captorpil 25mg` stays as the file is named; display name can be
  corrected in `medicine_groups.csv`).
- Every block lists 47 stations; assert this.

## 2. Cleaning rules

- Keep blank and zero apart for every numeric field (Ch3 3.3).
- `out_of_stock = 1` where the distributed cell holds "Out of Stock" text; keep the original text.
- `refused = 1` for "Refused" or "Refuse" (3 cells).
- Flag the Metformin 500 mg May 2025 block where distributed equals registered at about 40 stations
  (spreadsheet artefact; distributed is not used for labels or features).
- Flag Telmisartan 40 mg October 2025 registered blank. Blank registered counts become missing, never zero.
- Station names: trim spaces, map to a stable `station_id` from `data/reference/station_ids.csv`
  (47 rows; two station-name groups cover two and four stations respectively, so the station name is
  the id, not the barangay).

## 3. Year relabel table

| File | Band | Header says | Use | Reason (App A) |
|---|---|---|---|---|
| Captorpil 25mg | 2 | 2024 | 2025 | January values equal first band's December at all 47 stations; bands are not copies (115 of 564 station-months differ) |
| Gliclazide 80mg | 2 | 2024 | 2025 | Opens at 313 against a December total of 285, 101 to 135 units above band 1 every month |
| Amlodipine 10mg | 2 | 2026 | 2026 (as written) | Falls outside the window; partner asked to confirm |

Misspellings: "Janaury 2025" (Losartan 100 mg) and "Otober 2024" (Simvastatin 40 mg).

## Expected counts (assert these)

| Check | Expected | Source |
|---|---|---|
| Raw blocks / cells, all years | 753 / 35,391 | App A |
| Raw cells by header year 2024 / 2025 / 2026 | 18,048 / 16,215 / 1,128 | App A |
| Window blocks / cells | 729 / 34,263 | App A, `ch3_current_rule.py` |
| Stations / medicines | 47 / 31 | App A |
| Distributed numeric / Out of Stock / Refused | 31,934 / 2,326 / 3 | App A |
| Out of Stock with positive allocation | 2,323 | App A |
| Allocation numeric / positive share | 34,263 / 71.1% | App A |
| Distributed equals allocation (both numeric) | 31,888 of 31,934 | App A |
| Registered zero where allocation zero | 9,880 of 9,913 | App A |
| Registered numeric / positive in window | 34,213 / 24,317 (71.0%) | App A (Dec 25) |
| Blank or non-numeric registered in window | 50 | `reference/ch3_labels_now_output.txt` |
| Aspirin 80 mg last month / Amlodipine 10 mg first month | Sep 2025 / Jan 2025 | Ch3 Table 3.1, App A |
| Tier zero-allocation ranges | high 16 stations 6.4% to 18.0%; medium 15 stations 18.2% to 25.4%; low 16 stations 27.7% to 91.6% | Ch3 3.3.4 |
| Tier pooled supplied shares | 0.878 / 0.791 / 0.469 | Table 3.2 |
| Station zero-allocation share min / median / max | 6.4% / 20.3% / 91.6% | App A, `noniid.txt` |
| Records with no allocation, two stations (names withheld) | 47 of 729 / 668 of 729 | Ch1 1.2 |

## 4. Demand labels (Ch3 3.3.1, 3.3.2)

### How a month gets its level

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    X["Count of this month, X<br/>one station, one medicine"]
    BLANK{"Is the cell<br/>blank?"}
    ZERO{"Is it 0?"}
    HISTORY{"6 or more positive months<br/>in the 12 before?"}
    COMPARE{"X beside M, the middle<br/>value of those months"}
    NONE(["No level<br/>and not a target"])
    FLAG(["No level, but later months<br/>see it as not supplied"])
    BELOW(["Below usual"])
    USUAL(["Usual"])
    SURGE(["Surge"])

    X --> BLANK
    BLANK -->|"yes"| NONE
    BLANK -->|"no"| ZERO
    ZERO -->|"yes"| FLAG
    ZERO -->|"no"| HISTORY
    HISTORY -->|"no"| NONE
    HISTORY -->|"yes"| COMPARE
    COMPARE -->|"under 0.7 x M"| BELOW
    COMPARE -->|"0.7 to 1.5 x M"| USUAL
    COMPARE -->|"over 1.5 x M"| SURGE
```

Follow one month from the top. Only months of 2025 are targets, and 2024 serves as history. January to August are for
training, September and October for validation, November and December for testing. The rules are Ch3 3.3.2 (Eq 3.3 and
3.4), in `data/labels.py`; the formulas follow.

Reference allocation (Eq 3.1, 3.2):

```
R(s, m, t) = P(s, m, t)
G(s, m, t) = R(s, m, t) - A(s, m, t)
```

The estimated requirement R is the registered patient count P, because one patient is assumed to need
one box for 30 days. The gap G is that requirement minus the allocation A: if P is 40 and A is 30, then
G = 40 - 30 = 10 boxes short; if A is larger than P, G comes out negative.

Median of the previous 12 months (Eq 3.3):

```
M(s, m, t) = median { X(s, m, t - k) : k = 1..12, X(s, m, t - k) > 0 }
```

Take the 12 months before month t for the same station and medicine, keep only the months whose value X
is above zero, sort them, and take the middle value (the average of the two middle values when the count
is even). X is the configured label series (`labels.series`): registered patients P by default, or
allocation A when switched in (Ch3 3.3.2, Table 3.3).

Demand level (Eq 3.4, as written on Dec 25):

```
y = below usual   if 0 < X(t) < 0.7 * M
y = usual         if 0.7 * M <= X(t) <= 1.5 * M
y = surge         if X(t) > 1.5 * M
y = no label      if X(t) = 0  or  N(t) < 6
```

N(t) is how many of the previous 12 months have a value above zero. Compute the two cut-offs 0.7 times M
and 1.5 times M. A positive month under the lower cut-off is below usual, over the upper cut-off is surge,
and anything from the lower cut-off up to and including the upper cut-off is usual. A month whose value is
zero, or whose previous 12 months hold fewer than 6 positive months, gets no label. With M = 20, the
cut-offs are 0.7 x 20 = 14 and 1.5 x 20 = 30.

Rules:

- A month needs at least 6 months with a positive value among the previous 12 (`labels.min_positive_history = 6`,
  Yash Dec 20); otherwise it has no label. Count these per split and report them.
- A month whose current value X is 0 is not supplied: it gets no label and is not a target
  (`labels.zero_current = exclude`, Yash Dec 20). Its not-supplied status still enters later targets'
  inputs through the `not_supplied_lag1..3` flags. Raw data note: registered reads 0 in 9,915 of the 35,391
  raw cells, 9,896 of them with allocation also 0 (in the window: 9,880 of the 9,913 zero-allocation cells).
- A blank current value is never labelled.
- The previous 12 months may reach into 2024; months before January 2024 do not exist, so early 2024 months
  have short histories. 2024 months are history only and are never targets under the Ch3 split.
- Sensitivity variants recompute labels with `upper_ratio` 1.3 and 2.0 (lower ratio stays 0.7).

Reference figures computed on Dec 20 with `reference/ch3_labels_now.py` (Ch3 split, Ch3 thresholds):

| Variant | Train n | Val n | Test n | Train below / usual / surge |
|---|---|---|---|---|
| **registered, min 6, zero excluded (default after Yash's Dec 20 answers)** | 8,009 | 2,058 | 2,066 | 1.5% / 84.8% / 13.7% |
| allocation, min 6, zero excluded (same rules, other series) | 8,013 | 2,094 | 2,068 | 1.1% / 90.0% / 8.8% |
| registered, min 1, zero excluded (Ch3 text as written) | 8,508 | 2,120 | 2,115 | 1.6% / 85.2% / 13.2% |
| registered, min 1, zero labelled (literal Eq 3.4) | 8,762 | 2,171 | 2,171 | 4.4% / 82.7% / 12.9% |

Val and test shares for the default: below usual 1.1% / 1.5%, usual 85.7% / 85.3%, surge 13.2% / 13.2%.

These match `data-check/scripts/ch1_class_shares.py` (Dec 25), which Ch1 1.4 quotes: about 14% surge and
about 1% below usual over 2025 (all 2025: 12,133 labelled, 13.5% surge, 1.4% below usual). Of the 17,343
station-medicine-months in 2025, 5,210 get no label: 4,428 zero (not supplied), 733 with fewer than 6
positive months, 49 blank. Ten stations have no below-usual month in 2025 and 31 have fewer than five;
in the training months alone, 14 stations have none. Months without a label are left out of training and
scoring in every split (Ch3 3.3.2).

## 5. Features (Ch3 3.3.3)

For target month t of station s and medicine m, only months t - 1 and earlier are used. Registered and
allocation features are both always included, whichever series sets the label (Yash Dec 20: the two are
related in the data).

| Feature | Definition | Config |
|---|---|---|
| `p_lag1` | P(t - 1) | `lag1_registered` |
| `p_mean3`, `p_mean6` | mean of P over t - 3..t - 1 and t - 6..t - 1 (available months only) | `mean_registered_windows` |
| `p_med12pos` | median of positive P over t - 12..t - 1 | `median12_positive_registered` |
| `p_std12` | standard deviation of P over t - 12..t - 1 | `std12_registered` |
| `a_lag1` | A(t - 1) | `lag1_allocation` |
| `g_lag1` | G(t - 1) = P(t - 1) - A(t - 1) | `lag1_gap` |
| `zero_alloc_lag1..3` | 1 if A = 0 in t - 1, t - 2, t - 3 | `zero_allocation_flags_months` |
| `oos_lag1..3` | 1 if out of stock in t - 1, t - 2, t - 3 | `out_of_stock_flags_months` |
| `not_supplied_lag1..3` | 1 if the label series was 0 (not supplied) in t - 1, t - 2, t - 3 | `not_supplied_flags_months` (Yash Dec 20) |
| `level_lag1..W` | one-hot of y(t - k) with a fourth "no level" category | `historical_levels_months` |
| `month_of_year` | calendar month of t | `calendar_month` |
| `medicine` | one-hot of 31 medicines | `medicine` |
| `group` | one-hot of 5 therapeutic groups | `therapeutic_group` |
| `missing_*` | indicator per lagged numeric field when its source is blank or before Jan 2024 | `missing_fill` |

Two views of the same rows:

- **flat** (MLP): one vector per target.
- **sequence** (LSTM): `W` time steps (W = `input_window`), each step holding that month's P, A, G, flags
  and level one-hot, plus static features (medicine, group, calendar month of t) repeated or concatenated
  after the LSTM. `ASSUMPTION`: static features are concatenated to the last hidden state.

Scaling defaults to `log1p` of counts (P, A, means, medians, std) and a signed log for G, so no statistics
are pooled across clients. `client_zscore` and `global_zscore` exist for comparison; `global_zscore` is
flagged in logs as using pooled statistics.

## Therapeutic groups (`data/reference/medicine_groups.csv`, confirmed by Yash on Dec 26, 2026)

| Group | Medicines (file names) |
|---|---|
| Antihypertensives (14) | Amlodipine 5mg, Amlodipine 10mg, Captorpil 25mg, Carvedilol 6.25mg, Carvedilol 12.5mg, Clonidine 75mcg tab, Clonidine 150mg, Losartan 50mg, Losartan 100mg, Losartan + HCTZ 50 12.5mg, Losartan 50mg + Amlodipine 5mg, Metoprolol 50mg, Metoprolol 100mg, Telmisartan 40mg |
| Statins (7) | Atorvastatin 20mg, Atorvastatin 40mg, Atorvastatin 80mg, Rosuvastatin 10mg, Rosuvastatin 20mg, Simvastatin 20mg, Simvastatin 40mg |
| Oral antidiabetics (6) | Dapagliflozin 10mg, Glibenclamide 5mg, Glicla 60mg, Gliclazide 30mg, Gliclazide 80mg, Metformin 500mg |
| Antiplatelets (2) | Aspirin 80mg, Clopidogrel 75mg |
| Antianginals (2) | ISMN 30mg, Trimetazidine 35mg |

## 6 to 8. Splits and clients

- Target months: train Jan to Aug 2025, validation Sep to Oct 2025, test Nov to Dec 2025; 2024 is history only.
- The same splits are used for every approach and scenario (Ch3 3.3.3).
- Each station's training set is all its labelled training targets across medicines. n(s) = number of
  training rows at station s (used in Eq 3.6, 3.7, 3.15). Reference: min 18, median 191, max 231 under
  the default label variant; no station has zero training rows.
- Pooled validation and test sets keep `station_id` so per-station and per-tier metrics can be computed.

## 9. Client characterization (Ch3 3.3.3, RQ2)

Per station: usable labelled observations per split, zero-allocation share, zero registered-count share,
demand-level distribution per split, coefficient of variation of P, number of excluded observations by
reason, medicines supplied at least once, tier. Output `results/tables/client_characterization.csv` and a
Markdown version, plus class shares per split (Ch3 3.5 asks for these before the comparison).
