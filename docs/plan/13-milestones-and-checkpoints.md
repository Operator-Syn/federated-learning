# 13. Milestones, Checkpoints and Acceptance Criteria

Two calendars run side by side:

- **Chapter 4 schedule** (official): 17 weeks, January 18 to May 14, 2027; implementation Weeks 6 to 9,
  evaluation Weeks 10 to 15, defense Week 16, revisions Week 17.
- **Early track** (`ASSUMPTION`, suggested, revised Dec 25): December 26, 2026 to January 17, 2027, so Yash has initial
  results before the semester starts. The early dates are targets, not commitments.

Runs before Week 10 (M4 and M6) are early, initial results. The runs reported in the thesis are the
Week 10 to 15 runs (M7 to M9), which is when Ch4 Table 4.1 schedules the evaluation.

Each milestone ends with a checkpoint: a short review where the acceptance criteria are checked and the
result is written in `docs/decisions.md`.

## Overview

### Where the milestones stand

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    M0["M0 Scaffold: done"]
    M1["M1 Data: done"]
    M2["M2 Availability, timing: done"]
    M3["M3 Models, rounds: done"]
    M4["M4 Measures, checks 1 and 2,<br/>tuning, Experiment 1: passed<br/>on the small version"]
    M5["M5 Three mechanisms, floor,<br/>checks 3 and 4: done"]
    M6["M6 Statistics, Experiments 2<br/>and 3: passed on the small version"]
    M7["M7 Experiments 1 to 3 as one:<br/>passed on the small version"]
    M8["M8 Sensitivity runs and their<br/>table: passed on the small version"]
    M9["M9 Final tables and figures:<br/>passed on the small version"]
    M10["M10 Test run at real stations"]
    M11["M11 Open-source readiness,<br/>when Yash says so"]
    FULL(["Full runs on Yash's laptop:<br/>Experiments 1, 2 and 3,<br/>then the sensitivity runs"])
    FREEZE(["Final freeze: last numbers,<br/>archive, tag v1.0-results"])

    M0 --> M1
    M1 --> M2
    M2 --> M3
    M3 --> M4
    M4 --> M5
    M5 --> M6
    M6 --> M7
    M7 --> M8
    M8 --> M9
    M9 --> M10
    M10 --> M11
    M11 -->|"when all milestones<br/>are done"| FULL
    FULL -->|"every number<br/>in the thesis"| FREEZE

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class FULL,FREEZE,M10,M11 later
    classDef planned stroke-dasharray:5 4
    class M10,M11,FULL,FREEZE planned
```

Read it from the top; state of January 2, 2027. Dashed boxes are planned. Yellow marks what was added after the
original plan: M10, M11, and the full runs on Yash's laptop with the freeze after them, while only small versions run
elsewhere. No milestone waits for the full runs, and the numbers of a small version are no results
([below](#small-versions-and-full-runs)). The full runs start when all milestones are done (Yash, January 2, 2027), and [the
final freeze](#the-final-freeze-after-all-milestones) is the last step. M11 starts when Yash says so and is not part of the
thesis. One task of it, the Python package, waits for the thesis results and may come after the freeze
([its tasks](#m11-open-source-readiness-when-yash-says-so)).

| Milestone | Early track | Ch4 weeks | Objective and RQ | Gate |
|---|---|---|---|---|
| M0 Scaffold | Dec 26 to Dec 27 | before W1 | all | CP0 |
| M1 Data pipeline | Dec 28 to Jan 3 | W2 to W5 | SO2, RQ2 | CP1 |
| M2 Availability and timing | Jan 4 to Jan 5 | W2 to W5 | SO2, RQ2 | CP2 |
| M3 Models, training, native engine, baseline | Jan 6 to Jan 9 | W6 to W7 | SO3 | CP3 |
| M4 Metrics, logging, checks 1 and 2, tuning, pilot, first Exp 1 | Jan 10 to Jan 17 | W7 to W8 | SO3, SO4(a), RQ3 | CP4 = initial results 1 |
| M5 Adapted mechanisms and floor, checks 3 and 4 | Jan 18 to Jan 31 (with the Obj 1 review) | W1 to W2 review, W8 to W9 build | SO1, SO3, RQ1 | CP5 |
| M6 Runner, statistics, reporting; first Exp 2 and Exp 3 | Feb 1 to Feb 14 | W9 | SO4(b), SO4(c), RQ4, RQ5 | CP6 = initial results 2 |
| M7 Full Experiments 1 to 3 | | W10 to W12 | SO4(a)(b)(c), RQ3 to RQ5 | CP7 |
| M8 Sensitivity runs and robustness | | W13 to W14 | SO4(c), RQ5 | CP8 |
| M9 Freeze, final tables and figures, writing support | | W15 | all | CP9 |
| M10 Real deployment and test run | | after CP9, not in the Ch4 calendar | none (not a thesis result) | CP10 |
| M11 Open-source readiness | | when Yash says so, not in the Ch4 calendar | none (not a thesis result) | CP11 |

## Small versions and full runs

Added on December 27, 2026 (Yash). The cloud computer runs small versions only; the full sets run on Yash's laptop
(`docs/run-experiments.md`). A milestone does not wait for them:

- An acceptance point that needs a full set passes when its **small version** has run without an error and gives every
  table, figure and file the full set gives, except those that need all seeds, such as `results/tau.json`. For
  Experiment 1 the small version is all 8 scenarios with 2 of the 10 seeds.
- Such a point is marked **passed on the small version** in `docs/decisions.md`, never just "passed", and its full set
  goes on the list below.
- Numbers of a small version are not results. They are marked as a trial, kept apart (`results/<name>/trial/` or outside the
  repository), and not used to choose or conclude anything. Later code may use them to show that it works.
- The issue of a full set stays open until the full set is in.
- The full sets come after all milestones (Yash, January 2, 2027: "I don't plan on making any official full runs until all
  milestones are done"). So CP9 passes on the small version too, and no checkpoint waits for the list below.
- The list has to be empty before [the final freeze](#the-final-freeze-after-all-milestones), because every number in the thesis
  comes from a full set.

### Full runs still owed

They start when all milestones are done, all from one version of the code: one pull before the first, and no other until the last
is checked ([steps](../run-experiments.md#when-the-full-runs-start)).

| Full set | Runs | Issue | Small version | What waits for it |
|---|---|---|---|---|
| Experiment 1: baseline, 8 scenarios, 10 seeds | 80 | #97 | 16 runs (seeds 0 and 1), Dec 27, 2026 | `results/tau.json`, so every time to threshold in Experiment 3 and in the sensitivity runs that repeat it (`surge13` and `surge20` make a tau of their own); the Experiment 1 numbers of the thesis; the baseline of Experiment 3, when Experiment 2 picks K = 10 |
| Experiment 2: 39 configurations, 10 seeds, and perhaps some more past the edge of the grid | 390 | #98, #92 | 78 runs (seeds 0 and 1) and 10 past the edge, Dec 30, 2026 | `results/exp2_choice.json`, so the mechanism, K and floor of Experiment 3; the Experiment 2 numbers of the thesis |
| Experiment 3: the chosen mechanism and the baseline, 8 scenarios, 10 seeds | 80 when Experiment 2 picks K = 10, otherwise 160; about 25 to 45, or 50 to 90 minutes on the cloud computer | #99 | 64 runs (seeds 0 and 1), Dec 30, 2026: RBCS-F in all 8 scenarios, F3AST and E3CS in 4 | the answer to RQ5: T-exp3-verdict and the other tables and figures of Experiment 3; the main run that the sensitivity runs are held against. It needs `results/tau.json` and `results/exp2_choice.json` first |
| The seven sensitivity variants: Experiment 3 with one change each, both approaches, 8 scenarios, 10 seeds | 1,120, or 1,140 when Experiment 2 does not pick K = 10; about five to seven hours on the cloud computer | #100, #154 | 224 runs (seeds 0 and 1), Jan 2, 2027: RBCS-F in all 8 scenarios for every variant | T-sens, so whether the answer to RQ5 holds; the results part of `docs/thesis-additions/noisy-sensitivity-run.md`. It needs Experiments 1 to 3 first, from the same code ([steps](../run-experiments.md#the-sensitivity-runs)) |

On the cloud computer, with 4 cores and three runs at a time, a run took 69 seconds on average, so the 390 are about
two and a half hours there. Experiment 2 can start without tau: it chooses by participation and validation balanced
accuracy. On January 1, 2027, the small versions ran once more from a new clone for checkpoint CP6, 124 runs in all.
The three together are also the rerun of M7 (#119): one pull, then all three, then `ambagai results all` and
`ambagai results verify` ([steps](../run-experiments.md#all-three-experiments-one-after-the-other)).
Each milestone that passes on a small version adds its line here, and the line goes when the full set is checked and
in `results/`.

## M0 Scaffold

Deliverables: repository per `03-tech-stack-and-repo-layout.md`; `pyproject.toml`, lock file; `.gitignore`
covering data and runs; config schema with every key of `04-config-reference.md` and its default; YAML
loader with overrides; registries; CLI skeleton (`data build`, `run`, `exp`, `results check|collect|report`);
pytest and ruff wired into pre-commit; CI (GitHub Actions or local `make check`) running tests on fixtures.

CP0 acceptance:
- [ ] `ambagai --help` lists the commands.
- [ ] `ambagai config show --experiment exp1` prints the resolved config with no unknown keys.
- [ ] Invalid values (for example `fl.K = 0`, unknown mechanism) fail validation with a clear message.
- [ ] `git status` shows no data files tracked; a test asserts `.gitignore` covers `data/raw`.

## M1 Data pipeline (Objective 2)

Deliverables: stages 1 to 10 of `05-data-pipeline.md`; reference files (`station_ids.csv`,
`medicine_groups.csv`, `year_rules.yaml`); cleaning log; client characterization table; label variants
switchable by config.

CP1 acceptance:
- [ ] Every count in "Expected counts" is asserted and passes.
- [ ] The default label variant reproduces `reference/ch3_labels_now_output.txt` (train 8,009, val 2,058,
      test 2,066 under registered / min 6 / zero excluded), and the allocation variant with the same rules
      reproduces its row (8,013 / 2,094 / 2,068).
- [ ] Leakage test: shifting any month t value changes no feature of target month t, only of later targets.
- [ ] 47 client folders exist; every station has at least one training row; pooled val and test keep `station_id`.
- [ ] Class shares per split and excluded counts per split are written (Ch3 3.3.2, 3.5).
- [ ] Both label series run from config; registered is the default (Ch3 3.3.2) and the allocation variant reproduces its reference row.
- [ ] Per-station counts of below-usual months match `data-check/out/ch1_class_shares.txt` (10 stations with none in 2025; 14 in training months).

## M2 Availability and timing (Objective 2)

Deliverables: `availability/` (tiers, S0 to S4, Markov) and `timing/` (draws, d(s), D, round duration).

CP2 acceptance:
- [ ] Tier sizes 16/15/16, ranges and pooled probabilities match Ch3.
- [ ] Over 10,000 simulated rounds, each scenario's observed availability matches its probabilities
      (unit tests), S3 mean outage length matches L within 10%.
- [ ] Log-normal 95th/5th percentile ratio is about 12 before clipping; clipped values lie inside the percentiles.
- [ ] Same seed gives the same matrices; changing the mechanism does not change them.

## M3 Models, training, native engine, baseline (Objective 3)

Deliverables: MLP and LSTM; local trainer; class weights; centralized trainer; native round loop with the
baseline selector and FedAvg; run folder writer.

CP3 acceptance:
- [ ] A 150-round baseline run under S2 completes and writes a full run folder.
- [ ] Re-running the same seed gives identical `rounds.parquet` and final parameter hash.
- [ ] K = 47 under S0 selects all stations every round; empty-round carry-over is tested.
- [ ] Round durations follow the rule in `06-availability-and-timing.md` on a hand-made case.

## M4 Metrics, checks 1 and 2, tuning, pilot, first Exp 1 (initial results 1)

Deliverables: metrics and summaries; validation checks 1 and 2; tuning run and frozen settings; T pilot
(baseline only, S0, K = 10); Experiment 1 with 10 seeds; tau.

CP4 acceptance:
- [ ] Check 1 and check 2 reports exist and pass (or deviations are explained and accepted by Yash).
- [ ] Tuning table exists; chosen E, lr, hidden layers, window and T are recorded in `docs/decisions.md`.
- [ ] `timing.median_bandwidth` is set from the chosen model and E (T-EXP-02b) before the first Exp 1 run, and recorded in `docs/decisions.md`.
- [ ] Exp 1 tables T-exp1 and figures F-1, F-2, F-3 for the baseline exist; `results/tau.json` written. (Needs a full
      set: see "Small versions and full runs".)
- [ ] Yash reviews the first numbers (class shares, BA levels, participation by tier).

## M5 Adapted mechanisms and floor (Objectives 1 and 3)

Deliverables: `docs/mechanism_review.md` (five criteria per mechanism with page references); F3AST with
Eq 3.7 to 3.14; floor wrapper (Eq 3.12); RBCS-F and E3CS from their papers; Flower engine (built early, in M3, on Dec 26);
validation checks 3 and 4.

CP5 acceptance:
- [ ] rho = 0 reproduces each published mechanism's selection exactly (tested).
- [ ] Floor guarantees (a), (b), (c) in `07-selection-and-aggregation.md` pass on synthetic availability.
- [ ] Check 3: zero floor violations when at most K stations are behind.
- [ ] Check 4 report shows the expected behaviour of each implemented mechanism.
- [ ] Yash records which mechanism is used for Experiments 2 and 3 (or chooses to run Exp 2 for all three).

Passed on December 29, 2026: Yash chose all three for Experiment 2. The evidence is in `docs/decisions.md`.

## M6 Runner, statistics, reporting; first Exp 2 and Exp 3 (initial results 2)

Deliverables: experiment planner with resume; statistics module; reporting; Exp 2 pilot (each adapted mechanism, S2,
K = 10, rho = 0.10, needs M5); Exp 2 (13 configurations for each of the three mechanisms, 39 in all, 10 seeds) and
Exp 3 (8 scenarios, both approaches, 10 seeds) on the chosen settings, with the baseline rerun at the chosen K if it is not 10.

CP6 acceptance:
- [x] `ambagai results check` passes for Exp 1 to 3. (Passed on the small version.)
- [x] Exp 2 pilot runs exist and are reused as the (K = 10, rho = 0.10) cell of each mechanism in T-exp2. (Passed on the
      small version.)
- [x] T-exp2 with feasibility against the participation target and the chosen configuration; grid-edge rule applied if needed.
      (Passed on the small version.)
- [x] Exp 3 baseline runs use the chosen K (Exp 1 runs reused only when K = 10). (Passed on the small version.)
- [x] T-exp3 with CI, Wilcoxon p, Holm adjusted p and the outperform verdict per scenario; F-4, F-5, F-6 produced. (Passed on
      the small version. The time to tau in F-6 needs the full Experiment 1.)
- [x] Holm and Wilcoxon wrappers tested against statsmodels and SciPy. (Passed.)

Passed on January 1, 2027, on the small versions. The evidence is in `docs/decisions.md`. The full runs are still owed and hold
nothing up ([the list](#full-runs-still-owed)).

## M7 Full Experiments 1 to 3 (Ch4 Weeks 10 to 12)

Rerun Experiments 1 to 3 from a clean checkout with frozen settings (after any decision changes from
CP4 to CP6).

CP7 acceptance:
- [x] All result tables regenerated from run folders with one command. (Passed on the small version: `ambagai results all`.)
- [x] Numbers in `results/` match the run folders' summaries. (Passed on the small version: `ambagai results verify`.)

Passed on January 2, 2027, on the small versions, checked at 112525e. The evidence is in `docs/decisions.md`. The rerun with the
full sets is still owed and holds nothing up ([the list](#full-runs-still-owed)).

## M8 Sensitivity (Ch4 Weeks 13 to 14)

Seven variants of Experiment 3: the five of Ch3 3.5.5 and two levels of noise between rounds (T-EXP-12). Each runs, is checked and gives its
tables with one command ([how](11-experiments.md#how-a-variant-is-run)), and `ambagai results all` holds them against Experiment 3
([picture](11-experiments.md#the-robustness-table)).

CP8 acceptance:
- [x] Robustness table T-sens. (Passed on the small version: `ambagai results all`.)
- [x] Any finding whose direction flips is listed for the discussion chapter. (Passed on the small version: T-sens-flips.)

Passed on January 2, 2027, on the small version, made at 493c1e7. The evidence, and what it cannot show, is in `docs/decisions.md`. The full set is
owed and holds nothing up ([the list](#full-runs-still-owed)).

## M9 Freeze (Ch4 Week 15)

Tag the repository (`v1.0-results`), archive the run summaries (not raw data), export tables and figures
in thesis style, write a short `results/README.md` mapping each table and figure to its Ch3 metric and RQ.

Since January 2, 2027 the milestone has two parts, because the full runs come after all milestones. The first is everything that
makes, maps, archives and traces the results, built and tried on the small version, and CP9 is judged on it. The second is the
final numbers, their archive and the tag, under the next heading.

CP9 acceptance:
- [x] Every number in the results chapter traces to a `.meta.json` and run IDs. (Passed on the small version for every table, figure and
  report: `ambagai results trace --trial`. There is no results chapter yet, so its own numbers can't be traced, and #118 stays open for that.)

Passed on January 2, 2027, on the small version. The evidence, and what it cannot show, is in `docs/decisions.md`. The chapter itself is traced in the final freeze.

### The final freeze, after all milestones

The last step of the whole plan, on Yash's laptop (Yash, January 2, 2027). Nothing of it is made from a small version, and the tag
`v1.0-results` is not set before:

1. all full runs, from one version of the code, until [the list](#full-runs-still-owed) has no open line;
2. `ambagai data report` and the four checks, then `ambagai results all` and `ambagai results verify`, both without `--set`, and the second ends with "passed";
3. `ambagai results archive`, which keeps the summaries of every run behind the results, and `ambagai results trace`, which has to end with
   "passed" ([12](12-logging-outputs-reporting.md#from-a-result-back-to-its-runs)); with the results chapter it takes `--chapter` too;
4. `ambagai results export`, one page with every table and figure in the look of the thesis, to copy from;
5. the results and the lists of archived runs on a branch, a pull request, and the merge into `main`;
6. the tag on that merge.

The commands, one after the other, are in [the laptop guide](../run-experiments.md#the-last-step-freeze-the-results).

The issues #97, #92, #98, #99, #100, #154 and #119 ask for full results in their own text, so they close as the full sets come in.
#118 closes when the results chapter is written and its numbers are traced. #120, the release itself, closes last.

## M10 Real deployment and test run (after CP9)

Added on December 26, 2026 (Yash). The finished system runs on real computers, with a test run at barangay
health stations. The simulation comes first: no M10 work starts until CP9 passes. M10 changes no research
question, experiment or reported result, and Chapter 1 (1.4) still describes the study as a simulation. It
has no due date yet.

What may leave a station (anything not listed stays there):

| Item | Why the server needs it |
|---|---|
| Model parameters after local training | aggregation (Eq 3.6, 3.11) |
| Number of training rows n(s) | aggregation weights and data shares (Eq 3.6, 3.7) |
| Check-in, software version, error code | selection from V(t), updates, support |
| Correct and missed counts per class on held-out months | pooled balanced accuracy (Eq 3.18), only if the data-sharing agreement allows it (`docs/spec/sections/10-open-decisions.tex`, OD-8) |

Records, monthly counts, labels and station names never leave a station. Predictions are decision support only.

Deliverables (T-DEP-01 to T-DEP-10 in `14-todos.md`): server and station programs that talk over a network;
data preparation on the station; secure connections; sign-in for each node; registration and setup; offline
behaviour; updates; the comparison with the simulation; the test run; a profile for each dataset.

T-DEP-01 builds on the Flower engine (T-ENG-06), which was built in M3.

Agreement with the simulation (T-DEP-08) has two parts:

1. **Before the test run.** The deployed system runs with the simulation's data, seed, settings and
   availability matrix. The selected, returned and aggregated stations are the same in every round, and no
   final model parameter differs by more than 0.00001 (`ASSUMPTION`). In
   T-ENG-06 the two engines did not differ at all on one computer, so this only has to cover what different
   processors at the server and the stations add; measure that and record it before the comparison.
2. **After the test run.** The check-ins and returns recorded in the test run are replayed in the simulator,
   which must select the same stations in every round. This needs no station data.

Clock times are left out of both parts, because the simulator's times are simulated (Ch3 3.4.9).

CP10 acceptance:
- [ ] CP9 passed before any M10 code was merged.
- [ ] A server and at least two stations on separate computers complete a run, and a test shows that nothing outside the table above leaves a station.
- [ ] Unregistered, removed and unencrypted connections are refused.
- [ ] Each offline case in T-DEP-06 passes its fault test, and an update and a rollback have been rehearsed.
- [ ] Both parts of the comparison with the simulation pass, or each difference is explained and accepted by Yash.
- [ ] The health office's agreement and the ethics and data privacy clearance were complete before the first round with a real station.
- [ ] The test run report exists and names no station.
- [ ] The LRD profile reproduces the M1 results exactly, and a second, made-up dataset builds from its own profile with no code change.

Open before M10 starts (Yash, with the health office where it is theirs to decide): where the server runs
(OD-5), whether the per-class counts may be sent (OD-8), how many stations join the test run, and its dates.

## M11 Open-source readiness (when Yash says so)

Added on December 27, 2026 (Yash). It prepares the repository for an application to OpenAI's Codex for Open Source
program. The aim is a credible, maintainable and reproducible open-source research project, and not only a good
application. M11 changes no research question, method, assumption, experiment or reported result. It has no due date.

**Order.** M11 can start whenever Yash says so, and nothing in it starts before that. Only the Python package (T-OSS-11)
waits for something else as well: the thesis results have to be stable first.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    GO(["Yash says go"])
    STABLE(["Thesis results are stable"])
    AUDIT["T-OSS-01<br/>Audit (#192)"]
    PUBLIC["T-OSS-02<br/>Public description (#193)"]
    OWNERS["T-OSS-03<br/>Who owns what (#194)"]
    GUIDE["T-OSS-05<br/>Contributing, conduct (#196)"]
    SAFE["T-OSS-06<br/>Security, private data (#197)"]
    SETUP["T-OSS-07<br/>Setup and tests (#198)"]
    LICENSE{"T-OSS-04<br/>Owners choose<br/>the license (#195)"}
    PACKAGE["T-OSS-11<br/>Installable package (#204)"]
    DRAFT["T-OSS-08<br/>Release draft (#199)"]
    BRIEF["T-OSS-09<br/>Application brief (#200)"]
    REPORT["T-OSS-10<br/>Final report (#201)"]
    CLOSED(["Checkpoint CP11 (#202)"])

    GO --> AUDIT
    AUDIT --> PUBLIC
    AUDIT --> OWNERS
    AUDIT --> GUIDE
    AUDIT --> SAFE
    AUDIT --> SETUP
    OWNERS --> LICENSE
    LICENSE --> PACKAGE
    STABLE --> PACKAGE
    LICENSE --> DRAFT
    PUBLIC --> DRAFT
    GUIDE --> DRAFT
    SAFE --> DRAFT
    SETUP --> DRAFT
    DRAFT --> BRIEF
    BRIEF --> REPORT
    REPORT --> CLOSED

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class AUDIT,PUBLIC,OWNERS,GUIDE,SAFE,SETUP,LICENSE,PACKAGE,DRAFT,BRIEF,REPORT,CLOSED later
    classDef planned stroke-dasharray:5 4
    class AUDIT,PUBLIC,OWNERS,GUIDE,SAFE,SETUP,LICENSE,PACKAGE,DRAFT,BRIEF,REPORT,CLOSED planned
```

Yellow and dashed: all of it was added after the original plan, and nothing is done yet. The diamond is the step that only
the owners can take. The rest of T-OSS-05 can go ahead before it; only its sentence on the license of contributions waits
for the choice.

T-OSS-11 was added the same day: an installable package, given out with a GitHub release first and perhaps on PyPI later.
Yash agreed to it for the time when the thesis results are stable. `ASSUMPTION`: that means after the final freeze, since CP9
passes on a small version and the full runs come after all milestones (January 2, 2027). The release draft
does not wait for the package, which goes with the first release made after it is ready. Neither does CP11: if the
results are not stable by then, #204 stays open and the rest of M11 closes without it.

Deliverables (T-OSS-01 to T-OSS-11 in `14-todos.md`): the audit `docs/OPEN_SOURCE_READINESS_AUDIT.md`; a public
description that matches the code; a record of who owns what; the license decision; a contribution guide, a code of
conduct and a security policy; a check of setup, tests and reproduction; an installable Python package; a release draft
with a changelog; the application brief; the final report. `16-traceability.md` shows which part of the brief each task answers.

Limits, from Yash's brief:

- No LICENSE file before the owners approve one, and no tag or release without Yash's word.
- Nothing is made up: no users, credentials, endorsements, statistics or results. Facts, assumptions and open
  questions are kept apart.
- No dataset or partner information goes into the repository.
- Each item of the final report is Complete, Partially complete, Requires maintainer approval, Not applicable or Not
  verified.

Added here, not in the brief: the application brief holds personal details, so it goes to Yash directly and stays out of
the repository, and so does any secret or private detail that a check finds.

CP11 acceptance:
- [ ] `docs/OPEN_SOURCE_READINESS_AUDIT.md` exists, and every item has one of the five status words and evidence that can be opened.
- [ ] The README tells implemented, planned and experimental parts apart, and each implemented one was checked in the code.
- [ ] The license question is settled: the owners' decision is recorded, and a LICENSE file exists only if they approved it.
- [ ] The contribution guide, code of conduct, security policy and changelog exist, or the record says why one does not.
- [ ] A clean clone passes the checks with the written steps only.
- [ ] The package installs and runs its example outside a clone and holds no paper and no partner data, or #204 stays open because the thesis results are not stable yet.
- [ ] The release draft exists; no tag or release was made without Yash's word.
- [ ] Yash has the application brief, and nothing from it is in the repository.
- [ ] No research question, method, assumption, experiment or result changed, and no partner data was committed.

Open before M11 starts: whether its changes may use branches and pull requests, since the brief says not to push commits
(default: yes, and never `main`, a tag or a release). The other questions are in the issues they belong to.
