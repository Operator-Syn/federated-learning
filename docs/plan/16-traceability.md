# 16. Traceability: Research Question to Code to Output

**Start here to trace something.** This page leads from a research question to its place in the thesis, the code, the check and
the result, and back again. Sections, tables and equations are those of the thesis document as of December 27, 2026.

| You want to know | Go to |
|---|---|
| where a research question is answered | [the overview](#the-overview), then [the table with every setting and measure](#every-research-question-in-detail) |
| how one part works | [the diagram of that part](#where-each-diagram-is) |
| where an equation or a table of Chapter 3 is in the code | [equations](#equation-to-code) and [tables](#tables-in-ch3-to-config-or-output) |
| which table or figure answers a question | [tables and figures](#which-table-or-figure-answers-which-question) |
| where a number comes from | [from a number back to its cause](#from-a-number-back-to-its-cause) |
| what is not from the thesis or the original plan | [the list of additions](#what-was-added-to-the-original-plan) |

## The overview

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart LR
    Q1["RQ1 Which mechanism<br/>suits the stations?"]
    Q2["RQ2 How do the<br/>stations differ?"]
    Q3["RQ3 How does the<br/>baseline do?"]
    Q4["RQ4 Which K<br/>and which floor?"]
    Q5["RQ5 When is the adapted<br/>one better, at what cost?"]
    C1["Ch3 3.2<br/>selection/"]
    C2["Ch3 3.3<br/>data/ and availability/"]
    C3["Ch3 3.4.1 and 3.5<br/>engine/ and metrics/"]
    C4["Ch3 3.4.5 and 3.4.10<br/>selection/floor.py"]
    C5["Ch3 3.5.3 to 3.5.5<br/>timing/ and stats/"]
    T1(["Check 4<br/>docs/mechanism_review.md"])
    T2(["48 data checks, check 2<br/>T-data-1 to T-data-3"])
    T3(["Check 1, Experiment 1<br/>T-exp1, F-1 to F-3, tau"])
    T4(["Check 3, Experiment 2<br/>T-exp2, F-4"])
    T5(["Experiment 3, sensitivity<br/>T-exp3, T-sens, F-5, F-6"])

    Q1 --> C1
    C1 --> T1
    Q2 --> C2
    C2 --> T2
    Q3 --> C3
    C3 --> T3
    Q4 --> C4
    C4 --> T4
    Q5 --> C5
    C5 --> T5

    classDef planned stroke-dasharray:5 4
    class C1,T1,C4,T4,T5 planned
```

Read each row from left to right: the question, its section of the thesis with the code that answers it, and the check
or experiment with its tables and figures. Dashed boxes are not built yet. In the third row the code is there, while
the results wait for the full run of Experiment 1 ([13](13-milestones-and-checkpoints.md)), and check 1 is still in
review. In the first row the baseline of `selection/` is built and the mechanisms are not; in the last row the timing
is built, and of the statistics only the interval.

## How to read the diagrams

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart LR
    CODE["Square: a step,<br/>often with its module"]
    ASK{"A question"}
    FILE(["Round: a file, a table<br/>or an end"])
    NEW["Yellow: added after<br/>the original plan"]
    NEXT["Dashed: planned,<br/>not built yet"]

    CODE --> ASK
    ASK --> FILE
    FILE ~~~ NEW
    NEW ~~~ NEXT

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class NEW later
    classDef planned stroke-dasharray:5 4
    class NEXT planned
```

All diagrams of the plan look like this. Modules are named from inside `src/ambagai/`, so `data/ingest.py` is
`src/ambagai/data/ingest.py`. The original plan is the one of December 25, 2026, written from the thesis chapters. A
box that is neither yellow nor dashed is from the thesis or from that plan, and is built.

## Where each diagram is

| Part | Milestone | Diagram | Thesis | Main tests |
|---|---|---|---|---|
| Settings | M0 | [How a setting finds its code](04-config-reference.md#how-a-setting-finds-its-code) | Table 3.3 | `tests/test_config_loader.py`, `tests/test_registry.py` |
| Data | M1 | [From the workbooks to the station files](05-data-pipeline.md#from-the-workbooks-to-the-station-files) | 3.3, Appendix A | `tests/test_data_pipeline.py`, `tests/test_data_real.py` |
| Labels | M1 | [How a month gets its level](05-data-pipeline.md#how-a-month-gets-its-level) | 3.3.2, Eq 3.3, 3.4 | `tests/test_data_labels.py` |
| Availability | M2 | [Who is online](06-availability-and-timing.md#who-is-online-from-the-records-to-the-matrix) | 3.3.4, Table 3.2 | `tests/test_availability_scenarios.py` |
| Outages in S3 | M2 | [The two states of S3](06-availability-and-timing.md#the-two-states-of-s3) | 3.3.5, Eq 3.5 | `tests/test_availability_scenarios.py` |
| Timing | M2 | [From station speeds to the length of a round](06-availability-and-timing.md#from-station-speeds-to-the-length-of-a-round) | 3.4.9, 3.5.4, Eq 3.15, 3.16, 3.20 | `tests/test_timing_round_time.py`, `tests/test_timing_round_noise.py` |
| Selection | M3, M5 | [Who picks the stations](07-selection-and-aggregation.md#who-picks-the-stations) | 3.4.1 to 3.4.6 | `tests/test_selection_baseline.py`, `tests/test_selection_aggregators.py` |
| Training at a station | M3 | [What one station does](08-models-and-training.md#what-one-station-does-with-the-global-model) | 3.4.7 | `tests/test_local_training.py`, `tests/test_class_weights.py` |
| A training round | M3 | [One round, from check-in to averaging](02-architecture.md#one-round-from-check-in-to-averaging) | 3.4.1, Eq 3.6 | `tests/test_engine_rounds.py`, `tests/test_engine_failed_stations.py` |
| Saved points of a station | M4 | [Saved points of a station](09-fl-engine.md#saved-points-of-a-station) | not in the thesis | `tests/test_engine_station_points.py`, `tests/test_training_saved_state.py` |
| Engines | M3 | [Two engines, one result](09-fl-engine.md#two-engines-one-result) | 3.4.8 | `tests/test_engine_flower.py`, `tests/test_engine_paired.py` |
| Files of a run | M3 | [When each file is written](12-logging-outputs-reporting.md#when-each-file-is-written) | 3.4.1, 3.5.5 | `tests/test_logging_run_folder.py` |
| Measures | M4 | [From the rounds to the measures](10-evaluation-metrics-statistics.md#from-the-rounds-to-the-measures) | 3.5.1 to 3.5.4, Eq 3.17 to 3.20 | `tests/test_engine_measures.py`, `tests/test_metrics_tau_file.py` |
| Order of all runs | M4 to M8 | [Order of work](11-experiments.md#order-of-work) | 3.4.10, 3.5 | `tests/test_experiments_tuning.py`, `tests/test_experiments_pilot.py` |
| Planner | M4 | [What the planner does with every run](11-experiments.md#what-the-planner-does-with-every-run) | 3.5.5 | `tests/test_experiments_runner.py`, `tests/test_experiments_run_state.py` |
| Validation check 2 | M4 | [How check 2 decides](11-experiments.md#how-check-2-decides) | 3.5.5 | `tests/test_check2_run.py`, `tests/test_check2_measure.py` |
| Milestones | all | [Where the milestones stand](13-milestones-and-checkpoints.md#where-the-milestones-stand) | Chapter 4 | none |

Two parts are not merged yet and get their diagram when they are: validation check 1, and the saved points from which a
whole run goes on after a stop.

## From a number back to its cause

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    NUMBER["A number in a table or figure"]
    META(["Its sidecar file: .meta.json<br/>every run behind it, code version"])
    RUN(["The folder of one run<br/>condition and seed"])
    WHY["Which settings and which data?<br/>config.resolved.yaml<br/>provenance.json"]
    WHEN["What happened in a round?<br/>rounds.parquet, log.txt"]
    WHO["What happened to one station?<br/>station_rounds.parquet"]
    AGAIN["The same run again gives<br/>the same model: ambagai run"]

    NUMBER --> META
    META --> RUN
    RUN --> WHY
    RUN --> WHEN
    WHEN --> WHO
    WHY --> AGAIN
```

Read it from the top. The sidecar lies beside the table and has the same name. It gives the `condition_id` and the
seed of every run, and those two are the name of its folder: `runs/<experiment>/<condition_id>/seed_<k>/`. The runs
stay on the computer that made them, because they are not in the repository. The tables of `ambagai data report` have
no runs behind them; for those, the log of the data build tells where each row went. How to follow one station through
a run is in [12](12-logging-outputs-reporting.md), "Following one station".

## Which table or figure answers which question

| Question | Tables | Figures | Made by | State |
|---|---|---|---|---|
| RQ1 | the review in `docs/mechanism_review.md`; `check4.md` | none | by hand; validation check 4 | planned (M5) |
| RQ2 | T-data-1, T-data-2, T-data-3 | those of the notebook `notebooks/01-lrd-eda.ipynb` | `ambagai data report`, `make eda` | done |
| RQ3 | T-exp1, T-exp1-tiers | F-1 validation curves, F-2 participation per station, F-3 scores per station | `ambagai results report --experiment exp1` | waits for the full run |
| RQ4 | T-exp2 | F-4 heat maps over K and the floor | the same command for Experiment 2 | planned (M6) |
| RQ5 | T-exp3, T-sens | F-1 and F-2 with both approaches, F-5 the sweep of S4, F-6 time to tau and round duration | the same command for Experiment 3 and the sensitivity runs | planned (M6, M8) |

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    RUNS(["Finished runs of an experiment<br/>runs/exp1/"])
    REPORT["One command, trains nothing<br/>ambagai results report"]
    FULL{"Every planned run, with<br/>the study's own settings?"}
    RESULT(["results/exp1/<br/>ready for the thesis report"])
    TRIAL(["results/exp1/trial/<br/>each file says it is a trial"])
    FIGURES(["Figures: PDF for the paper,<br/>PNG at 300 dpi"])
    TABLES(["Tables: .md to read,<br/>.csv with every digit"])

    RUNS --> REPORT
    REPORT --> FULL
    FULL -->|"yes"| RESULT
    FULL -->|"no"| TRIAL
    RESULT --> FIGURES
    RESULT --> TABLES

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class TRIAL later
```

Read it from the top. The code is `reporting/exp1.py`, with one look for all figures in `reporting/style.mplstyle`.
What each file shows and how to get it on your own computer is in
[`docs/run-experiments.md`](../run-experiments.md#7-the-tables-and-what-to-send-back).

## What was added to the original plan

Everything here is in the code or planned, and was not in the thesis or in the original plan. The last column leads to
what was decided, by whom and why. "For the paper" says whether draft text is ready; nothing goes into the thesis
unless Yash puts it there.

| Added | Where | For the paper | Decision |
|---|---|---|---|
| Typing mistakes in the workbooks are flagged, decided by a person and recorded | `data/quality.py`, `data/corrections.py` | no | [2026-12-26](../decisions.md#2026-12-26-hand-typed-mistakes-are-flagged-confirmed-and-recorded-typo-handling-m1) |
| Station ids are built on the computer and never committed | `data/clean.py` | no | [2026-12-26](../decisions.md#2026-12-26-station-ids-stay-local-18-and-year-relabels-stay-in-the-config-20) |
| Speeds that change every round, for two extra sensitivity runs | `timing/round_noise.py` | [draft](../thesis-additions/noisy-sensitivity-run.md) | [2026-12-26](../decisions.md#2026-12-26-an-extra-sensitivity-run-with-real-world-noise) |
| A typical station trains as long as it uploads (fixes a value that Ch3 3.4.9 leaves open) | `experiments/bandwidth.py` | no | [2026-12-26](../decisions.md#2026-12-26-training-and-upload-take-equal-time-at-a-typical-station-q7) |
| The class-weighted loss is divided by the number of rows (Ch3 3.4.7 leaves it open) | `training/loss_divisors.py` | [draft](../thesis-additions/class-weighted-loss.md) | [2026-12-26](../decisions.md#2026-12-26-the-class-weighted-loss-is-divided-by-the-rows-of-the-batch-m3) |
| A model with broken numbers is left out of the average | `engine/updates.py` | no | [2026-12-26](../decisions.md#2026-12-26-baseline-selection-averaging-and-run-records-built-m3) |
| A station that fails is tried again, then skipped, and logged | `engine/attempts.py` | no | [2026-12-26](../decisions.md#2026-12-26-a-station-that-fails-is-tried-again-then-skipped-and-always-logged) |
| A station saves a point after every epoch, and the second try goes on from it | `engine/training_points.py`, `checkpoints/point_file.py` | no | [2026-12-27](../decisions.md#2026-12-27-a-station-that-fails-goes-on-from-its-last-saved-point) |
| Flower is the default engine, built in M3; the plan had it as an option for M5 | `engine/flower/` | no | [2026-12-26](../decisions.md#2026-12-26-the-flower-engine-built-t-eng-06-issue-71) |
| One event log for every command, to read and to analyse | `logging/events.py` | no | [2026-12-26](../decisions.md#2026-12-26-one-event-log-for-every-command) |
| Runs work on Windows too | `logging/file_lock.py` | no | [2026-12-26](../decisions.md#2026-12-26-runs-work-on-windows-too) |
| Three sizes for the LSTM in the tuning, a rule for ties, and what counts as noise | `experiments/tuning.py` | [draft](../thesis-additions/tuning-results.md) | [2026-12-27](../decisions.md#2026-12-27-what-tuning-freeze-and-pilot-do-that-the-original-plan-does-not-say) |
| Training and validation scores compared, to look for overfitting | `scripts/measure_overfitting.py` | [draft](../thesis-additions/tuning-results.md) | [2026-12-27](../decisions.md#2026-12-27-overfitting-looked-for-in-the-chosen-settings) |
| Check 2 judges by another limit per station and has to reject wrong generators | `experiments/check2/` | in work | [2026-12-27](../decisions.md#2026-12-27-validation-check-2-built-m4) |
| Check 2 notices stations that go offline together | `experiments/check2/` | in work | [2026-12-27](../decisions.md#2026-12-27-validation-check-2-notices-stations-that-go-offline-together-m4) |
| How many stations of a tier lack a level, and the recall per tier | `metrics/station_scores.py` | [draft](../thesis-additions/tier-scores.md) | [2026-12-27](../decisions.md#2026-12-27-measures-and-tables-that-the-plan-did-not-have-m4) |
| Full sets of runs on Yash's laptop, small trials elsewhere, and trials never shown as results | `reporting/trial.py` | no | [2026-12-27](../decisions.md#2026-12-27-full-experiments-run-on-yashs-laptop-trials-here) |
| A test run at real stations after the thesis results (M10) | planned | no | [2026-12-26](../decisions.md#2026-12-26-real-deployment-is-the-last-milestone-m10) |
| The diagrams of this plan, and a test that their names exist | `scripts/check_diagrams.py` | no | [2026-12-27](../decisions.md#2026-12-27-the-docs-have-diagrams-to-trace-every-part-by) |

Smaller assumptions, such as how ties are broken, are in [15](15-assumptions-and-open-questions.md), each with its
date and the default that is used.

## When something new is built

A new part, or a change of how a part works, comes in one pull request with:

1. a diagram in the page that explains the part, or a change of the one that is there;
2. its row in [the list of diagrams](#where-each-diagram-is), and its place in the tables below;
3. when neither the thesis nor the original plan has it: a yellow box, a row in [the list of additions](#what-was-added-to-the-original-plan), an entry in
   `docs/decisions.md` with the reason, and one in [15](15-assumptions-and-open-questions.md) for every assumption;
4. no dashed line any more around what is now built.

A new experiment also comes with its tables and figures for the thesis report: made by `ambagai results report` from
its finished runs, as PDF and as PNG at 300 dpi, in the shared style, and marked as a trial when it is not the full
set. What it gives goes into [`docs/run-experiments.md`](../run-experiments.md#the-other-experiments) and into [the
list of tables and figures](#which-table-or-figure-answers-which-question).

Keep a diagram small: at most 18 boxes, at most 36 characters in a line of a box, plain words first and the module
after them. Copy the first line and the two styles of another diagram, and write a sentence or two under it on how to
read it. Leave out every number that is a result, and every station name.

`uv run python scripts/check_diagrams.py` says what is wrong: a line that is no Mermaid, a module, file, command,
setting, section or equation that does not exist, a missing link from this page, or a link that leads nowhere.
`tests/test_diagrams.py` runs the same with every `make check`. It cannot tell whether an arrow is true or whether the
picture is clear, so compare it with the code and look at it on GitHub, in the light and in the dark theme.

## Every research question in detail

Use this table to check that every research question has code, a metric, an experiment, an output and a
milestone, and that nothing is built without a reason in the thesis. Sections refer to the Dec 25 doc.

M10 (real deployment) has no row on purpose. It starts after the evaluation is frozen at CP9 and answers no
research question, so nothing it produces is reported as a thesis result (Yash, Dec 26, `docs/decisions.md`).

| RQ | Objective | Ch3 | Modules | Config keys | Metrics | Experiment / check | Outputs | Milestone |
|---|---|---|---|---|---|---|---|---|
| RQ1 mechanism best suited | SO1 | 3.2 | `selection` (f3ast, rbcs_f, e3cs), `experiments.validation` check 4 | `selection.mechanism`, `selection.<mech>.*` | criteria met per mechanism; reference behaviour | Validation check 4 ([its diagram](11-experiments.md#validation-checks-ch3-355-all-before-any-comparison)) | `docs/mechanism_review.md`, `check4.md`, `check4.csv`, `check4.png` | M5 |
| RQ2 how counts, levels and gaps differ; scenarios supported | SO2 | 3.3, 3.3.2, 3.3.3, 3.3.4, 3.3.5, Table 3.2 | `data.*`, `availability.tiers`, `availability.scenarios` | `labels.*`, `features.*`, `splits.*`, `tiers.*`, `availability.*` | class shares per split; per-station registered counts, level frequencies, zero-allocation share; tier ranges | Data checks; validation check 2 | T-data-1, T-data-2, T-data-3, T-tier, `check2.csv` | M1, M2 |
| RQ3 baseline under intermittency | SO3 build, SO4(a) | 3.4.1, 3.5 Exp 1 | `selection.baseline`, `engine`, `metrics`, `experiments.exp1` | `availability.scenario`, `fl.K`, `fl.T` | u(s), min u, stations below 0.10, overall BA, station BA (tier means, lowest 10%) | Experiment 1 (S0 to S4), validation check 1 | T-exp1, T-exp1-paired, F-1, F-2, F-3, `tau.json` | M4, M7 |
| RQ4 configuration meeting the participation target | SO3 floor, SO4(b) | 3.4.5, 3.4.10, 3.5 Exp 2 | `selection.floor`, the three mechanism plugins, `experiments.exp2` (the rule in `exp2/choice.py`), `reporting.exp2` | `selection.floor.rho`, `fl.K`, `exp2.participation_target`, `exp2.feasible_if` | feasibility (u(s) >= 0.10; every seed is an `ASSUMPTION`), overall val BA, floor slot share, rounds with a station behind the floor that waited, floor violations | Experiment 2 (13 configs for each of 3 mechanisms, S2; [how it chooses](11-experiments.md#how-the-configuration-is-chosen)), validation check 3 | T-exp2, T-exp2-best, F-4, `exp2_choice.json`, `check3.md` | M5, M6, M7 |
| RQ5 when it outperforms, at what time cost | SO4(c) | 3.5 Exp 3, 3.5.3, 3.5.4, 3.5.5 | `experiments.exp3`, `experiments.sensitivity`, `stats`, `timing` | `exp3.scenarios`, `stats.outperform_rule`, `sensitivity.variants`, `timing.*` | u(s), min u, overall and station BA, time to tau (Eq 3.19), round duration (Eq 3.20); outperform verdict | Experiment 3 (S0 to S4), sensitivity (5 variants) | T-exp3-verdict, T-exp3, T-exp3-measures, T-exp3-tiers, T-sens, F-1, F-2, F-3, F-5, F-6 | M6, M7, M8 |

## Equation to code

| Eq | What | Module |
|---|---|---|
| 3.1, 3.2 | requirement R and allocation gap G | `data/features.py` |
| 3.3, 3.4 | 12-month median and demand level (six positive months, zero = no label) | `data/labels.py` |
| 3.5 | Markov outage transitions and expected outage length | `availability/markov.py` |
| 3.6 | FedAvg aggregation | `selection/aggregators.py` |
| 3.7 to 3.11 | F3AST data share, variance, score, rate update, aggregation | `selection/f3ast.py`; [one round as a picture](07-selection-and-aggregation.md#f3ast-ribero-et-al-2023-as-adapted-in-ch3-344-and-346) |
| 3.12 | participation floor set | `selection/floor.py` ([picture](07-selection-and-aggregation.md#participation-floor-ch3-345-eq-312-selectionfloorpy)); worked out again in `metrics/floor_audit.py` for [validation check 3](11-experiments.md#how-check-3-decides) |
| 3.13, 3.14 | F3AST starting rate and rate step | `selection/f3ast.py` |
| 3.15, 3.16 | station round time and deadline | `timing/round_time.py` |
| 3.17 | participation rate | `metrics/participation.py` |
| 3.18 | balanced accuracy | `metrics/balanced_accuracy.py`; per station and tier `metrics/station_scores.py`, `metrics/tier_means.py` |
| 3.19 | threshold tau | `metrics/threshold.py`, stored by `metrics/tau_file.py` |
| 3.20 | round duration | `timing/round_time.py`, `metrics/duration.py` |

## Statistics to code

Ch3 3.5.5 and the rule of 3.5 have no equation numbers. [Chapter 10](10-evaluation-metrics-statistics.md#from-two-sets-of-runs-to-a-verdict)
has the picture.

| Ch3 | What | Module | Where it shows |
|---|---|---|---|
| 3.5.5 | "examined for completeness and consistency before statistical analysis" | `experiments/completeness.py`, `experiments/pairing.py`, and `reporting/checked.py` before every report ([picture](12-logging-outputs-reporting.md#completeness-check-ch3-355)) | `ambagai results check`; `completeness_checked` in the log |
| 3.5.5 | one row for every run | `reporting/run_table.py` | `runs.parquet` |
| 3.5.5 | mean ± 95% confidence interval | `stats/ci.py` | every table of means |
| 3.5.5 | same seeds for both sides | `stats/pairs.py` | "Pairs" in T-exp1-paired and T-exp3 |
| 3.5.5 | Wilcoxon signed-rank test at 0.05 | `stats/wilcoxon.py` | "p" |
| 3.5.5 | Holm correction within each experiment | `stats/families.py`, `stats/holm.py` | "Corrected p" |
| 3.5, Experiment 3 | outperforms the baseline | `stats/outperform.py` | T-exp3-verdict, T-exp3 |

## Experiment 3 to code

[Chapter 11](11-experiments.md#how-the-runs-are-planned) has the pictures: from the choice to the runs, and
[from the runs to the verdict](11-experiments.md#from-the-runs-to-the-verdict).

| Ch3 | What | Module | Where it shows |
|---|---|---|---|
| 3.5, Experiment 3 | the configuration that Experiment 2 chose, or one given by hand | `experiments/adapted_setup.py` | the first note under every table |
| 3.4.2 | the baseline selects the same number of stations | `experiments/exp3.py`, checked in `reporting/run_pairs.py` | the same note; `pairs_checked` in the log |
| 3.5.5 | same first model, stations, speeds and outages under each seed | `reporting/run_pairs.py` | `pairs_checked` in the log |
| 3.5.3, 3.19 | time to tau of both approaches | `reporting/tau_times.py` | T-exp3, T-exp3-measures, F-6 |
| 3.5, Experiment 3 | where the approaches come apart in S4 | `reporting/exp3_tables.py`, `reporting/sweep_figures.py` | the last note under T-exp3-verdict, F-5 |

## Tables in Ch3 to config or output

| Ch3 table | Where it lives |
|---|---|
| Table 3.1 Variables of the prepared dataset | `data` outputs, T-data-1 |
| Table 3.2 Availability scenarios | `configs/scenarios/S0..S4.yaml` |
| Table 3.3 Settings of the simulation (incl. the Label series row) | `configs/base.yaml`, `04-config-reference.md` |
| Table 3.4 Evaluation metrics | `metrics/`, put together by `engine/measures.py` into `summary.json` |
| Table 3.5 Limitations | reported in results notes; sensitivity runs and checks address them |
