# 16. Traceability: Research Question to Code to Output

**Start here to trace something.** This page leads from a research question to its place in the thesis, the code, the check and
the result, and back again. Sections, tables and equations are those of the thesis document as of December 27, 2026.

| You want to know | Go to |
|---|---|
| where a research question is answered | [the overview](#the-overview), then [the table with every setting and measure](#every-research-question-in-detail) |
| what the computer science contribution is | [its page](../thesis-additions/cs-contribution.md), with three diagrams |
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
    T5(["Experiment 3<br/>T-exp3, F-1 to F-3, F-5, F-6"])
    T6(["Sensitivity runs<br/>T-sens, T-late"])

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
    C5 --> T6
```

Read each row from left to right: the question, its section of the thesis with the code that answers it, and the check
or experiment with its tables and figures. All parts are built, and all three
experiments passed checkpoint CP6 on their small versions on January 1, 2027, and CP7, all results from one command and checked
against their runs, on January 2. CP8, the sensitivity runs and T-sens, passed on the small version on the same day, and so did CP9, every table and figure traced back to its runs; the results chapter itself is traced once it is written. The results of all of them wait for their full runs ([13](13-milestones-and-checkpoints.md#small-versions-and-full-runs)).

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
box is yellow as soon as something in it was added. One that is neither yellow nor dashed is from the thesis or from
that plan, and is built.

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
| Choice of the three mechanisms | M5 | [From nine mechanisms to three](../mechanism_review.md#from-nine-mechanisms-to-three) | 3.2 | none, a review of papers |
| F3AST | M5 | [One round of F3AST](07-selection-and-aggregation.md#f3ast-ribero-et-al-2023-as-adapted-in-ch3-344-and-346) | 3.4.4, 3.4.6, Eq 3.7 to 3.11, 3.13, 3.14 | `tests/test_selection_f3ast.py` |
| RBCS-F | M5 | [One round of RBCS-F](../mechanism_review.md#specification-of-rbcs-f) | 3.2 | `tests/test_selection_rbcs_f.py`, `tests/test_selection_queues.py` |
| E3CS | M5 | [One round of E3CS](../mechanism_review.md#specification-of-e3cs) | 3.2 | `tests/test_selection_e3cs.py`, `tests/test_selection_chances.py` |
| Participation floor | M5 | [Who the floor picks first](07-selection-and-aggregation.md#participation-floor-ch3-345-eq-312-selectionfloorpy) | 3.4.5, Eq 3.12 | `tests/test_selection_floor.py`, `tests/test_selection_floor_real.py` |
| What the thesis contributes | M5 to M7 | [How its parts belong together](../thesis-additions/cs-contribution.md#what-the-contribution-is), [one round with the floor](../thesis-additions/cs-contribution.md#how-the-floor-works), [RBCS-F beside the floor](../thesis-additions/cs-contribution.md#the-overlap-with-rbcs-f) | 1.5, 3.4.5 | none, an explanation |
| Training at a station | M3 | [What one station does](08-models-and-training.md#what-one-station-does-with-the-global-model) | 3.4.7 | `tests/test_local_training.py`, `tests/test_class_weights.py` |
| A training round | M3 | [One round, from check-in to averaging](02-architecture.md#one-round-from-check-in-to-averaging) | 3.4.1, Eq 3.6 | `tests/test_engine_rounds.py`, `tests/test_engine_failed_stations.py` |
| Saved points of a station | M4 | [Saved points of a station](09-fl-engine.md#saved-points-of-a-station) | not in the thesis | `tests/test_engine_station_points.py`, `tests/test_training_saved_state.py` |
| Saved points of a run | M4 | [Saved points of a run](09-fl-engine.md#saved-points-of-a-run) | not in the thesis | `tests/test_engine_run_points.py`, `tests/test_checkpoint_point_file.py` |
| Engines | M3 | [Two engines, one result](09-fl-engine.md#two-engines-one-result) | 3.4.8 | `tests/test_engine_flower.py`, `tests/test_engine_paired.py` |
| Files of a run | M3 | [When each file is written](12-logging-outputs-reporting.md#when-each-file-is-written) | 3.4.1, 3.5.5 | `tests/test_logging_run_folder.py` |
| Measures | M4 | [From the rounds to the measures](10-evaluation-metrics-statistics.md#from-the-rounds-to-the-measures) | 3.5.1 to 3.5.4, Eq 3.17 to 3.20 | `tests/test_engine_measures.py`, `tests/test_metrics_tau_file.py` |
| Paired statistics | M6 | [From two sets of runs to a verdict](10-evaluation-metrics-statistics.md#from-two-sets-of-runs-to-a-verdict) | 3.5, 3.5.5 | `tests/test_stats_compare.py`, `tests/test_stats_wilcoxon.py`, `tests/test_stats_holm.py` |
| Does a finding hold | M8 | [When a finding holds in the sensitivity runs](10-evaluation-metrics-statistics.md#when-a-finding-holds-in-the-sensitivity-runs) | 3.5.5 | `tests/test_stats_robustness.py` |
| Which measures are tested | M6 | [Why not all five](../thesis-additions/paired-tests.md#why-not-all-five) | 3.5.5 | `tests/test_stats_compare.py` |
| The robustness table | M8 | [From all sets of runs to T-sens](11-experiments.md#the-robustness-table) | 3.5.5 | `tests/test_reporting_robustness.py`, `tests/test_study_robustness.py` |
| Order of all runs | M4 to M8 | [Order of work](11-experiments.md#order-of-work) | 3.4.10, 3.5 | `tests/test_experiments_tuning.py`, `tests/test_experiments_pilot.py` |
| Planner | M4 | [What the planner does with every run](11-experiments.md#what-the-planner-does-with-every-run) | 3.5.5 | `tests/test_experiments_runner.py`, `tests/test_experiments_run_state.py` |
| Validation check 1 | M4 | [How check 1 decides](11-experiments.md#how-check-1-decides) | 3.5.5 | `tests/test_check1_run.py`, `tests/test_check1_parts.py` |
| Validation check 2 | M4 | [How check 2 decides](11-experiments.md#how-check-2-decides) | 3.5.5 | `tests/test_check2_run.py`, `tests/test_check2_measure.py` |
| Validation check 3 | M5 | [How check 3 decides](11-experiments.md#how-check-3-decides) | 3.4.5, 3.5.5 | `tests/test_check3_run.py`, `tests/test_metrics_floor_audit.py` |
| Validation check 4 | M5 | [How check 4 decides](11-experiments.md#how-check-4-decides) | 3.5.5 | `tests/test_check4_run.py`, `tests/test_check4_paper.py` |
| Experiment 2, the winner | M6 | [How the configuration is chosen](11-experiments.md#how-the-configuration-is-chosen) | 3.4.10, 3.5 | `tests/test_exp2_choice.py`, `tests/test_experiments_exp2.py` |
| Experiment 2, its tables | M6 | [From the runs to its tables](11-experiments.md#the-tables-and-the-figure-of-experiment-2) | 3.5.5 | `tests/test_reporting_exp2.py` |
| Experiment 3, its runs | M6 | [How the runs are planned](11-experiments.md#how-the-runs-are-planned) | 3.5 | `tests/test_experiments_exp3.py` |
| Experiment 3, its verdict | M6 | [From the runs to the verdict](11-experiments.md#from-the-runs-to-the-verdict) | 3.5, 3.5.5 | `tests/test_reporting_exp3.py`, `tests/test_reporting_run_pairs.py` |
| Sensitivity runs | M8 | [How a variant is run](11-experiments.md#how-a-variant-is-run) | 3.5.5 | `tests/test_experiments_sensitivity.py`, `tests/test_reporting_sensitivity.py` |
| Check of the results | M6 | [Is every run there and right](12-logging-outputs-reporting.md#completeness-check-ch3-355) | 3.5.5 | `tests/test_completeness.py`, `tests/test_run_table.py` |
| All results again | M7 | [From all runs to all results](12-logging-outputs-reporting.md#all-results-again-from-one-command) | 3.5.5 | `tests/test_study_remake.py` |
| Results against their runs | M7 | [Do the results match their runs](12-logging-outputs-reporting.md#do-the-results-match-their-runs) | 3.5.5 | `tests/test_study_verify.py`, `tests/test_study_compare.py`, `tests/test_study_origin.py` |
| Archive of the runs | M9 | [What is kept of every run](12-logging-outputs-reporting.md#the-archive-of-the-run-summaries) | none | `tests/test_trace_archive.py` |
| Results back to their runs | M9 | [From a result to its runs](12-logging-outputs-reporting.md#from-a-result-back-to-its-runs) | 3.5.5 | `tests/test_trace_check.py`, `tests/test_trace_chapter.py`, `tests/test_trace_commands.py` |
| The page for the thesis | M9 | [One page to copy from](12-logging-outputs-reporting.md#one-page-for-the-thesis) | none | `tests/test_export_page.py` |
| The last step | M9 | [How the results are frozen](../run-experiments.md#the-last-step-freeze-the-results) | none | none |
| The guide to the results | M9 | [What every table and figure is for](../../results/README.md#how-to-read-this-page) | 3.5.1 to 3.5.5 | `tests/test_trace_guide.py` |
| Milestones | all | [Where the milestones stand](13-milestones-and-checkpoints.md#where-the-milestones-stand) | Chapter 4 | none |
| Open-source readiness | M11 | [The order of its tasks](13-milestones-and-checkpoints.md#m11-open-source-readiness-when-yash-says-so) | not in the thesis | none |

The commands `ambagai results check` and `ambagai results collect` belong to the row "Check of the results": the first says whether an
experiment's runs are all there and can be compared, the second writes them into one table with a row for every run
([12](12-logging-outputs-reporting.md#aggregation-and-reporting)). `ambagai results all` makes the results of all three experiments,
and of the sensitivity runs once they are begun, again, each with the command of the table below, and `ambagai results verify` checks that the files in `results/` say what the runs say.
`ambagai results archive`, `ambagai results trace` and `ambagai results export` are in the rows of M9.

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
stay on the computer that made them, because they are not in the repository; the list in `results/run-summaries/` has each of them with its
hashes. `ambagai results trace --chapter FILE` takes the first step for every number of a text at once
([12](12-logging-outputs-reporting.md#from-a-result-back-to-its-runs)). The tables of `ambagai data report` have
no runs behind them; for those, the log of the data build tells where each row went. How to follow one station through
a run is in [12](12-logging-outputs-reporting.md), "Following one station".

## Which table or figure answers which question

[`results/README.md`](../../results/README.md) has the same by output: what each table and figure shows, its measure in Chapter 3, its runs and its
settings.

| Question | Tables | Figures | Made by | State |
|---|---|---|---|---|
| none: settings of all experiments | T-tune, T-pilot | none | `ambagai exp tuning`, `ambagai exp pilot` | done |
| RQ1 | the review in `docs/mechanism_review.md`; `check4.md` | none | by hand; `ambagai validate check4` | done |
| RQ2 | T-data-1, T-data-2, T-data-3 | those of the notebook `notebooks/01-lrd-eda.ipynb` | `ambagai data report`, `make eda` | done |
| RQ3 | T-exp1, T-exp1-tiers, T-exp1-paired | F-1 validation curves, F-2 participation per station, F-3 scores per station | `ambagai results report --experiment exp1` | waits for the full run |
| RQ4 | T-exp2, T-exp2-best | F-4 heat maps over K and the floor | `ambagai results report --experiment exp2` | waits for the full run |
| RQ5 | T-exp3-verdict, T-exp3, T-exp3-measures, T-exp3-tiers | F-1, F-2 and F-3 with both approaches, F-5 the sweep of S4, F-6 time to tau and round duration | `ambagai results report --experiment exp3` | waits for the full run |
| RQ5, does it hold: each variant | the four tables of Experiment 3, and T-late for the two noise variants | none | `ambagai results report --experiment sensitivity_surge13`, and the other six names | waits for the full run |
| RQ5, does it hold: all variants | T-sens, T-sens-verdict, T-sens-flips | none | `ambagai results all` | waits for the full run |

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    RUNS(["Finished runs of an experiment<br/>runs/exp1/, exp2/ or exp3/"])
    REPORT["One command, trains nothing<br/>ambagai results report"]
    FULL{"Every planned run, with<br/>the study's own settings?<br/>experiments/completeness.py"}
    RESULT(["The experiment's folder in results/<br/>ready for the thesis report"])
    TRIAL(["Its folder trial/<br/>each file says it is a trial"])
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

Read it from the top. Runs that are damaged or can't be compared stop the command
([12](12-logging-outputs-reporting.md#completeness-check-ch3-355)). The code is `reporting/exp1.py`, `reporting/exp2.py`,
`reporting/exp3.py` and `reporting/sensitivity.py`, with one look for all figures in `reporting/style.mplstyle`.
What each file shows and how to get it on your own computer is in
[`docs/run-experiments.md`](../run-experiments.md#what-each-experiment-gives-for-the-report).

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
| A run saves a point every 10 rounds, and a stopped run goes on from it | `engine/run_points.py`, `engine/saved_run.py` | no | [2026-12-27](../decisions.md#2026-12-27-a-run-that-was-stopped-goes-on-from-its-last-saved-round) |
| Flower is the default engine, built in M3; the plan had it as an option for M5 | `engine/flower/` | no | [2026-12-26](../decisions.md#2026-12-26-the-flower-engine-built-t-eng-06-issue-71) |
| One event log for every command, to read and to analyse | `logging/events.py` | no | [2026-12-26](../decisions.md#2026-12-26-one-event-log-for-every-command) |
| Runs work on Windows too | `logging/file_lock.py` | no | [2026-12-26](../decisions.md#2026-12-26-runs-work-on-windows-too) |
| Three sizes for the LSTM in the tuning, a rule for ties, and what counts as noise | `experiments/tuning.py` | [draft](../thesis-additions/tuning-results.md) | [2026-12-27](../decisions.md#2026-12-27-what-tuning-freeze-and-pilot-do-that-the-original-plan-does-not-say) |
| Training and validation scores compared, to look for overfitting | `scripts/measure_overfitting.py` | [draft](../thesis-additions/tuning-results.md) | [2026-12-27](../decisions.md#2026-12-27-overfitting-looked-for-in-the-chosen-settings) |
| Check 1 compares both models after equally many training steps | `experiments/check1/` | [draft](../thesis-additions/validation-checks.md) | [2026-12-27](../decisions.md#2026-12-27-validation-check-1-compares-both-models-after-equally-many-training-steps-m4) |
| Check 2 judges by another limit per station and has to reject wrong generators | `experiments/check2/` | [draft](../thesis-additions/validation-checks.md) | [2026-12-27](../decisions.md#2026-12-27-validation-check-2-built-m4) |
| Check 2 notices stations that go offline together | `experiments/check2/` | [draft](../thesis-additions/validation-checks.md) | [2026-12-27](../decisions.md#2026-12-27-validation-check-2-notices-stations-that-go-offline-together-m4) |
| How many stations of a tier lack a level, and the recall per tier | `metrics/station_scores.py` | [draft](../thesis-additions/tier-scores.md) | [2026-12-27](../decisions.md#2026-12-27-measures-and-tables-that-the-plan-did-not-have-m4) |
| Full sets of runs on Yash's laptop, small trials elsewhere, and trials never shown as results | `reporting/trial.py` | no | [2026-12-27](../decisions.md#2026-12-27-full-experiments-run-on-yashs-laptop-trials-here) |
| No experiment counts as built without its tables and figures for the report | `reporting/` | no | [2026-12-27](../decisions.md#2026-12-27-every-experiment-ends-with-tables-and-figures-for-the-report) |
| A milestone passes on its small version | [13](13-milestones-and-checkpoints.md#small-versions-and-full-runs) | no | [2026-12-27](../decisions.md#2026-12-27-a-milestone-passes-on-its-small-version) |
| ruff and basedpyright check formatting, docstrings, types and the tests too | `make check` | no | [2026-12-27](../decisions.md#2026-12-27-ruff-and-basedpyright-check-formatting-docstrings-types-and-the-tests-too) |
| Values of RBCS-F and E3CS that their papers leave open | `selection/rbcs_f.py`, `selection/e3cs.py` | [draft](../thesis-additions/mechanism-review.md) | [2026-12-28](../decisions.md#2026-12-28-values-that-the-papers-of-rbcs-f-and-e3cs-leave-open-m5-issues-62-and-63) |
| How RBCS-F and E3CS fit this study: the target rate, the unit of time, and E3CS with the floor | `selection/rbcs_f.py`, `selection/e3cs.py` | no | [2026-12-28](../decisions.md#2026-12-28-how-rbcs-f-and-e3cs-fit-this-study-m5-issues-62-63-and-64) |
| Every mechanism gets the same facts from the round loop, and the floor works around any of them | `selection/base.py`, `selection/floor.py` | no | [2026-12-28](../decisions.md#2026-12-28-what-every-selection-mechanism-gets-from-the-round-loop) |
| Check 4 compares every number with a second writing of the equations and has to reject wrong versions | `experiments/check4/` | [draft](../thesis-additions/validation-checks.md) | [2026-12-28](../decisions.md#2026-12-28-validation-check-4-built-m5-issue-96) |
| Check 3 counts the floor again from the records, in every run with a floor | `experiments/check3/`, `metrics/floor_audit.py` | no | [2026-12-29](../decisions.md#2026-12-29-validation-check-3-counts-the-participation-floor-again-from-the-records-m5) |
| Experiment 2 runs all three mechanisms, and its best one goes into Experiment 3 | `experiments/exp2/` | [draft](../thesis-additions/experiment-2-three-mechanisms.md) | [2026-12-29](../decisions.md#2026-12-29-experiment-2-runs-all-three-mechanisms-and-its-best-one-goes-into-experiment-3-m5-issue-114) |
| Experiment 3 with a method, K and floor given by hand, marked as a trial | `experiments/adapted_setup.py` | no | [2026-12-30](../decisions.md#2026-12-30-experiment-3-is-planned-from-experiment-2s-choice-or-from-values-given-by-hand-m6-issue-99) |
| Every scenario of Experiment 1 tested against S0, and "cannot decide" as an answer | `reporting/exp1_paired.py`, `stats/compare.py` | [draft](../thesis-additions/paired-tests.md) | [2026-12-30](../decisions.md#2026-12-30-paired-tests-holm-correction-and-the-outperform-verdict-built-m6-issues-83-to-86-and-88), [changed the same day](../decisions.md#2026-12-30-equal-seeds-are-a-finding-too-few-seeds-are-not) |
| Only an experiment's own seeds give a result | `reporting/trial.py` | no | [2026-12-30](../decisions.md#2026-12-30-only-an-experiments-own-seeds-give-a-result) |
| Experiment 3's verdict table and its tables of every measure and tier | `reporting/exp3_tables.py` | no | [2026-12-30](../decisions.md#2026-12-30-experiment-3-ends-with-its-tables-and-figures-m6-issues-99-102-and-103) |
| The check of the results also finds damaged, outdated and unequal runs, and stops a result | `experiments/completeness.py`, `experiments/pairing.py` | no | [2026-12-31](../decisions.md#2026-12-31-no-result-without-a-completeness-check-m6-issues-81-and-82) |
| Experiment 3 tests two measures, not all five | `stats/families.py` | [draft](../thesis-additions/paired-tests.md) | [2026-12-31](../decisions.md#2026-12-31-experiment-3-tests-two-measures-not-all-five-m6) |
| A missing experiment leaves the others standing, and what it leaves open is named | `study/remake.py` | no | [2027-01-02](../decisions.md#2027-01-02-all-results-of-experiments-1-to-3-come-from-one-command-m7-issue-119) |
| The main numbers of the tables are worked out a second time, without the code that made the tables | `study/second_count.py` | no | [2027-01-02](../decisions.md#2027-01-02-results-are-checked-against-their-runs-m7-issue-119) |
| The check of the results asks for a clean checkout, one version of the code and the frozen settings | `study/origin_check.py`, `study/code_versions.py` | no | [2027-01-02](../decisions.md#2027-01-02-results-are-checked-against-their-runs-m7-issue-119) |
| A run counts as made from a clean checkout while results or papers are changed | `logging/provenance.py` | no | [2027-01-02](../decisions.md#2027-01-02-what-makes-a-checkout-clean-m7-issue-119) |
| What "the same direction" means for a zero, a tiny difference, a missing variant and an open verdict | `stats/robustness.py` | no | [2027-01-02](../decisions.md#2027-01-02-when-a-finding-counts-as-robust-settled-before-the-sensitivity-runs-m8-issue-87) |
| The verdicts and the flips as tables of their own beside T-sens | `reporting/robustness.py`, `reporting/robustness_tables.py` | no | [2027-01-02](../decisions.md#2027-01-02-the-robustness-table-shows-what-it-lacks-m8-issues-87-and-102) |
| T-sens names the variants that have the main run's numbers and cannot disagree | `reporting/same_numbers.py` | no | [2027-01-02](../decisions.md#2027-01-02-the-robustness-table-shows-what-it-lacks-m8-issues-87-and-102) |
| A variant is compared only when it is the main run with its one change | `reporting/one_change.py` | no | [2027-01-02](../decisions.md#2027-01-02-the-robustness-table-shows-what-it-lacks-m8-issues-87-and-102) |
| A surge variant makes its own tau at Experiment 1's K, from runs of its own | `experiments/sensitivity.py`, `reporting/tau_times.py` | no | [2027-01-02](../decisions.md#2027-01-02-each-sensitivity-variant-is-an-experiment-of-its-own-m8-issues-100-and-154) |
| How often selected stations were late in the two noise variants, as a table | `reporting/late_table.py` | no | [2027-01-02](../decisions.md#2027-01-02-each-sensitivity-variant-is-an-experiment-of-its-own-m8-issues-100-and-154) |
| The commands for all results ask for the sensitivity runs only once one of them is begun | `study/remake.py`, `study/extent.py` | no | [2027-01-02](../decisions.md#2027-01-02-each-sensitivity-variant-is-an-experiment-of-its-own-m8-issues-100-and-154) |
| A page that explains the computer science contribution and what it shares with the published methods | `selection/floor.py` | [draft](../thesis-additions/cs-contribution.md) | [2027-01-02](../decisions.md#2027-01-02-a-page-on-the-computer-science-contribution) |
| A command that follows every result, and every number of a text, back to its runs | `trace/check.py`, `trace/chapter.py` | no | [2027-01-02](../decisions.md#2027-01-02-every-result-leads-back-to-its-runs-m9-issue-104) |
| The hash of every result file beside it, so that a changed number is noticed | `reporting/origin.py` | no | [2027-01-02](../decisions.md#2027-01-02-a-changed-number-is-noticed-in-every-table-m9-issue-118) |
| The list of archived runs is public, and the archives with a value per station are not | `trace/archive.py`, `trace/run_lists.py` | no | [2027-01-02](../decisions.md#2027-01-02-every-result-leads-back-to-its-runs-m9-issue-104) |
| A test run at real stations after the thesis results (M10) | planned | no | [2026-12-26](../decisions.md#2026-12-26-real-deployment-is-the-last-milestone-m10) |
| The repository made ready for others to use, with an installable package (M11) | planned | no | [2026-12-27](../decisions.md#2026-12-27-open-source-readiness-is-a-milestone-of-its-own-m11) |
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
set. What it gives goes into [`docs/run-experiments.md`](../run-experiments.md#what-each-experiment-gives-for-the-report) and into [the
list of tables and figures](#which-table-or-figure-answers-which-question).

Keep a diagram small: at most 18 boxes, at most 36 characters in a line of a box, plain words first and the module
after them. Copy the first line and the two styles of another diagram, and write a sentence or two under it on how to
read it. Leave out every number that is a result, and every station name. Write the text on an arrow as `-->|"text"|`.

`uv run python scripts/check_diagrams.py` says what is wrong: a line that is no Mermaid, a module, file, command,
setting, section or equation that does not exist, a missing link from this page, or a link that leads nowhere.
`tests/test_diagrams.py` runs the same with every `make check`. It cannot tell whether an arrow is true or whether the
picture is clear, so compare it with the code and look at it on GitHub, in the light and in the dark theme.

## Every research question in detail

Use this table to check that every research question has code, a metric, an experiment, an output and a
milestone, and that nothing is built without a reason in the thesis. Sections refer to the Dec 25 doc.

M10 (real deployment) has no row on purpose. It starts after CP9 and answers no
research question, so nothing it produces is reported as a thesis result (Yash, Dec 26, `docs/decisions.md`).

M11 (open-source readiness) has no row in the table below for the same reason (Yash, Dec 27). Its tasks trace back to
Yash's brief instead, in "Open-source brief to task" at the end.

| RQ | Objective | Ch3 | Modules | Config keys | Metrics | Experiment / check | Outputs | Milestone |
|---|---|---|---|---|---|---|---|---|
| Settings fixed before any question (no RQ of its own) | SO3 | 3.4.10, 3.5 | `experiments.tuning`, `experiments.pilot`, `experiments.freeze` | `exp.tuning_grid`, `exp.pilot_rule`, `model.*`, `train.*`, `fl.T` | overall validation BA (Eq 3.18) | Tuning (108 combinations, S0) and pilot (T = 150, S0), with the baseline and the validation months only | T-tune, T-pilot | M4 |
| RQ1 mechanism best suited | SO1 | 3.2 | `selection` (f3ast, rbcs_f, e3cs), `experiments.validation` check 4 | `selection.mechanism`, `selection.<mech>.*` | criteria met per mechanism; reference behaviour | Validation check 4 ([its diagram](11-experiments.md#how-check-4-decides)) | `docs/mechanism_review.md`, `check4.md`, `check4.csv`, `check4.png` | M5 |
| RQ2 how counts, levels and gaps differ; scenarios supported | SO2 | 3.3, 3.3.2, 3.3.3, 3.3.4, 3.3.5, Table 3.2 | `data.*`, `availability.tiers`, `availability.scenarios` | `labels.*`, `features.*`, `splits.*`, `tiers.*`, `availability.*` | class shares per split; per-station registered counts, level frequencies, zero-allocation share; tier ranges | Data checks; validation check 2 | T-data-1, T-data-2, T-data-3, T-tier, `check2.csv` | M1, M2 |
| RQ3 baseline under intermittency | SO3 build, SO4(a) | 3.4.1, 3.5 Exp 1 | `selection.baseline`, `engine`, `metrics`, `experiments.exp1` | `availability.scenario`, `fl.K`, `fl.T` | u(s), min u, stations below 0.10, overall BA, station BA (tier means, lowest 10%) | Experiment 1 (S0 to S4), validation check 1 | T-exp1, T-exp1-tiers, T-exp1-paired, F-1, F-2, F-3, `tau.json`, `check1.md` | M4, M7 |
| RQ4 configuration meeting the participation target | SO3 floor, SO4(b) | 3.4.5, 3.4.10, 3.5 Exp 2 | `selection.floor`, the three mechanism plugins, `experiments.exp2` (the rule in `exp2/choice.py`), `reporting.exp2` | `selection.floor.rho`, `fl.K`, `exp2.participation_target`, `exp2.feasible_if` | feasibility (u(s) >= 0.10; every seed is an `ASSUMPTION`), overall val BA, floor slot share, rounds with a station behind the floor that waited, floor violations | Experiment 2 (13 configs for each of 3 mechanisms, S2; [how it chooses](11-experiments.md#how-the-configuration-is-chosen)), validation check 3 | T-exp2, T-exp2-best, F-4, `exp2_choice.json`, `check3.md` | M5, M6, M7 |
| RQ5 when it outperforms, at what time cost | SO4(c) | 3.5 Exp 3, 3.5.3, 3.5.4, 3.5.5 | `experiments.exp3`, `experiments.sensitivity`, `stats`, `timing` | `exp3.scenarios`, `stats.outperform_rule`, `sensitivity.variants`, `timing.*` | u(s), min u, overall and station BA, time to tau (Eq 3.19), round duration (Eq 3.20); outperform verdict | Experiment 3 (S0 to S4), sensitivity (7 variants; [how one is run](11-experiments.md#how-a-variant-is-run)) | T-exp3-verdict, T-exp3, T-exp3-measures, T-exp3-tiers, T-late, T-sens, T-sens-verdict, T-sens-flips, F-1, F-2, F-3, F-5, F-6 | M6, M7, M8 |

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

## Open-source brief to task (M11)

Yash's brief of Dec 27 has seven phases and asks for one final report. No task here answers a research question.

| Part of the brief | Task | Issue | What comes out |
|---|---|---|---|
| Phase 1, repository audit | T-OSS-01 | #192 | `docs/OPEN_SOURCE_READINESS_AUDIT.md` |
| Phase 2, project identity | T-OSS-02 | #193 | README, description and topics |
| Phase 3, licensing audit | T-OSS-03, T-OSS-04 | #194, #195 | record of owners and licenses; the owners' decision |
| Phase 4, documentation and governance | T-OSS-05, T-OSS-06, T-OSS-08 | #196, #197, #199 | contribution guide and code of conduct; security policy; changelog |
| Phase 5, engineering readiness | T-OSS-06, T-OSS-07 | #197, #198 | scan for secrets and private data; checked setup, tests and reproduction |
| Phase 6, release readiness | T-OSS-08 | #199 | release draft, no tag |
| Phase 7, application | T-OSS-09 | #200 | brief for Yash, outside the repository |
| Not in the brief: Yash's wish for a Python package, Dec 27 | T-OSS-11 | #204 | wheel for a GitHub release, made-up dataset, example |
| Final report | T-OSS-10 | #201 | final state of the audit file |
