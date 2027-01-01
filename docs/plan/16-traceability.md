# 16. Traceability: Research Question to Code to Output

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
