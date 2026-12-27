# 16. Traceability: Research Question to Code to Output

Use this table to check that every research question has code, a metric, an experiment, an output and a
milestone, and that nothing is built without a reason in the thesis. Sections refer to the Dec 25 doc.

M10 (real deployment) has no row on purpose. It starts after the evaluation is frozen at CP9 and answers no
research question, so nothing it produces is reported as a thesis result (Yash, Dec 26, `docs/decisions.md`).

M11 (open-source readiness) has no row in the table below for the same reason (Yash, Dec 27). Its tasks trace back to
Yash's brief instead, in "Open-source brief to task" at the end.

| RQ | Objective | Ch3 | Modules | Config keys | Metrics | Experiment / check | Outputs | Milestone |
|---|---|---|---|---|---|---|---|---|
| RQ1 mechanism best suited | SO1 | 3.2 | `selection` (f3ast, rbcs_f, e3cs), `experiments.validation` check 4 | `selection.mechanism`, `selection.<mech>.*` | criteria met per mechanism; reference behaviour | Validation check 4 | `docs/mechanism_review.md`, `check4.md` | M5 |
| RQ2 how counts, levels and gaps differ; scenarios supported | SO2 | 3.3, 3.3.2, 3.3.3, 3.3.4, 3.3.5, Table 3.2 | `data.*`, `availability.tiers`, `availability.scenarios` | `labels.*`, `features.*`, `splits.*`, `tiers.*`, `availability.*` | class shares per split; per-station registered counts, level frequencies, zero-allocation share; tier ranges | Data checks; validation check 2 | T-data-1, T-data-2, T-data-3, T-tier, `check2.csv` | M1, M2 |
| RQ3 baseline under intermittency | SO3 build, SO4(a) | 3.4.1, 3.5 Exp 1 | `selection.baseline`, `engine`, `metrics`, `experiments.exp1` | `availability.scenario`, `fl.K`, `fl.T` | u(s), min u, stations below 0.10, overall BA, station BA (tier means, lowest 10%) | Experiment 1 (S0 to S4), validation check 1 | T-exp1, F-1, F-2, F-3, `tau.json` | M4, M7 |
| RQ4 configuration meeting the participation target | SO3 floor, SO4(b) | 3.4.5, 3.4.10, 3.5 Exp 2 | `selection.floor`, mechanism plugin, `experiments.exp2` | `selection.floor.rho`, `fl.K`, `exp2.participation_target`, `exp2.feasible_if` | feasibility (u(s) >= 0.10; every seed is an `ASSUMPTION`), overall val BA, floor slot share, floor violations | Experiment 2 (13 configs, S2), validation check 3 | T-exp2, F-4, `exp2_choice.json`, `check3.md` | M5, M6, M7 |
| RQ5 when it outperforms, at what time cost | SO4(c) | 3.5 Exp 3, 3.5.3, 3.5.4, 3.5.5 | `experiments.exp3`, `experiments.sensitivity`, `stats`, `timing` | `exp3.scenarios`, `stats.outperform_rule`, `sensitivity.variants`, `timing.*` | u(s), min u, overall and station BA, time to tau (Eq 3.19), round duration (Eq 3.20); outperform verdict | Experiment 3 (S0 to S4), sensitivity (5 variants) | T-exp3, T-sens, F-1, F-5, F-6 | M6, M7, M8 |

## Equation to code

| Eq | What | Module |
|---|---|---|
| 3.1, 3.2 | requirement R and allocation gap G | `data/features.py` |
| 3.3, 3.4 | 12-month median and demand level (six positive months, zero = no label) | `data/labels.py` |
| 3.5 | Markov outage transitions and expected outage length | `availability/markov.py` |
| 3.6 | FedAvg aggregation | `selection/aggregators.py` |
| 3.7 to 3.11 | F3AST data share, variance, score, rate update, aggregation | `selection/f3ast.py` |
| 3.12 | participation floor set | `selection/floor.py` |
| 3.13, 3.14 | F3AST starting rate and rate step | `selection/f3ast.py` |
| 3.15, 3.16 | station round time and deadline | `timing/round_time.py` |
| 3.17 | participation rate | `metrics/participation.py` |
| 3.18 | balanced accuracy | `metrics/balanced_accuracy.py`; per station and tier `metrics/station_scores.py`, `metrics/tier_means.py` |
| 3.19 | threshold tau | `metrics/threshold.py`, stored by `metrics/tau_file.py` |
| 3.20 | round duration | `timing/round_time.py`, `metrics/duration.py` |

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
