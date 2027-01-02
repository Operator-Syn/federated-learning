# 14. TODO Checklists

IDs are stable so commits and issues can reference them (`T-DATA-07`). Each line is one small task with a
test where it applies. The milestone in brackets is where it belongs.

## Setup [M0]

- [ ] T-SETUP-01 Create repo `thesis-fl-sim` (private), Python 3.11 project with `uv`, package `src/ambagai`.
- [ ] T-SETUP-02 `.gitignore`: `data/raw/`, `data/interim/`, `data/processed/`, `runs/`, `*.xlsx`, `.venv/`; test that asserts it.
- [ ] T-SETUP-03 Dependencies core (`torch numpy pandas pyarrow openpyxl scikit-learn scipy statsmodels pydantic pyyaml typer matplotlib rich joblib`), extras `dev` (`pytest ruff pre-commit mypy hypothesis`), `nvflare`. `flwr[simulation]` is a core dependency since it is the default engine (Dec 26).
- [ ] T-SETUP-04 Pre-commit with ruff lint and format; `make check` (or `just`) runs ruff and pytest.
- [ ] T-SETUP-05 Copy this plan into `docs/plan/`; create `docs/decisions.md` and `docs/mechanism_review.md` with headings.
- [ ] T-SETUP-06 Copy the 31 workbooks into `data/raw/` (local only).

## Config [M0]

- [ ] T-CFG-01 Pydantic models for every section of `04-config-reference.md` with defaults and allowed values.
- [ ] T-CFG-02 Derived values: `f3ast.beta = 1/T`, `f3ast.r0 = K/47`, `timing.model_size` from the model.
- [ ] T-CFG-03 YAML layering: base -> experiment -> CLI `--set key=value`; save resolved config.
- [ ] T-CFG-04 Config hash (stable JSON of the resolved config) used in condition IDs.
- [ ] T-CFG-05 Registries for mechanism, model, engine, timing option, scenario, label series, scaling.
- [ ] T-CFG-06 Validation rules: K in 1..47; rho in [0, 1); baseline ignores rho; `exclude_current_month` must be true; `shared_across_approaches` must be true.
- [ ] T-CFG-07 Write `configs/base.yaml`, scenario, mechanism, model and experiment YAMLs listed in 03.

## CLI [M0, grows later]

- [ ] T-CLI-01 `ambagai config show`, `data build`, `data report`, `run --config --seed`, `exp <name>`,
      `results check|collect|report`, `validate check1..check4`.

## Data [M1]

- [ ] T-DATA-01 Port `parse_blocks.py` into `ingest.py`; output `interim/cells.parquet`; assert 47 rows per block.
- [ ] T-DATA-02 Confirm the stock balance column offset and add it to the cells table.
- [ ] T-DATA-03 `clean.py`: typed values, blank vs zero kept apart, `out_of_stock`, `refused`, trimmed names, `station_id` via `station_ids.csv`.
- [ ] T-DATA-04 Artefact flags: Metformin May 2025 distributed copy; Telmisartan Oct 2025 blank registered; any other blank registered cells listed.
- [ ] T-DATA-05 `relabel.py`: month from block position, misspelling map, band year relabels from `year_rules.yaml`, Amlodipine 10 mg band 2 year from config.
- [ ] T-DATA-06 `window.py`: Jan 2024 to Dec 2025, unique (station, medicine, month) assertion.
- [ ] T-DATA-07 `checks.py`: every expected count from 05; cleaning log that lists checks with zero findings.
- [ ] T-DATA-08 `labels.py`: Eq 3.3 and 3.4 on either series (registered or allocation); 6 positive months needed; zero months excluded as not supplied; `missing_current`; `label_reason` column.
- [ ] T-DATA-09 Label tests: hand series for each class; boundary values exactly 0.7 M and 1.5 M are usual; no-history case; even-count median.
- [ ] T-DATA-10 Regression test against `reference/ch3_labels_now_output.txt` for the four variants.
- [ ] T-DATA-11 `features.py`: every feature in the 05 table with config toggles, both series always included, `not_supplied_lag1..3` flags; flat and sequence views.
- [ ] T-DATA-12 Leakage tests (perturb month t, assert target t features unchanged).
- [ ] T-DATA-13 Scaling options `log1p`, `client_zscore`, `global_zscore` (the last flagged in logs).
- [ ] T-DATA-14 `medicine_groups.csv` with the five groups (mapping in 05, confirm with Yash).
- [ ] T-DATA-15 `splits.py` by target month; history months never targets.
- [ ] T-DATA-16 `clients.py`: 47 client datasets, n(s), pooled val and test with `station_id`.
- [ ] T-DATA-17 `characterize.py`: per-station table (usable rows per split, zero shares, level distribution, CV of P, exclusions, medicines supplied, tier).
- [ ] T-DATA-18 `data report`: T-data-1, T-data-2, T-data-3 as CSV and Markdown.
- [ ] T-DATA-19 Manifests with input hashes so unchanged stages are skipped.
- [ ] T-DATA-20 Update `notebooks/01_eda.ipynb` from the EDA prompt, switched to the current Ch3 label rule and split, reading processed data only.

## Availability [M2]

- [ ] T-AV-01 `tiers.py`: zero-allocation share per station, 16/15/16 split, assertions against Ch3.
- [ ] T-AV-02 Random tier assignment from the availability stream (sensitivity).
- [ ] T-AV-03 S0, S1, S2, S4 generators (independent Bernoulli matrices).
- [ ] T-AV-04 S3 Markov generator (Eq 3.5), first state Bernoulli(pi).
- [ ] T-AV-05 Tests: long-run rates, S3 outage length vs L, lambda = 0 equals independent, determinism.
- [ ] T-AV-06 Save `availability.npy` and `tiers.json` in each run folder.

## Timing [M2]

- [ ] T-TIME-01 Log-normal draws for u(s), b(s) with sigma 0.75, clipped at the 5th and 95th percentiles.
- [ ] T-TIME-02 Eq 3.15 round time; model size B from parameter count.
- [ ] T-TIME-03 Eq 3.16 deadline with `deadline_scale`.
- [ ] T-TIME-04 Round duration rule (all returned: slowest; otherwise D); empty-round duration from config.
- [ ] T-TIME-05 Count and log stations with d(s) > D.
- [ ] T-TIME-06 Trace option interface (`trace_file`), stub until a trace is chosen.
- [ ] T-TIME-07 `predicted` deadline stub raising `NotImplementedError`.
- [ ] T-TIME-08 Tests: percentile ratio, clipping, hand example of d(s), determinism across approaches.
- [ ] T-TIME-09 Speeds that change every round (`timing.per_round_jitter`), off by default, with late updates dropped, for the noise sensitivity runs.

## Models and training [M3]

- [ ] T-MOD-01 MLP with configurable hidden sizes; LSTM with static-feature concat.
- [ ] T-MOD-02 `params.py`: get/set, add, subtract, scale, flatten hash, parameter count.
- [ ] T-TRN-01 Class weights per station (balanced formula in 08) with missing-class handling.
- [ ] T-TRN-02 Local trainer: SGD, E epochs, batch 16, shuffle from `local(s, t)` stream, fresh optimizer each round.
- [ ] T-TRN-03 Centralized trainer on pooled training rows (validation check 1).
- [ ] T-TRN-04 Tests listed in 08.

## Selection and aggregation [M3 baseline, M5 others]

- [ ] T-SEL-01 `Selector` protocol and `RunContext` (n(s), K, T, streams).
- [ ] T-SEL-02 Baseline uniform sampler without replacement, `sees_availability = False`.
- [ ] T-SEL-03 FedAvg aggregator (Eq 3.6) with empty-round carry-over.
- [ ] T-SEL-04 F3AST: data shares (Eq 3.7), H(r) (Eq 3.8), score selection (Eq 3.9), rate update (Eq 3.10), aggregation (Eq 3.11), r0 and beta (Eq 3.13, 3.14).
- [ ] T-SEL-05 Floor wrapper (Eq 3.12), furthest behind first, tie break from config, logs floor picks.
- [ ] T-SEL-06 Floor tests: rho = 0 identity, guarantees (a) (b) (c), regression vs `floor_sim.py`.
- [ ] T-SEL-07 Read T. Huang et al. (2021); write RBCS-F spec into `docs/mechanism_review.md` with page refs; implement; rho = 0 test.
- [ ] T-SEL-08 Read T. Huang et al. (2022); write E3CS spec; implement with failed-update replacement; rho = 0 test.
- [ ] T-SEL-09 E3CS floor: floor stations from V(t) only (Eq 3.12), E3CS's own rule from all 47; test that an unreachable behind station is never a floor pick.
- [ ] T-SEL-10 Log mechanism state per round (rates, queues, probabilities, weight sums).

## Engine [M3, M5]

- [ ] T-ENG-01 `seeds.py`: named streams from `SeedSequence`; `local(s, t)` derivation.
- [ ] T-ENG-02 Native round loop as in 02, including V(t), returned, unreachable sets and stations with d(s) > D (`timing.timeout_reachable`).
- [ ] T-ENG-03 Per-round validation evaluation; final test evaluation with per-station results.
- [ ] T-ENG-04 Determinism settings and determinism test.
- [ ] T-ENG-05 Paired-run test: baseline and adapted share availability, timing and initial weights.
- [ ] T-ENG-06 Flower engine with a custom Strategy; equivalence test vs native on 10 rounds. Built early, in M3 (Yash, Dec 26).
- [ ] T-ENG-07 Process pool runner with `torch.set_num_threads(1)` per worker and resume by config hash.

## Metrics [M4]

- [ ] T-MET-01 Participation u(s), selection rate, min u, count below the participation target 0.10 (and below rho for the floor audit), tier means, Jain's index.
- [ ] T-MET-02 Overall BA, per-class recall, confusion matrix (pooled test).
- [ ] T-MET-03 Station BA with present-classes rule and flags; lowest 10% mean; tier means and gap.
- [ ] T-MET-04 Time to threshold from round log and `tau.json`; reached flag.
- [ ] T-MET-05 Round duration RD(t) by Eq 3.20 (unreachable counts as D), run mean over T, total time.
- [ ] T-MET-06 `summary.json` writer with every field in 10.

## Logging and results [M4, M6]

- [ ] T-LOG-01 Run folder writer (files in 12), provenance with git commit and versions.
- [ ] T-LOG-02 `rounds.parquet`, `station_rounds.parquet`, `mechanism_state.parquet` schemas.
- [ ] T-LOG-03 `results check` completeness and pairing check.
- [ ] T-LOG-04 `results collect` to one table per experiment.

## Statistics [M6]

- [ ] T-STAT-01 Mean and 95% t interval; optional bootstrap.
- [ ] T-STAT-02 Wilcoxon signed-rank wrapper (exact, two-sided, zero-difference handling).
- [ ] T-STAT-03 Holm correction; test vs statsmodels.
- [ ] T-STAT-04 Family definitions per experiment from config.
- [ ] T-STAT-05 Robustness table across sensitivity variants (sign agreement, outperform verdict).
- [ ] T-STAT-06 Outperform rule for RQ5: min participation significantly higher and overall BA not significantly lower (Wilcoxon, Holm).

## Experiments [M4 to M8]

- [ ] T-EXP-01 Planner: expand YAML grids into (condition, seed) jobs; Exp 2 exclusion rho > K/47 (13 configs per mechanism, 39 in all).
- [ ] T-EXP-02 Tuning experiment and freeze step (writes chosen values to `configs/base.yaml` and `decisions.md`).
- [ ] T-EXP-02b Set `timing.median_bandwidth` in `configs/base.yaml` from the chosen model and E, so that training and upload take equal time at a typical station (formula under Q7 in 15); record it in `decisions.md`. Before the T pilot and Exp 1 [M4].
- [ ] T-EXP-03 T pilot (baseline, S0, K = 10) and the T-rising rule; raise T if needed [M4].
- [ ] T-EXP-03b Exp 2 pilot (each adapted mechanism, S2, K = 10, rho = 0.10) after M5; reuse its runs as those Exp 2 cells [M6].
- [ ] T-EXP-04 Validation check 1 (K = 47, S0 vs centralized).
- [ ] T-EXP-05 Validation check 2 (observed vs assigned availability, all scenarios).
- [ ] T-EXP-06 Validation check 3 (floor rule audit from `rounds.parquet`).
- [ ] T-EXP-07 Validation check 4 (reference behaviour per mechanism).
- [ ] T-EXP-08 Experiment 1 config and run; write `tau.json`.
- [ ] T-EXP-09 Experiment 2: run the grid for F3AST, RBCS-F and E3CS, feasibility (participation target 0.10 in every seed, an `ASSUMPTION`; fallback 0.05), one choice among all three by val BA, grid-edge extension for the winner, floor slot share, violations.
- [ ] T-EXP-10 Experiment 3: both approaches over 8 scenario conditions with the chosen (K, rho); reuse Exp 1 baseline runs only if K = 10, else rerun the baseline at the chosen K; assert equal K before pairing.
- [ ] T-EXP-11 Sensitivity variants (surge 1.3, surge 2.0, random tiers, deadline x0.5, x1.5); labels rebuilt for the surge variants.
- [ ] T-EXP-12 Noise sensitivity variants (`round_noise_low`, `round_noise_high`): Exp 3 with speeds that change every round and late updates dropped; adds two columns to T-sens [M8].

## Reporting [M6 to M9]

- [ ] T-REP-01 Matplotlib style file; tier colour order fixed.
- [ ] T-REP-02 Tables T-data-1 to T-sens as CSV and Markdown with `.meta.json` sidecars.
- [ ] T-REP-03 Figures F-1 to F-6 as PNG and PDF.
- [ ] T-REP-04 `results/README.md` mapping outputs to RQs, SO4 parts and Ch3 metrics (use `16-traceability.md`).

## Deployment [M10, after CP9]

None of these starts before CP9 passes. Details and acceptance are in the GitHub issues and in M10 of
`13-milestones-and-checkpoints.md`.

- [ ] T-DEP-01 Server and station programs over a network, reusing the simulation's selection, training and aggregation code (needs T-ENG-06); per-class counts instead of pooled test rows; test of what leaves a station.
- [ ] T-DEP-02 Prepare one station's own records on the station: same labels and features as the 47-station build, typo checks on its own history, corrections kept locally.
- [ ] T-DEP-03 Secure connections: TLS only, certificate checks and renewal, stations open no port to the network; keys never committed.
- [ ] T-DEP-04 Sign-in for each node: one key pair per station, unknown and removed stations refused, lost-key drill, named operators.
- [ ] T-DEP-05 Station registration and setup: hardware check, install guide for non-technical staff, station id kept when a computer is replaced.
- [ ] T-DEP-06 Offline behaviour: round deadline in real time, power and connection loss, late updates, server restart, predictions while offline.
- [ ] T-DEP-07 Updates: version check, staged rollout, rollback, stations that missed updates, only trusted code runs on a station.
- [ ] T-DEP-08 Comparison with the simulation: same selections and same model with the same inputs; replay of the test run.
- [ ] T-DEP-09 Test run at barangay health stations, after a rehearsal and with every approval complete.
- [ ] T-DEP-10 Dataset profiles so the pipeline serves other medicine categories; LRD first, with unchanged results.

## Open-source readiness [M11, when Yash says so]

None of these starts before Yash says so. Details and acceptance are in the GitHub issues and in M11 of
`13-milestones-and-checkpoints.md`, which also shows their order.

- [ ] T-OSS-01 Audit the repository in ten areas; write `docs/OPEN_SOURCE_READINESS_AUDIT.md` with evidence, priority and needed approval for each finding (#192).
- [ ] T-OSS-02 README, package description, GitHub description and topics match what is built; implemented, planned and experimental parts are marked (#193).
- [ ] T-OSS-03 Record who owns each part and under which license: code, thesis template, papers, logos, dependencies (#194).
- [ ] T-OSS-04 Recommend a license and add it only after the owners approve it (#195).
- [ ] T-OSS-05 `CONTRIBUTING.md` and `CODE_OF_CONDUCT.md`; maintainers named only after they confirm (#196).
- [ ] T-OSS-06 `SECURITY.md`; scan for secrets and private data, with the findings to Yash only (#197).
- [ ] T-OSS-07 Setup, tests, CI and reproduction checked as an outside contributor, with unchanged results (#198).
- [ ] T-OSS-08 `CHANGELOG.md` and a release draft; no tag and no release (#199).
- [ ] T-OSS-09 Application brief for Yash, kept out of the repository; read the program's page again first (#200).
- [ ] T-OSS-10 Final report: status of every item, changes, open decisions, check results, blockers (#201).
- [ ] T-OSS-11 Installable `ambagai` package for GitHub releases, PyPI later: settings and reference files inside, a made-up dataset for a first run, no papers in the archive (#204). Only once the thesis results are stable.

## Documentation and decisions [all milestones]

- [ ] T-DOC-01 Keep `docs/decisions.md` current (date, decision, who decided, supporting runs).
- [ ] T-DOC-02 Fill `docs/mechanism_review.md` (five criteria x three mechanisms plus the excluded ones from Ch3 3.2: MIFA, FedBuff, ColRel, FedBalancer, Power-of-Choice, FairFedCS).
- [ ] T-DOC-03 Move answered questions from `15-...md` into `decisions.md`.
- [ ] T-DOC-04 Repository README: setup, data placement, one command per milestone.
