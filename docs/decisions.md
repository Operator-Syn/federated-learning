# Decisions

This log records each decision with the date, what was decided, who decided it, and the supporting runs. Entries are added in date order as decisions are made.

## 2026-12-25: Build target is the existing public repository

- **Date:** 2026-12-25
- **Decision:** Build in the existing public `Operator-Syn/federated-learning` repository instead of creating a new private `thesis-fl-sim` repository. This overrides plan T-SETUP-01 and rule 4 of the plan rules; the partner-data rule still excludes `data/raw/`, `runs/` and station names from the public repository.
- **Decided by:** Yash
- **Supporting runs:** none (scaffold)

## 2026-12-25: Python 3.13 for the scaffold

- **Date:** 2026-12-25
- **Decision:** The scaffold uses Python 3.13, the interpreter pinned by the existing repository, while the plan names Python 3.11.
- **Decided by:** Existing repository pin, recorded for Yash
- **Supporting runs:** none (scaffold)

## 2026-12-25: Public plan copy redacts station names

- **Date:** 2026-12-25
- **Decision:** The `docs/plan/` copy in the public repository redacts station names. Named examples become generic descriptions, and `docs/plan/reference/data-check-outputs/station_zero_share.txt` labels the ten station rows `station_01` to `station_10` in file order. Partner identifiers found in the reference scripts are removed as well.
- **Decided by:** Gil, under the AGENTS.md partner-data rule
- **Supporting runs:** none (scaffold)

## 2026-12-25: Implementation options stay modular

- **Date:** 2026-12-25
- **Decision:** Every implementation choice the thesis leaves open (selection mechanism, model, engine, timing option, availability scenario, label series, feature scaling, deadline rule) stays modular: one module plus one registry entry per option, chosen by config.
- **Decided by:** Yash
- **Supporting runs:** none (scaffold)

## 2026-12-25: Flower is the default FL engine, with native and NVIDIA FLARE as switches

- **Date:** 2026-12-25
- **Decision:** Flower (`flwr[simulation]`) is the default engine. The native PyTorch/NumPy engine and NVIDIA FLARE (`nvflare`) remain selectable engines behind the same `engine.name` config switch. This overrides the plan default (`engine.name: native`) and the native-first default in plan question Q13.
- **Rationale:** The contribution is the inclusion-aware selection algorithm for intermittent connectivity, not the FL framework. The framework is an implementation convenience; selection, availability, timing, training and metrics stay framework-free, and engines are adapters behind the same interfaces.
- **Decided by:** Yash
- **Supporting runs:** none (scaffold; M0 registers the engine options only)

## 2026-12-25: Project and simulation package renamed to AmbagAI

- **Date:** 2026-12-25
- **Decision:** The project, simulation package and CLI are named AmbagAI: package `src/ambagai/`, command `ambagai`, distribution name `AmbagAI`, config environment variable `AMBAGAI_CONFIG_DIR`. This supersedes the plan's provisional `fedsurge` name and the old `fl-thesis` distribution name. The README displays `AmbagAI` as the project title before the thesis title, which stays verbatim from the thesis paper. The existing `src/fl_thesis` EDA helpers and notebook kernelspec remain repository infrastructure.
- **Decided by:** Yash
- **Supporting runs:** none (rename before M1)

## 2026-12-26: M1 data pipeline built

- **Date:** 2026-12-26
- **Decision:** `ambagai data build` runs plan stages 1 to 10 (ingest, clean, relabel, window, labels, features, splits, clients, checks) and `ambagai data report` writes T-data-1, T-data-2 and T-data-3. The default label variant (registered, six positive months, zero excluded) and the allocation variant reproduce `docs/plan/reference/ch3_labels_now_output.txt` (8,009 / 2,058 / 2,066 and 8,013 / 2,094 / 2,068), and all 48 expected-count checks from plan chapter 05 pass on the 31 workbooks listed in `data/lrd-manifest.json`.
- **Assumed:** the choices listed under 2026-12-26 in `docs/plan/15-assumptions-and-open-questions.md` ("Raised during implementation").
- **Decided by:** Yash asked for M1 (Dec 26); the label rules are his Dec 20 answers already in the plan
- **Supporting runs:** `ambagai data build` cleaning log (`data/processed/cleaning_log.md`, local only) and `tests/test_data_real.py`, which runs the four reference label variants when the workbooks are on disk

## 2026-12-26: Station ids are built locally, not committed

- **Date:** 2026-12-26
- **Decision:** The plan puts a 47-row `data/reference/station_ids.csv` in the repository. Because this repository is public and `AGENTS.md` keeps station names out of commits, `data build` writes the map to the git-ignored `data/interim/station_ids.csv` instead. Ids are `BHS01` to `BHS47` in alphabetical order of the trimmed station names, so the same workbooks always give the same ids. The M1 report tables (`results/tables/`) are git-ignored for the same reason: each has one row per station.
- **Decided by:** `AGENTS.md` partner-data rule, recorded for Yash
- **Supporting runs:** none (repository layout)

## 2026-12-26: pandas-stubs added to the dev tools

- **Date:** 2026-12-26
- **Decision:** `pandas-stubs` joins the `dev` extra so that `make typecheck` can check the pandas-based data code. Without the stubs basedpyright reads pandas as untyped and reports about 130 false errors. One existing line in `src/fl_thesis/data/label.py` gained a `cast` so it passes with the stubs; its behaviour is unchanged.
- **Decided by:** Recorded for Yash in the M1 pull request
- **Supporting runs:** `make check`

## 2026-12-26: Medicine groups confirmed; Clonidine 150 mg is 150 mcg

- **Date:** 2026-12-26
- **Decision:** The five therapeutic groups in plan chapter 05 are right as they stand (Q14), so `data/reference/medicine_groups.csv` is no longer an assumption. "Clonidine 150mg" in the workbook name is a typo for 150 mcg: the file shows it as "Clonidine 150mcg" in `display_name`, and the workbook's own spelling stays the medicine key (as "Captorpil 25mg" does), so files still match and no count, label or feature changes.
- **Decided by:** Yash (Dec 26: "Yes, they're right"; "then it's a typo")
- **Supporting runs:** none (reference data)

## 2026-12-26: Station ids stay local (#18) and year relabels stay in the config (#20)

- **Date:** 2026-12-26
- **Decision:** Two accepted deviations from the M1 issue wording. #18: the station id map stays local in the git-ignored `data/interim/station_ids.csv` instead of a committed `data/reference/station_ids.csv`, because the repository is public and station names stay off GitHub; the build recreates the same map from the workbooks alone. #20: the band year relabels and month misspellings are read from the config (`data.year_relabel`, `data.amlodipine10_band2_year`, `data.month_misspellings`, plan chapter 04), the one source; `data/reference/year_rules.yaml` records the same rules with their reasons, and `tests/test_data_reference.py` keeps the two equal.
- **Decided by:** Yash (Dec 26: "Yes to all three", answering whether to keep station ids off GitHub, show Operator-Syn as the commit author, and keep the year relabels in the config)
- **Supporting runs:** `tests/test_data_reference.py`; clean-clone test of 03b1575 (two fresh clones gave byte-identical outputs)

## 2026-12-26: M1 commits carry the repository owner as author

- **Date:** 2026-12-26
- **Decision:** The M1 branch commits show Operator-Syn (the noreply identity main's commits already use) as author and committer. The branch history was rewritten once for this, before any pull request merged; the files are unchanged and every commit still holds one file. Nothing on main was rewritten.
- **Decided by:** Yash (Dec 26: "Yes to all three")
- **Supporting runs:** none (history only)

## 2026-12-26: The repository stays public

- **Date:** 2026-12-26
- **Decision:** The repository stays public. Partner records and anything that names a station (the workbooks, the station id map, per-station tables and any fix to one station's cell) never go into a commit. A clone plus the dataset folder is enough to rebuild every local output with the README steps.
- **Decided by:** Yash (Dec 26: "Keep it public"; "They just need to clone the repo with the dataset and run it")
- **Supporting runs:** clean-clone test of 03b1575

## 2026-12-26: Real deployment is the last milestone (M10)

- **Date:** 2026-12-26
- **Decision:** A new last milestone, M10, covers a real deployment with a test run at barangay health stations: registration and setup, secure connections, sign-in for each node, updates, offline behaviour, the comparison with the simulation and the test run. It also holds dataset profiles, so the pipeline can serve other medicine categories. The simulation is finished first, in full agreement with the plan and Chapter 3, and no M10 work starts before CP9. The thesis stays a single-machine simulation study: M10 changes no research question, experiment or reported result.
- **Assumed:** two tasks were added because the others need them: server and station programs that talk over a network, and data preparation on the station. The allowed difference in model parameters (0.00001) is a starting value.
- **Decided by:** Yash (Dec 26: "it should be after everything else now let us make complete parity with the simulation"; "Add it there" for the dataset profiles)
- **Supporting runs:** none (planning only)

## 2026-12-26: Hand-typed mistakes are flagged, confirmed and recorded (typo handling, M1)

- **Date:** 2026-12-26
- **Decision:** `ambagai data build` checks the hand-typed workbooks for mistakes as part of every build. Workbooks with other contents still stop on the fixed study totals; making the build work on new or re-sent data is the dataset profile planned for M10. It flags, it never fixes on its own: a value changes only when a person records a decision with `ambagai data correct` or `ambagai data accept`. Fixes are split in two. General fixes that hold no station data (month misspellings in `data.month_misspellings`, year labels in `data.year_relabel`, other names for a medicine in the `label_aliases` column of `data/reference/medicine_groups.csv`) are committed. Fixes to one station's cell go in the corrections file (`data.quality.corrections_file_name`, `corrections.yaml` by default), which lives inside the dataset folder under `data.raw_dir`, travels with the workbooks and is never committed. Without that file the build runs as before, keeps every value as typed and lists the flags again. Each entry, `correct` or `accept`, keeps the cell's original text, so the build stops when a workbook changes under a decision. Unreadable or misplaced month headers and unknown or repeated station names stop the build with the cell and a suggestion; one odd count never does. Counts are judged against the same station's own months for the same medicine (the data is non-IID), so the check also runs at a single station on its own data.
- **Decided by:** Yash (Dec 26: "Put it in M1 instead"; "It should be part of the system itself to make it robus"; "assume this will be deployed and used in real world")
- **Supporting runs:** `tests/test_data_quality.py`; the default build with no corrections file gives the same outputs as before

## 2026-12-26: One workbook holds one medicine, named by its file

- **Date:** 2026-12-26
- **Decision:** Each workbook holds one medicine, and its file name says which. A medicine label inside a workbook that differs from the file name never changes the medicine and never stops the build; the quality report lists it as a note until it is added to `label_aliases` in `data/reference/medicine_groups.csv`. The labels found in the dataset are added there: "Clonidine 75mcg" and "Clonidine 75mg" for Clonidine 75mcg tab (it stays 75 mcg), "Gliclazide 60mg" for Glicla 60mg, "Isosorbide Mononitrate 30mg" and its misspelling "Isosorbide Mononitrite 30mg" for ISMN 30mg, and "Losartan 50mg + HCTZ 12.5mg" for Losartan + HCTZ 50 12.5mg.
- **Decided by:** Yash (Dec 26: "One sheet is one medicine")
- **Supporting runs:** `tests/test_data_quality.py`; the default build's data outputs are unchanged

## 2026-12-26: Counts are used as the stations entered them

- **Date:** 2026-12-26
- **Decision:** The counts in the workbooks are the stations' own entries and are used exactly as entered. The build lists unusually high counts (far above that station's usual level for the medicine) in the local quality report for information only; nothing waits on a person and the build neither stops nor warns for them. They were not compared with paper records, so none is marked as accepted or checked in a corrections file. `ambagai data correct` stays for a correction that the source itself, such as the health office, sends.
- **Decided by:** Yash (Dec 26: "The count we do not change anything because that is their counts which is from real data that is what they inputted")
- **Supporting runs:** the default build's data outputs are unchanged; the quality report lists the counts under "For information"

## 2026-12-26: Checkpoint CP1 is met (M1, issue #110)

- **Date:** 2026-12-26
- **Decision:** CP1 is met and M1 is complete. Every acceptance point below was checked from a clean clone with the 31 workbooks, and Yash looked over the M1 tables (T-data-1 to T-data-3) on Dec 26 and confirmed that they look right.
- **Decided by:** Yash (Dec 26: "They look right")
- **Checked by:** a separate check of the merged pipeline and the EDA notebook, then Yash's look at the tables.

| Point | Result | Where it is proved |
|---|---|---|
| Expected counts asserted and passing | 48 of 48 checks pass | `ambagai data build`; `src/ambagai/data/checks.py` |
| Default label rule reproduces its reference row | train 8,009, val 2,058, test 2,066 | `tests/test_data_real.py`; T-data-2 |
| Allocation variant reproduces its reference row | train 8,013, val 2,094, test 2,068 | `tests/test_data_real.py` |
| Leakage | changing one month in every station-medicine pair changes no feature of that month with the default scaling. The two z-score options fit their averages on the training months, so there a changed training month moves other rows by design | `tests/test_data_features.py`, and the separate check |
| Client folders | 47 folders, each station has a training row, and no validation or test row lacks `station_id` | the client checks in `ambagai data build` |
| Class shares and excluded counts per split | written | `ambagai data report`, T-data-2 |
| Both label series run from config | registered is the default, and allocation runs with one setting changed | `labels.series` in the config; `tests/test_data_real.py` |
| Stations without a below-usual month | 10 in 2025, 14 in the training months | the label checks in `ambagai data build` |

- **Supporting runs:** the clean-clone build and data report, with the same tables as the working copy; the EDA notebook, whose counts agree with the data report

## 2026-12-26: Station timing built with the plan's default values (M2)

- **Date:** 2026-12-26
- **Decision:** `src/ambagai/timing/` draws each station's time per sample and bandwidth once per run, and computes the round time (Eq 3.15), the deadline (Eq 3.16), the round duration (Eq 3.20) and the number of stations slower than the deadline. It takes a random generator and never reads the mechanism, the scenario or the tiers, so both approaches get the same times from the same seed.
- **Defaults used, still open for Yash:** the medians are 1.0 for both time per sample and bandwidth (Q7), and a reachable station slower than the deadline still returns (Q18, `timing.timeout_reachable: false`). Both are config settings. What each one changes in the results is written under Q7 and Q18 in `docs/plan/15-assumptions-and-open-questions.md`.
- **Assumed:** the timing entries under 2026-12-26 in the same file ("Raised during implementation").
- **Decided by:** Yash asked for M2 (Dec 26: "Start M2 now"); the default values are the plan's
- **Supporting runs:** `tests/test_timing_draws.py`, `tests/test_timing_round_time.py`, `tests/test_timing_run.py`

## 2026-12-26: Station availability built (M2)

- **Date:** 2026-12-26
- **Decision:** `ambagai.availability.draw.draw_availability` gives a run its tiers and its whole online or offline matrix (rounds by stations) before round 1, from the seed's availability stream (`ambagai.engine.seeds`). It reads the tier, availability and round settings and never the mechanism, so both approaches face the same outages. Scenarios S0, S1, S2 and S4 draw independently and S3 is the two-state chain of Eq 3.5. `write_availability` saves `availability.npy` and `tiers.json` for the run folder writer of M3. The comparison of the tiers with Ch3 3.3.4 and Table 3.2 now lives in `availability/tiers.py`; `data build` still stops when one differs.
- **Assumed:** the availability choices listed under 2026-12-26 in `docs/plan/15-assumptions-and-open-questions.md`: the key `availability.S4_low_tier_p`, how random tiers are drawn, and shared draws across scenarios.
- **Decided by:** Yash asked for M2 (Dec 26); the defaults are recorded for Yash
- **Supporting runs:** `tests/test_seeds.py`, `tests/test_availability_tiers.py`, `tests/test_availability_scenarios.py`, `tests/test_availability_draw.py`; on the 31 workbooks all six tier figures equal Chapter 3

## 2026-12-26: Training and upload take equal time at a typical station (Q7)

- **Date:** 2026-12-26
- **Decision:** Ch3 3.4.9 leaves the medians of time per sample and bandwidth "to be set". They will be set so that a typical station spends as much time training as uploading. The time per sample stays 1.0. The bandwidth median is set once M4 has picked the model and E (T-EXP-02b), with the formula under Q7 in `docs/plan/15-assumptions-and-open-questions.md`. Until then the code keeps 1.0, where upload is about 99% of the round time.
- **Reason:** the stations differ in both their computers and their connections (Ch3 3.4.9), and an equal split lets both count.
- **Decided by:** Yash (Dec 26: "I agree", to the recommendation of an equal split)
- **Supporting runs:** the comparison of three settings under Q7 in the same file

## 2026-12-26: Reachable stations slower than the deadline still return (Q18)

- **Date:** 2026-12-26
- **Decision:** `timing.timeout_reachable` stays `false`: a selected station that can be reached returns its update even when its round time is past the deadline, and the round time is capped at D (Eq 3.20).
- **Reason:** Ch3 3.4.1 says the server waits until every reachable selected station has returned. Speeds are fixed for a run, so timing such a station out would leave it with no participation at all, under both approaches.
- **For the paper:** one sentence in Ch3 3.5 and one in 3.5.1 say a station can miss the deadline. Yash rewords them.
- **Decided by:** Yash (Dec 26: "I agree", to the recommendation of letting their updates count)
- **Supporting runs:** the counts of slower stations under Q18 in `docs/plan/15-assumptions-and-open-questions.md`

## 2026-12-26: Evidence for checkpoint CP2 (M2, issue #111)

- **Date:** 2026-12-26
- **Result:** all four acceptance points are met on main at 5342a21, checked from a clean clone with the 31 workbooks. Yash looked at the results on Dec 26 and agreed, with one concern: the same seed gives the same stations online and the same times under all four mechanisms.
- **Added before closing:** the shared draws stay in the main runs, because the comparison needs equal conditions for both approaches. Yash asked for real-world noise on top of them, so the noise switch went into M2 first, off by default (#153, merged at 308fcf9). The entry "An extra sensitivity run with real-world noise" has the details.
- **Decided by:** Yash (Dec 26: "I agree"; on the noise: "Yes, build it")
- **Checked by:** a separate check of the merged availability and timing code

| Point | Result | Where it is proved |
|---|---|---|
| Tier sizes, ranges and pooled probabilities match Ch3 | 16 / 15 / 16 stations; 6.4 to 18.0%, 18.2 to 25.4% and 27.7 to 91.6%; 0.878 / 0.791 / 0.469 | the tier checks in `ambagai data build` (48 of 48 checks pass); `tests/test_availability_tiers.py` |
| Observed availability over 10,000 rounds | S0 to S3 and the four S4 values with 8 seeds: every station within 3.3 standard errors of its probability | `tests/test_availability_scenarios.py`, and the separate check |
| S3 mean outage length within 10% of L | high, medium and low tier 11.2 / 12.5 / 21.6 rounds, against 11.4 / 12.6 / 21.3 (5 seeds; largest gap in one seed 4.5%) | `tests/test_availability_scenarios.py`, and the separate check |
| Log-normal spread and clipping | the 95th percentile is 11.8 times the 5th before clipping, and every clipped value lies inside the two | `tests/test_timing_draws.py` |
| Same seed, same matrices; the mechanism does not change them | `availability.npy`, `tiers.json` and `timing.json` are the same bytes under all four mechanisms, and in a new process | `tests/test_availability_draw.py`, `tests/test_timing_run.py` |

- **Supporting runs:** the clean-clone install, `make check` (488 tests) and data build; the M1 data is unchanged
- **Last look, with the noise switch in:** all four points are met on main at 308fcf9, from a clean clone. All 528 tests pass, plus the 6 that need the workbooks and the 48 data checks. The availability, timing and random draws of 200 settings are the same bytes as at 0b6f9df, before the switch, and the M1 data is unchanged.

## 2026-12-26: An extra sensitivity run with real-world noise

- **Date:** 2026-12-26
- **Decision:** the main simulation stays as it is, with speeds fixed for the run. One extra sensitivity test repeats Experiment 3 with station speeds that change every round and late updates dropped, at a low (0.2) and a high (0.5) noise level. The switch (`timing.per_round_jitter`) is built in M2 and off by default; the runs belong with the other sensitivity runs in M8 (T-EXP-12).
- **Reason:** the comparison needs equal conditions for both approaches (Ch3 3.4.8), so the noise does not belong in the main runs. Ch3 3.5.5 already repeats Experiment 3 under changed conditions to see whether the answer holds. Both approaches still meet the same slow rounds under one seed.
- **Assumed:** the form of the noise and the levels 0.2 and 0.5. Neither the thesis nor the stations' records give a value and no source is claimed, so the paper states them as assumptions.
- **For the paper:** the explanation, the measured numbers and draft text for Ch3 3.4.9, 3.5.5 and the limitations are in `docs/thesis-additions/noisy-sensitivity-run.md`. Yash decides what goes in and words it.
- **Decided by:** Yash (Dec 26: "Yes, build it"; on the two levels: "Yes, use both")
- **Supporting runs:** `scripts/measure_round_noise.py` prints how often stations are late at each level; `tests/test_timing_round_noise.py`; with the noise off, the availability and timing files of 320 made-up runs are the same bytes as before the change

## 2026-12-26: Models and station training built (M3)

- **Date:** 2026-12-26
- **Decision:** `ambagai.models.build.build_model` builds the MLP or the LSTM with starting weights from the seed's `model_init` stream. `ambagai.training.local.local_train` trains the global model on one station's records with plain SGD and that station's own class weights. `ambagai.training.centralized.train_centralized` trains the same model with the same steps on the pooled records, for validation check 1. Records are checked before they are used, so a missing value or an unknown label stops the run with the station's id.
- **Assumed:** the training entries under 2026-12-26 in `docs/plan/15-assumptions-and-open-questions.md`.
- **Decided by:** Yash asked for M3 (Dec 26: "proceed with M3"); the default values are the plan's
- **Supporting runs:** `tests/test_models.py`, `tests/test_model_params.py`, `tests/test_examples.py`, `tests/test_class_weights.py`, `tests/test_local_training.py`, `tests/test_centralized_training.py`, `tests/test_balanced_accuracy.py`; the comparison of the two divisions in `docs/plan/08-models-and-training.md`

## 2026-12-26: The class-weighted loss is divided by the rows of the batch (M3)

- **Date:** 2026-12-26
- **Decision:** `train.loss_reduction: rows`. In each batch, every row's cross-entropy is multiplied by the weight of its class, the results are added up, and the sum is divided by the number of rows. Ch3 3.4.7 asks for a class-weighted loss and does not say what to divide by. The other way, dividing by the sum of the weights (PyTorch's own mean), stays available as `weights`.
- **Reason:** the class weights keep their effect in every batch, while dividing by their sum cancels them in a batch with a single class. At each station the weights add up to its number of rows, so the loss is not inflated. Every mechanism uses the same loss, so the choice favours none of them.
- **Limits:** the comparison covers the baseline under S2 only. Validation has 23 below-usual rows, and the score of the last round alone shows no clear difference.
- **For the paper:** the explanation and draft sentences for Ch3 3.4.7 are in `docs/thesis-additions/class-weighted-loss.md`. Yash words them.
- **Decided by:** Yash (Dec 26: "Yes, lock in rows")
- **Supporting runs:** 60 runs on the validation months, 10 seeds for each way at three learning rates (table in `docs/plan/08-models-and-training.md`); the test months were not used

## 2026-12-26: Baseline selection, averaging and run records built (M3)

- **Date:** 2026-12-26
- **Decision:** `selection/` has the interface every mechanism follows, the availability-blind baseline (K stations uniformly at random out of all 47) and FedAvg (Eq 3.6), which keeps the global model when nothing was averaged. `logging/` writes the run folder of plan chapter 12. A folder gets its final name only when every file is there, a stopped run never looks complete, and a finished one is never overwritten.
- **Rejected updates:** a returned model with NaN or infinite values is left out of the average and listed in the round's `rejected` column. The participation rate counts averaged updates only.
- **Config hash:** `timing.model_size` is no longer part of it, because it follows from the model and the features. Every condition id changes once; no run existed yet.
- **Assumed:** the entries on selection and run records under 2026-12-26 in `docs/plan/15-assumptions-and-open-questions.md`.
- **Decided by:** Yash asked for M3 (Dec 26: "proceed with M3"); the defaults are recorded for Yash
- **Supporting runs:** `tests/test_selection_*.py` and `tests/test_logging_*.py`, with made-up runs that use the real availability, timing, baseline and averaging but no training

## 2026-12-26: Training rounds and `ambagai run` built (M3)

- **Date:** 2026-12-26
- **Decision:** `engine/` runs a whole experiment run without any framework (`engine.name=native`): every round it asks the mechanism for K stations, trains the ones that returned, averages them, scores the model on the validation months and records the round. The test months are scored once, after the last round. Who is online and how fast each station is are drawn before round 1, so every mechanism meets the same conditions under one seed.
- **Three groups of stations:** selected, returned, and averaged. Returned stations set the round's duration; only averaged ones count in the participation rate. They differ when an update is broken (NaN or infinite), which is logged and left out while the run goes on.
- **Default engine:** stays `flower` (Yash, Dec 26: "Keep Flower as default"). It is built in its own pull request, right after this one (next entry).
- **Assumed:** the entries on validation loss, scored rounds, prepared data and exact repeats under 2026-12-26 in `docs/plan/15-assumptions-and-open-questions.md`.
- **Decided by:** Yash asked for M3 (Dec 26: "proceed with M3"); the defaults are recorded for Yash
- **Supporting runs:** `tests/test_engine_*.py` on made-up data, and the checkpoint run on the real data: the baseline under S2, K = 10, 150 rounds, seed 0, repeated with identical results. It is one run with untuned settings, so it shows that the system works and says nothing yet about how well.

## 2026-12-26: Evidence for checkpoint CP3 (M3, issue #112)

- **Date:** 2026-12-26
- **Result:** all four acceptance points are met on main at 6ce1710, checked from a clean clone with the 31 workbooks. The runs have one seed and untuned settings, so they show that the system works and say nothing yet about how well.
- **Closed:** on 2026-12-26, after Yash had seen the tables. The four points were checked again with the change to failing stations (pull request 169), and all hold.
- **Checked by:** a separate check of the merged training rounds, which rebuilt every round from the raw run files

| Point | Result | Where it is proved |
|---|---|---|
| A 150-round baseline under S2 finishes and writes a full run folder | `ambagai run` with K = 10 and seed 0 writes all 11 files of plan chapter 12; the selected, returned and averaged stations, the durations and the weights match in every round | `tests/test_engine_native.py`, and the separate check |
| The same seed repeats | a second run gives the same bytes in every table and in the final model; only the times in `log.txt` and `provenance.json` differ | `tests/test_engine_native.py`, and the separate check |
| K = 47 under S0 selects all stations; empty rounds are tested | all 47 stations are selected, returned and averaged in all 150 rounds; in a round where nobody answers the model carries over bit for bit, also five rounds in a row | `tests/test_engine_native.py`, and the separate check |
| Round durations follow chapter 06 on a hand-made case | 11 hand-made rounds match the rule, examples below | `tests/test_engine_rounds.py`, and the separate check |

Examples of the hand-made rounds, with a deadline D of 100:

| The selected stations take | The round lasts |
|---|---|
| 40 and 70 | 70, the slowest |
| 40 and 100 | 100 |
| 40, and one is offline | 100, waiting until D |
| 40 and 130 | 100, and the slow one still counts |
| 40 and 130, late updates dropped | 100, and the slow one does not count |
| nobody is online | 100 |
| 40 alone | 40 |

- **Supporting runs:** the clean-clone install, `make check` (852 tests) and data build; the M1 and M2 outputs are unchanged

## 2026-12-26: Analysis package renamed to ambagai_eda

- **Date:** 2026-12-26
- **Decision:** The package behind the notebooks moves from `src/fl_thesis/` to `src/ambagai_eda/`, so it carries the project's name. Only the name changes: the functions, the notebook results and the `ambagai` package stay the same. Earlier entries in this log keep the old path, which means this package. The notebook kernel gets the name too: `ambagai`, shown as "Python (AmbagAI)", instead of `fl-thesis`. A clone that registered the old one runs the install line in `notebooks/README.md` once more.
- **Decided by:** Yash (Dec 26: "Lets rename src/fl_thesis into src/ambagai_eda"; for the kernel: "Yes, rename it")
- **Supporting runs:** `make check`, and both notebooks run before and after the rename with the same results

## 2026-12-26: The Flower engine built (T-ENG-06, issue #71)

- **Date:** 2026-12-26
- **Decision:** the default engine works. `ambagai run` plays the rounds with Flower 1.47, which trains the stations in worker processes, and needs no extra setting. The native engine stays selectable with `engine.name=native`. The plan had Flower as optional in M5; it was built in M3 instead.
- **What an engine decides:** only how the returning stations of a round are trained. Data, availability, times, selection, averaging, scores and the run folder are shared code, taken out of the native engine without changing its results.
- **Result of the comparison:** with the same config and seed both engines write the same files, byte for byte, apart from the engine's name and what follows from it (config hash, condition id, provenance, log).
- **Config hash:** `engine.workers` is no longer part of it, because it changes the speed and none of the results. Ids of runs with the default setting stay as they were; only a run that sets the number of workers gets another id, the one of the same run without it.
- **Install:** Flower and Ray are normal dependencies now, because a default has to work on a clean clone. The environment grows by about 0.4 GB, to 7 GB. Ray has no build for Windows with Python 3.13, so Windows needs the native engine or WSL.
- **Assumed:** the entries on failing stations, two engines for one condition, the Flower version, usage reports and parallel runs under 2026-12-26 in `docs/plan/15-assumptions-and-open-questions.md`.
- **Still open:** which engine the experiments use (answered on 2026-12-27: Flower), and the comparison of the six software options (Ch3 3.4.8) for the results chapter.
- **Decided by:** Yash (Dec 26: "Keep Flower"; "We should've built flower at this point")
- **Supporting runs:** `tests/test_engine_flower.py` and `tests/test_engine_flower_processes.py` on made-up data. On the real data, both engines: the baseline under S2 (K = 10, 150 rounds, seed 0, and once more on Flower), the LSTM for 30 rounds, the high noise level with late updates dropped for 150 rounds, and K = 47 under S0 for 15 rounds.

## 2026-12-26: A station that fails is tried again, then skipped, and always logged

- **Date:** 2026-12-26
- **Decision:** an error at a station no longer stops a run, on either engine. The station trains once more in the same round from the same starting point. If that fails too, the round goes on without it. Every failed try is recorded with its error, and a run that skipped a station is marked and says so at the end.
- **Replaces:** the rule of the Flower engine that a station's error stops the run.
- **Other ways looked at:** skip at once (a brief problem costs a station its turn), stop the run (blocks progress), and reuse the station's last update (mixes in old updates, which changes the averaging of Chapter 3).
- **Assumed:** how a skipped station counts and how long its round lasts; see the entry on failing stations under 2026-12-26 in `docs/plan/15-assumptions-and-open-questions.md`.
- **Decided by:** Yash (Dec 26: "retry once then skip then log"; "the logging is the most important aspect of this thesis since we need to understand it")
- **Supporting runs:** `tests/test_engine_attempts.py`, and the parts on failing stations in `tests/test_engine_flower.py` and `tests/test_engine_flower_processes.py`. On the real data, planned failures of 15%, 60% and all trainings of the baseline end at the final models that a separate check had worked out before

Entries for later milestones are added in the same format when decisions are made.

## 2026-12-26: One event log for every command

- **Date:** 2026-12-26
- **Decision:** Every command writes `log.txt` to read and `events.jsonl` to analyse, beside the output they explain. Both hold the same events, written at once, so a command that stops leaves everything up to that point. Modules log through one function (`ambagai.logging.events.log_event`). The rules are in `docs/plan/12-logging-outputs-reporting.md` ("Event log") and hold for later milestones too. `log.level` sets how much is kept; it changes no result, so it is not part of the config hash and earlier condition ids stay the same.
- **Why:** the tables of a run say what was decided. They do not say how, and they were written only at the end, so a stopped run left nothing to look at.
- **Assumed:** the file names, the JSON fields, `INFO` as the default level, and numbers rounded to eight digits in the log (the tables keep the exact ones).
- **Decided by:** Yash (Dec 26: "the logging is the most important aspect of this thesis since we need to understand it - remember that and scan all the completed milestones for logging and implement robust logging")
- **Supporting runs:** `tests/test_logging_events.py`, `tests/test_logging_files.py`

## 2026-12-26: The data commands keep a log of every use

- **Date:** 2026-12-26
- **Decision:** `ambagai data build`, `data report`, `data correct` and `data accept` each write a log folder per use, and none is overwritten. The build log accounts for every row from the workbooks to the station files, with the reason for each row that is left out, and says why a stage ran again. `data correct` and `data accept` also log the earlier decision about a cell that a new one replaces, which the corrections file does not keep. `--verbose` shows the log on the screen.
- **Unchanged:** every prepared table is byte for byte the same. The names of the feature files change once, because they carry a hash of the data code, so `ambagai data build` has to run again after this change.
- **Decided by:** Yash (Dec 26: "scan all the completed milestones for logging and implement robust logging")
- **Supporting runs:** `tests/test_data_logs.py`; the build on the 31 workbooks, compared with the build before the change

## 2026-12-26: A run's log tells every round, also of a run that was stopped

- **Date:** 2026-12-26
- **Decision:** A run opens its folder and its event log before it reads the data. Each round is logged when it ends, with everything that happened to every selected station. A stopped run therefore shows every round it played, and a run that cannot start says why. When a stopped run is started again, the logs of the earlier tries stay in `earlier_tries/`. `ambagai run --verbose` shows the rounds on the screen.
- **New numbers:** the loss of every local epoch and the size of the update per station (`epoch_losses` and `update_size` in `station_rounds.parquet`), and how far the global model moved per round (`model_change` in `rounds.parquet`). They explain what uneven data does to the training and change nothing about it.
- **Unchanged:** the baseline under S2 (K = 10, 150 rounds, seed 0) ends at the same model on both engines as before.
- **Stopped by the computer:** every command ends in good order on the system's stop signal, with status 143 and the reason in its log, as it does on Ctrl+C.
- **Other computers:** `provenance.json` and the log name the processor, and the instructions and threads that PyTorch and NumPy use. Two processors can end with slightly different models for the same config, seed and data.
- **Size:** about 240 kB per run, so about 390 MB for the 1,640 runs of the study.
- **Assumed:** stations are named by position in every message of a run, also in errors; the distance over all parameters (L2) as the size of an update.
- **Decided by:** Yash (Dec 26: "scan all the completed milestones for logging and implement robust logging")
- **Supporting runs:** `tests/test_run_logs.py`, `tests/test_stop_signal.py`, `tests/test_logging_arithmetic.py`, `tests/test_logging_run_folder.py`, `tests/test_engine_flower.py`

## 2026-12-26: Papers renamed so that Windows can store them

- **Date:** 2026-12-26
- **Decision:** In the file name of a paper a colon is written as ` - `. 57 papers were renamed, and the contents of the files did not change. The titles in the logs and the text keep their colons. The dated copies in `docs/literature/snapshots/` keep the old names, because they record what the sheets said that day.
- **Why:** Windows cannot store a colon in a file name, so a clone on Windows stopped at the papers. One group member uses Windows.
- **Long names:** the full paths of three papers pass the 260 characters Windows allows by default. Their names stay whole, and the clone line for Windows carries `-c core.longpaths=true`.
- **Guide:** `docs/windows-setup.md` takes a Windows computer from nothing to a first run.
- **Decided by:** Yash (Dec 26: "Yes, rename them"; for the guide: "document that in the docs")
- **Supporting runs:** `tests/test_file_names.py` fails on a name that Windows cannot store, and the job `runs on Windows` clones the whole repository. The commands of the guide were run on a Windows computer of GitHub with made-up workbooks.

## 2026-12-27: Validation check 2 built (M4)

- **Date:** 2026-12-27
- **Decision:** `ambagai validate check2` draws every scenario with the simulator's own code and compares the observed availability with Table 3.2, per station, per tier and per outage. It also judges eight generators that are wrong on purpose and passes only when all of them are rejected, so a check that accepts everything fails.
- **Result:** passed, with seed 0 and 47 stations in 8 scenarios. The station furthest off uses 69% of its limit, the largest gap of a tier is 0.0018 (limit 0.01), and mean outages are within 0.8% of Eq 3.5 (limit 10%).
- **Under the wording of issue #94:** S1 and S3 would be rejected, with 1 and 20 of the 47 stations outside their own 99% interval. That wording rejects correct code, so another rule is used.
- **Assumed:** the rule and its limits (2026-12-27 in `docs/plan/15-assumptions-and-open-questions.md`). Chapter 3 names none.
- **Decided by:** Yash accepted the rule on Dec 27 ("Yes, accept it"), after hearing of the longer draw under S3 and the limit of 0.01 per tier. The limit of 3.9 standard errors per station, which is wider than the plan's 99% interval (about 2.6), and the test on stations that go offline together were explained right after that yes. Yash answered "address that", heard that the code on main has both, and then "i am good", as long as everything is documented so that it can be traced. The go-ahead for the next milestones is of Dec 26
- **Supporting runs:** `tests/test_check2_measure.py`, `tests/test_check2_run.py`; the report is rebuilt with one command in about 8 seconds

## 2026-12-27: Validation check 2 notices stations that go offline together (M4)

- **Date:** 2026-12-27
- **Decision:** Check 2 also compares the spread of the number of stations online with that of independent stations, within 5%. Two more generators that are wrong on purpose have to be rejected, twelve in all. A check with other settings or another seed than the study's is a trial, says so, and writes to `check2_trial.*`.
- **Why:** the review of the check found that a generator with one shared draw for all stations passed it. A shared outage would change the experiments a lot. It also found that a check with wider limits replaced the real report.
- **Result:** passed, with seed 0 and 47 stations in 8 scenarios. The largest difference in spread is 0.9% (S4 at 0.1).
- **Assumed:** the limit of 5% (2026-12-27 in `docs/plan/15-assumptions-and-open-questions.md`).
- **Decided by:** explained to Yash right after the yes to the rule on Dec 27; the answers are in the entry above
- **Supporting runs:** `tests/test_check2_measure.py`, `tests/test_check2_run.py`, and 40 seeds of four scenarios

## 2026-12-26: Runs work on Windows too

- **Date:** 2026-12-26
- **Decision:** `ambagai run` works on Windows with the same promises as on Linux and macOS: a finished run folder is always complete, a killed run can start again, and two processes cannot work in one folder. The job `runs on Windows` runs the test suite there on every pull request.
- **Not in the plan:** the plan was written for a Linux computer and asks for no other system.
- **Why:** one group member uses Windows, and a run stopped there before round 1. The lock, the disk flush and the folder rename it used do not work the same way on Windows.
- **What a groupmate notices:** on Windows a run needs `--set engine.name=native`, because Flower's simulation has no build there. The feature files get the same name on every system, because Git no longer changes the line endings of the files behind it (`.gitattributes`).
- **Limit:** a repeat is exact on one computer. Another one can differ in the last digits; see "Exact repeats" under 2026-12-26 in `docs/plan/15-assumptions-and-open-questions.md`.
- **Decided by:** suggested while M3 was built and confirmed by Yash (Dec 26: "yes one of them is a windows user")
- **Supporting runs:** `tests/test_logging_file_lock.py`, `tests/test_logging_run_folder.py`, `tests/test_line_endings.py`

## 2026-12-27: A pull can bring in a changed notebook

- **Date:** 2026-12-27
- **Decision:** `scripts/setup_notebook_filters.py` also sets `filter.nbstripout.smudge` to `cat`, a command that changes nothing. Outputs are still removed on commit, and a commit still stops when they cannot be removed.
- **Not in the plan:** it repairs the notebook setup of the scaffold.
- **Why:** the setup called the filter required but gave Git no command for the way out. Git takes that as a failure, so in every clone that was set up, `git pull` stopped at the first changed notebook, the notebook disappeared from the folder and other files were left half updated.
- **What a groupmate notices:** a clone that was set up before this day needs one line, once, before its next pull: `git config filter.nbstripout.smudge cat`. The repair for a pull that has already stopped is in `notebooks/README.md`; it starts with a copy of the notebooks, because it drops their outputs.
- **Decided by:** found by the check of the Git hooks below; it follows Yash's rule for this repository (Dec 26: "Make sure everything is reproducible on a clean clone okay")
- **Supporting runs:** `tests/test_notebook_filter.py`, on Linux and Windows, and two clones of this repository from before the package was renamed, both repaired with those lines

## 2026-12-27: The Git hooks run with the project's own Python

- **Date:** 2026-12-27
- **Decision:** the hooks start as a few lines of shell and run their checks with the Python in `.venv`, or with the computer's own when there is no `.venv`. The checks stay the same: a ruff error stops a commit, untidy formatting only warns, and a push to `main` is refused. Without any Python, or when Git's list of branches does not reach the check, the hook stops and says so.
- **Not in the plan:** it changes the hooks of the scaffold, which started with the computer's `python3`.
- **Why:** a new Windows computer has no `python3`, so every commit and push failed there after the setup.
- **What a groupmate notices:** Python need not be installed separately, and a clone that has the hooks needs no new setup. A second worktree needs its own `uv sync` before its first commit.
- **Decided by:** found while the Windows guide was tried; it follows the same rule of Yash (Dec 26: "Make sure everything is reproducible on a clean clone okay")
- **Supporting runs:** `tests/test_git_hooks.py`, on Linux and Windows, and commits and pushes on a Windows computer of GitHub without a Python of its own

## 2026-12-27: A station that fails goes on from its last saved point

- **Date:** 2026-12-27
- **Decision:** A station saves a point after every epoch of its training. When the training fails, the second try goes on after the last saved epoch instead of from the start. The native engine keeps the point in memory. The Flower engine keeps it in a file, because its worker processes can die. "Retry once then skip then log" stays as it is.
- **Not in the plan:** the plan had the second try start from the beginning. Real stations can lose power in the middle of a training (M10), and they can use the same files.
- **Exact:** a training that goes on ends with the same bits as one without a break. The baseline under S2 (seed 0, 150 rounds) still ends at the same model on both engines.
- **Safe:** a point that is damaged, or belongs to another model, round, station, rows or settings, is not used. The try starts again and the log says why.
- **On record:** `epochs_kept` in `training_failures.parquet`, and the event `training_failed`.
- **Assumed:** a point after every epoch and none inside one; nothing is saved on a GPU (2026-12-27 in `docs/plan/15-assumptions-and-open-questions.md`).
- **Decided by:** Yash (Dec 27: "Don't forget to implement check pointing so stations can seamlessly continue from whatever failing point that they have")
- **Supporting runs:** `tests/test_checkpoint_point_file.py`, `tests/test_training_saved_state.py`, `tests/test_engine_station_points.py`, and a worker process that is killed on purpose in `tests/test_engine_flower_processes.py`

## 2026-12-27: A run that was stopped goes on from its last saved round

- **Date:** 2026-12-27
- **Decision:** A run saves a point every 10 rounds, after the last round, and when it is stopped in good order. The same command goes on from there, with `ambagai run` and `ambagai exp`, on both engines. Before, a run that was in the middle started again from round 1.
- **Not in the plan:** the plan has no saved points, and Chapter 3 does not mention them. No method and no result changes.
- **Exact:** the tables, the summary and the final model are the same bytes as without a stop. A run on the real data (baseline, S2, seed 0, 150 rounds) that was killed at round 80 ended at the same model `7f818f621ce1` as one without a stop, on both engines.
- **Safe:** a point is refused when it is damaged, or when the settings, the seed, the data, the code, the package versions or the processor are not the same. The run then uses the point before it, or starts from round 1, and the log says why. So pulling new code in the middle of an experiment costs the runs that were going their finished rounds. Finished runs still count, also the ones made before this change: 8 runs from commit `f2902cd` were kept as they were, and only 4 stopped ones were played.
- **On record:** `continued` in `provenance.json`, and the events `point_saved`, `run_continued`, `point_refused` and `point_not_saved`. A finished run has no saved points left.
- **To trace it:** the diagrams of a station and of a run, and the table from each step to its code, log event and test, are in `docs/plan/09-fl-engine.md` ("Saved points of a station" and "Saved points of a run")
- **For the mechanisms of M5:** each one has to say what it has learned (`state_to_save`, `restore`; `docs/plan/07-selection-and-aggregation.md`). A test stops and continues every mechanism as soon as it is built.
- **Stopping:** a second Ctrl+C no longer cuts the clean-up of a Flower run short, and a stop signal to the whole terminal no longer ends Ray before the run. Both could leave temporary folders, and the second one a log without a reason. A closed terminal now ends every command like the stop signal, with status 129 (Dec 28). Before, it ended Python at once: no reason in the log, the last rounds not saved, and temporary folders left. A command started with `nohup` still goes on.
- **Assumed:** 10 rounds (`log.save_every`), because 15 points cost 0.18 seconds in a run of 24 to 39 seconds (2026-12-27 in `docs/plan/15-assumptions-and-open-questions.md`).
- **Decided by:** Yash (Dec 27: "Don't forget to implement check pointing so stations can seamlessly continue from whatever failing point that they have")
- **Supporting runs:** `tests/test_engine_run_points.py` (a stop in every round and at every step after the last one, during the writing of a point, again and again, and with the power cut), and in `tests/test_engine_flower_processes.py` four Flower runs side by side that are stopped and go on together, and one whose terminal is closed; `tests/test_stop_signal.py`

## 2026-12-27: Model and local training settings chosen by the tuning grid

- **Date:** 2026-12-27
- **Decision:** `configs/base.yaml` now has `model.name: "mlp"`, `model.mlp.hidden: [64, 32]`, `features.input_window: 6`, `train.local_epochs: 2`, `train.lr: 0.01`, `timing.median_bandwidth: 87.2`.
- **Rule:** the highest mean pooled validation balanced accuracy after the last round, over the tuning seeds (Ch3 3.4.10, plan chapter 08). The test months were not read.
- **Chosen:** mlp 64/32, window 6, E 2, lr 0.01: 0.736 (seeds 0.721, 0.765, 0.722), 8,323 parameters.
- **Second:** mlp 128/64, window 6, E 2, lr 0.01: 0.733 (seeds 0.723, 0.751, 0.724).
- **Best of each model:** mlp 64/32, window 6, E 2, lr 0.01: 0.736 (seeds 0.721, 0.765, 0.722); lstm 32, window 3, E 5, lr 0.01: 0.723 (seeds 0.739, 0.739, 0.691).
- **How sure:** 21 other combinations are less than 0.03 behind, which is noise (plan chapter 15); they are at the top of T-tune.
- **Bandwidth:** 87.2, so that training and upload take equal time at a typical station (Q7, T-EXP-02b).
- **Decided by:** the rule above; Q7 by Yash (Dec 26)
- **Supporting runs:** `ambagai exp tuning`, 324 runs: 108 combinations, baseline under S0, K = 10, 150 rounds, engine `native`; table T-tune

## 2026-12-27: Number of training rounds confirmed by the T pilot

- **Date:** 2026-12-27
- **Decision:** `configs/base.yaml` keeps `fl.T: 150`.
- **Rule:** raise T while the mean validation score of the last rounds is more than 0.005 above that of the stretch before (`exp.pilot_rule`, an assumption; Ch3 3.4.10 asks whether the score is still rising).
- **Measured:** T = 150: 0.7254 before, 0.7257 at the end, +0.0003: no longer rising.
- **Decided by:** the rule above
- **Supporting runs:** `ambagai exp pilot`, 10 runs of the baseline under S0; table T-pilot

## 2026-12-27: New reference run after the tuning

- **Date:** 2026-12-27
- **Decision:** the baseline under S2 with seed 0 now ends at model 7f818f621ce1 on both engines (a4686d2fce23 with the starting settings). A change of the code that is meant to leave the results alone has to end there too. To repeat it: `ambagai run --config configs/experiments/exp1.yaml --seed 0 --set availability.scenario=S2`, on the same kind of processor.
- **After an update:** the prepared data has to be built once more with `ambagai data build`, because the input window is part of it. A run stops and says so when that was forgotten.
- **Decided by:** follows from the settings above
- **Supporting runs:** one run on `native` and one on `flower`

## 2026-12-27: Overfitting looked for in the chosen settings

- **Date:** 2026-12-27
- **Decision:** the frozen settings stay. The model does not overfit at round 150, and T is not raised beyond it.
- **Measured:** the ten pilot runs, played again and scored on both sets. Over rounds 141 to 150 the balanced accuracy is 0.725 on the training months and 0.726 on the validation months. Without a stop at 150 the gap grows from about round 200: 0.756 against 0.727 over rounds 291 to 300.
- **The other settings:** the final models of all 324 tuning runs, by model, E and learning rate. The gap is largest with E = 5 and a learning rate of 0.1 (0.078 for the perceptron, 0.067 for the LSTM), and about 0 for the perceptron with the chosen E = 2 and 0.01. The reviewer of the pull request measured the same with a script of their own.
- **The choice itself:** the chosen settings score 0.736 with the three tuning seeds and 0.718 with seven others. The best of 108 combinations is partly the luckiest, so 0.723, the mean of all ten seeds, is the validation score to quote for them. It is an estimate for the choice and not the performance of the study, which comes from the test months.
- **Not used:** the test months.
- **Decided by:** Yash asked for it (Dec 27: "Do not overfit so do what you can to avoid that")
- **Supporting runs:** `scripts/measure_overfitting.py --rounds 300` and `--finished tuning`; the tables are in `docs/thesis-additions/tuning-results.md`

## 2026-12-27: What tuning, freeze and pilot do that the original plan does not say

- **Date:** 2026-12-27
- **Decision:** recorded here in one place, because Yash asked for it (Dec 27: "record the things that are not in the original plan to the proper docs/ system").

| Subject | The plan said | What was done | Why |
|---|---|---|---|
| Sizes of the LSTM | Sizes for the MLP only; 54 combinations, 162 runs | One layer of 16, 32 or 64 units as well; 108 combinations, 324 runs | Ch3 3.4.7 names both models, and one size against three would favour the MLP. Not confirmed by Yash yet |
| A tie | Nothing | The model with fewer parameters, then fewer local epochs, then the shorter window | A rule has to exist before the scores are known. It was not needed |
| Small differences | Nothing | Below 0.03 two combinations are called not told apart | One below-usual validation record moves a score by 0.014 |
| Two input windows | Compare 3 and 6 months | The plan first checks that both are scored on the same validation records | A longer window could have lost records, and then the scores would not compare |
| Engine of tuning and pilot | Flower by default | The native engine, named in their two files under `configs/experiments/` | It is faster and gives the same models (S2 with seed 0, compared before and after the choice). The experiments run on Flower (next entry) |
| Starting values | Freeze into `configs/base.yaml` | The tuning keeps its own starting values in `configs/experiments/tuning.yaml` | Otherwise a freeze would turn every tuning run into a run of another condition |
| Median bandwidth | A placeholder of 1.0 | 87.2, by the formula that Yash chose on Dec 26, rounded to three digits | Training and upload take equal time at a typical station |
| T pilot | Raise T to 200 and then 300 while the score rises | The same, with the means taken over the ten seeds together, and a stop at 300 for Yash to decide | The plan did not say how to combine the seeds or where to end |
| Overfitting | Nothing | Training and validation scores compared after every round | Asked for by Yash |
| Running the experiments | A planner in M6 | Built in M4: it stops, goes on, repeats a failed run once and sets damaged runs aside | 324 runs need it |
| Tables | Commit the small outputs | T-tune and T-pilot are committed with the list of runs behind them | They are the evidence for the settings |

- **Decided by:** the reasons in the table; every open one is marked `ASSUMPTION` in `docs/plan/15-assumptions-and-open-questions.md`
- **Supporting runs:** `ambagai exp tuning`, `ambagai exp pilot`

## 2026-12-27: All experiments run on Flower

- **Date:** 2026-12-27
- **Decision:** every experiment and sensitivity run uses the `flower` engine, the default in `configs/base.yaml`. `configs/experiments/exp1.yaml` names it as well. The tuning and the pilot stay as they were run, on `native`.
- **Why Flower:** its stations train in separate worker programs and exchange the model with the server as messages, which is closer to real stations and to the test run planned in M10. A worker can also crash on its own. Which stations are offline and how slow they are comes from this project's own code on both engines, and so do the results: they are the same.
- **What neither shows:** a real network or a real station computer. Both are simulated from the assumptions of Chapter 3.
- **Why it can be mixed:** both engines end at the same model for the same settings and seed. One run of the trial of Experiment 1 is compared once more. Within an experiment every run uses Flower.
- **Cost:** a run takes about twice as long as on the native engine, because Flower passes every model between processes.
- **Decided by:** Yash (Dec 27: "Default flower", and for all experiments: "Then all the reason to default flower")
- **Supporting runs:** the comparison in the entry on the reference run above

## 2026-12-27: Full experiments run on Yash's laptop, trials here

- **Date:** 2026-12-27
- **Decision:** the full sets, starting with the 80 runs of Experiment 1, run on Yash's laptop (Garuda Linux, Ryzen 7, 16 GB). On the cloud computer there is only a small trial: all 8 scenarios with seeds 0 and 1. The tuning (324 runs) and the T pilot (10 runs) were made on the cloud computer and stay as they are.
- **Why:** Yash does not want to wait for full sets in the cloud. All runs that are compared with each other have to come from one processor, so a set is not split between two computers.
- **The trial is no result:** it is marked as one, goes to `results/exp1/trial/` and gives no tau.
- **Mixed on purpose:** the settings were chosen on one processor and are used on another. That changes the last digits of a score and not the choice, whose margin is noise in any case.
- **Decided by:** Yash (Dec 27: "Do not run the full thing coz it will take time create smaller versions if you must ... I will run the full thing on my laptop")
- **How:** `docs/run-experiments.md`

## 2026-12-27: Measures and tables that the plan did not have (M4)

- **Date:** 2026-12-27
- **Decision:** A run's summary has five more fields than chapter 10 listed: the counts of right and wrong predictions (`test_confusion`), the gap between the high and the low tier (`tier_gap_ba`), how many stations of a tier lack a demand level (`tier_n_flagged`), the recall of each level over all test months of a tier (`tier_recall`) and the standard deviation of the participation rates (`sd_u`). Experiment 1 has a second table, T-exp1-tiers, which shows the two tier fields beside the mean station scores.
- **Why:** chapter 10 asked for the first, the second and the last without naming a field. The two tier fields are an addition to Ch3 3.5.2, because its tier means can mislead: 28 of the 47 stations have no month of some demand level in the test months, November and December 2025, and in the low tier 14 of 16. Such a station is scored on the levels it has, mostly without below usual, the hardest one, so the low tier can score higher without being predicted better. Ch3's definition itself is unchanged.
- **Assumed:** the entries of 2026-12-27 in `docs/plan/15-assumptions-and-open-questions.md`: 10% of 47 stations is 5, a standard deviation over all 47, no value for evenness when nobody took part, station figures that show means over seeds, and when numbers count as results.
- **For the paper:** draft text for 3.5.1 and 3.5.2 is in `docs/thesis-additions/tier-scores.md`.
- **Decided by:** recorded for Yash
- **Supporting runs:** `tests/test_metrics_station_scores.py`, `tests/test_engine_measures.py`, `tests/test_reporting_exp1.py`; six real runs calculated again separately

## 2026-12-27: The docs have diagrams to trace every part by

- **Date:** 2026-12-27
- **Decision:** every finished part of the simulation has a Mermaid diagram in the plan page that explains it, and `docs/plan/16-traceability.md` leads to all of them, from the research questions down to one round of one run. Yellow boxes are what was added after the original plan, dashed ones what is not built yet. A new part comes with its diagram and its trace entry (`AGENTS.md`).
- **Not in the plan:** the plan had tables for tracing and no diagrams.
- **Why:** Yash wants to be able to trace everything by looking at it.
- **Kept true by:** `scripts/check_diagrams.py`, which also runs as a test. It checks that every module, file, command, setting, thesis section and equation in a diagram exists, and that no diagram is missing from the entry page. Whether an arrow is right is still for a person to check.
- **Assumed:** the most that is readable without zooming, 18 boxes and 36 characters in a line (2026-12-27 in `docs/plan/15-assumptions-and-open-questions.md`).
- **Decided by:** Yash (Dec 27: "as long as everything is properly and visually documented (like mermaid diagrams and all) i am good so i can trace it")
- **Supporting runs:** `tests/test_diagrams.py`

## 2026-12-27: Every experiment ends with tables and figures for the report

- **Date:** 2026-12-27
- **Decision:** each experiment comes with its tables and figures for the thesis report, made from its finished runs by one command, `ambagai results report`. Figures are written as PDF and as PNG at 300 dpi, all in one style, and everything is marked as a trial when it is not the full set. `docs/run-experiments.md` lists what each experiment gives, and `docs/plan/16-traceability.md` which research question it answers.
- **Beside the plan:** the plan has the tables, the figures and the command. New is that no experiment counts as built without them.
- **Decided by:** Yash (Dec 27: "that should be also part of the sop", about getting the figures and tables from the runs for the report)
- **Supporting runs:** `tests/test_reporting_exp1.py`, `tests/test_figure_style.py`

## 2026-12-27: Validation check 1 compares both models after equally many training steps (M4)

- **Date:** 2026-12-27
- **Decision:** `ambagai validate check1` compares federated training under S0, all 47 stations in every round, with training on the pooled records. The pooled model is judged after as many training steps as the federated run takes, about 7 passes over the records. The comparison after equally many passes, 300, which the plan named first, stays in the report beside it.
- **Why:** the pooled model overfits. Its validation score is highest around pass 11 (0.721) and falls to 0.623 at pass 300, while its score on the training months rises from 0.744 to 0.927.
- **Both gaps:** the federated model scores 0.733 on the validation months. The pooled one scores 0.719 after equal steps, a gap of 0.014, and 0.625 after equal passes, a gap of 0.108. The limit is 0.05. Mean over 10 seeds, tuned settings.
- **Known beforehand:** both gaps had been measured before the choice, with the starting settings: 0.012 after equal steps and 0.103 after equal passes. The choice rests on the overfitting, and the other gap is always reported.
- **Against overfitting:** the check logs and reports the pooled model's score on the training and on the validation months after every pass. The best pass is shown and not used, because picking it would tune the pooled model on the validation months. No score of the test months is used.
- **Also new:** a case in which both models have to be equal (one step per station), three wrong averages that have to be noticed, and a rule that every station took part in every round.
- **The limit of 0.05:** Yash keeps it (Dec 27: "Keep 0.05"). The question named the 0.014 that had been measured, and that the thesis gives no number.
- **Assumed:** those three. `docs/plan/15-assumptions-and-open-questions.md` lists everything in checks 1 and 2 that is not in the original plan, with what Yash has accepted and what is still open ("Checks 1 and 2 beside the original plan").
- **Decided by:** Yash (Dec 27, asked whether the two models may be compared at equal training steps: "Do not overfit so do what you can to avoid that and record the things that are not in the original plan to the proper docs/ system")
- **Supporting runs:** `runs/validation_check1/`, 10 federated runs and 10 pooled trainings; `tests/test_check1_parts.py`, `tests/test_check1_run.py`

## 2026-12-27: A milestone passes on its small version

- **Date:** 2026-12-27
- **Decision:** where a milestone needs a full set of runs, its small version is enough to pass it. The point is then marked "passed on the small version", and the full set goes on one list of runs still owed, in `docs/plan/13-milestones-and-checkpoints.md`. The first line is Experiment 1 with its 80 runs.
- **Not in the plan:** the plan closes a milestone only when every point is met in full.
- **Why:** the full sets run on Yash's laptop, and the next milestones do not have to wait for them. A small version shows that the code works from the runs to the tables.
- **What does not change:** the numbers of a small version are no results. They are marked as a trial, give no `results/tau.json` and choose nothing. The issue of a full set stays open until its runs are in.
- **Assumed:** the list is empty before CP9 (`docs/plan/15-assumptions-and-open-questions.md`). Replaced on 2027-01-02: the full runs come after all milestones, CP9 included ([entry](#2027-01-02-the-full-runs-come-after-all-milestones)).
- **Decided by:** Yash (Dec 27: "for something that needs full runs - do the smaller versions and mark them as passed and completed so we can proceed with the other Milestones")

## 2026-12-27: Evidence for checkpoint CP4 (M4, issue #113)

- **Date:** 2026-12-27
- **Result:** three of the five points are met in full and two passed on the small version. So M4 passes on its small version. The full Experiment 1 and tau are still owed (#97).

| Point | Result | Where it is proved |
|---|---|---|
| Check 1 and check 2 reports exist and pass, or Yash accepts the deviations | **Met in full.** Check 1 passes over all 10 seeds: federated and pooled training differ by 0.014 in validation balanced accuracy at equally many training steps (limit 0.05; Yash, Dec 27: "Keep 0.05", asked with the 0.014 in hand). Check 2 passes with a changed rule, which Yash accepted on Dec 27 | The entries on both checks; `results/validation/`, made again with `ambagai validate check1` and `ambagai validate check2` |
| Tuning table exists; E, learning rate, hidden layers, window and T are recorded | **Met in full.** 324 runs and 10 pilot runs: MLP 64/32, window 6, E = 2, learning rate 0.01, T = 150 | `results/tuning/tables/T-tune.md`, `results/pilot/tables/T-pilot.md`, the entries on both above |
| Median bandwidth set from the chosen model before the first run of Experiment 1 | **Met in full.** 87.2, frozen before the trial below | `configs/base.yaml`, the entry on the chosen settings above |
| T-exp1 and F-1, F-2, F-3 for the baseline exist; `results/tau.json` is written | **Passed on the small version**, without tau. 16 of 80 runs: 8 scenarios, seeds 0 and 1, on Flower from a clean clone. Both tables and the three figures are made from them and marked as a trial. The full set and tau are owed (#97) | The runs and the tables are kept outside the repository; `docs/plan/13-milestones-and-checkpoints.md` lists what is owed |
| Yash reviews the first numbers (class shares, balanced accuracy, participation by tier) | **Passed on the small version.** On Dec 27 Yash got the participation and balanced accuracy of the trial, with F-2 and T-exp1, and asked whether they fit the thesis. The class shares were confirmed with the tables of M1. The numbers of the full set get a look of their own when they are in | T-exp1, T-exp1-tiers and F-1 to F-3 of the trial; T-data-2 |

- **Checked by:** a separate check from a clean clone: the data build, both checks (check 1 with 2 seeds), the small Experiment 1, its report and all tests pass, and its tables are the same files as the ones of the trial
- **The trial:** all 16 runs finished at the first try in 5 minutes 17 seconds, three at a time on 4 cores. No training failed and no station was skipped. The same 16 runs on the native engine end at the same 16 models and validation scores.
- **What the trial cannot show:** intervals. With two seeds some 95% intervals are wider than the scores themselves, and in F-1 they reach below 0 and above 1.
- **Supporting runs:** `ambagai exp exp1 --set "exp.seeds=[0,1]"` and `ambagai results report --experiment exp1 --set "exp.seeds=[0,1]"` at 97b222d (runs at a48ff0e)

## 2026-12-27: ruff and basedpyright check formatting, docstrings, types and the tests too

- **Date:** 2026-12-27
- **Decision:** `make check`, and with it every pull request, also stops at untidy formatting (`ruff format --check`), at a missing docstring outside the tests (ruff's D1 rules), at a function without types on its arguments or its return (ANN), at a few needless detours (C4, SIM), and at type errors in `tests/`, on the same level as `src/`. Both versions are fixed in `uv.lock`, so every computer gives the same result.
- **Not in the plan:** chapter 03 named ruff for linting and formatting, and mypy as an option. ruff's formatting was only a warning, and basedpyright took the place of mypy without a record.
- **Left out on purpose:** docstrings in tests, where the name says what is checked (about 200 have none); `Any` as a type, for values read from YAML or JSON; formatting of notebooks, which would disturb an open one; and the other rule sets of ruff, which would have changed many files for little.
- **Two folders were hidden until now:** ruff's settings leave out the top folder `data/`, and the way that was written also hid `src/ambagai/data` and `src/ambagai_eda/data`, without a word. Both are checked now and their findings are repaired. `tests/test_lint_coverage.py` stops at any Python file that ruff or basedpyright leaves out, apart from the frozen scripts in `docs/plan` and `docs/literature/snapshots` and, for basedpyright, the one script in `.agents`.
- **What it does to prepared data and runs:** any change in `src/ambagai/data` makes the next `ambagai data build` prepare the data again. The tables come out the same to the byte, but runs made before this change count as made with another build of the data. An experiment with only a part of its runs finished then stops with a message and does not mix or repeat them; one whose runs are all finished can still be reported. So a set of runs is finished before this change is pulled, as `docs/run-experiments.md` asks for every pull. A set that was stopped by the pull goes on with the commit before this change and its data built again.
- **What a groupmate notices:** `make format` tidies everything. The hook at a commit still only warns about formatting, so a commit is never held up by it.
- **Cost:** `make check` takes about two seconds longer.
- **Decided by:** Yash (Dec 27: "use ruff llinter basedpywright for consistency and linting"); the choice of rules is an assumption
- **Supporting runs:** none; no program behaves differently, and the feature and sequence tables built before and after are equal to the byte

## 2026-12-27: Open-source readiness is a milestone of its own (M11)

- **Date:** 2026-12-27
- **Decision:** a new milestone, M11, prepares the repository for an application to OpenAI's Codex for Open Source program: an audit, a public description that matches the code, the license question, contribution and security documents, a check of the setup, an installable Python package, a release draft, the application brief and a final report. Yash wrote the brief and added the package. Only the milestone and its issues (#192 to #202, #204) exist so far; the work starts when Yash says so.
- **Not in the plan:** the original plan ends at M9, and M10 was added on Dec 26.
- **What does not change:** no research question, method, assumption, experiment or result. M11 is not part of the thesis.
- **For people to decide:** the license belongs to all owners of the code, so no LICENSE file is added before they approve one. Tags, releases and the application itself are Yash's.
- **Order:** Yash agreed to the package for the time when the thesis results are stable. The other tasks need no other milestone.
- **No milestone waits for the full runs:** "stable" is taken to mean after CP9, which needs them, so CP11 can pass without the package (Yash's rule that full runs hold up no milestone). Since 2027-01-02 CP9 passes on the small version, and "stable" means after the final freeze.
- **Assumed:** that reading of "stable". The application brief stays out of the repository because it holds personal details; Yash's brief does not ask for that. The changes come as branches and pull requests (`docs/plan/15-assumptions-and-open-questions.md`).
- **Decided by:** Yash (Dec 27: "This issue is for another milestone and I want you to create them"; "Yes, add it to M11" for the package)
- **Supporting runs:** none (planning only)

## 2026-12-28: Values that the papers of RBCS-F and E3CS leave open (M5, issues #62 and #63)

- **Date:** 2026-12-28
- **Decision:** `docs/mechanism_review.md` now has every rule, value and starting state of RBCS-F and E3CS with its page. Where a paper gives several values or none, a default is chosen and marked: V = 5 for RBCS-F, a minimum chance of half an equal share (0.5 x K / 47) for E3CS, a random order for equal queues, and FedAvg's weights for RBCS-F.
- **Not in the plan:** plan chapter 07 left these values to be taken from the papers, and the papers do not settle all of them.
- **Why:** V = 5 is the fairest of the values the paper tries, and there a smaller V ended at a higher accuracy (p. 12). Half an equal share did best on uneven data in the E3CS paper (p. 13 and 14) and is the 0.10 that Ch3 3.5 quotes from it.
- **Not tuned:** no value was chosen by looking at this study's records.
- **Checked against the papers:** with the papers' own simulated clients, the queues of RBCS-F level off where its Fig. 2 (p. 9) shows it, and the share of successes under E3CS is the one in its Fig. 4 (p. 12).
- **Settled in the next entry:** the averaging of E3CS, how it treats stations picked by the floor, and the target rate and unit of time of RBCS-F.
- **Assumed:** all defaults named here, until Yash decides otherwise (`docs/plan/15-assumptions-and-open-questions.md`).
- **Decided by:** recorded for Yash
- **Supporting runs:** `tests/test_selection_published_figures.py`, `tests/test_selection_queues.py`, `tests/test_selection_exchange_time.py`, `tests/test_selection_chances.py`


## 2026-12-28: How RBCS-F and E3CS fit this study (M5, issues #62, #63 and #64)

- **Date:** 2026-12-28
- **Decision, RBCS-F:** the target rate is 0.75 x K / 47, and the median station time of a run counts as 4.6 seconds. V = 5, alpha = 0.1 and lambda = 1 are the paper's, and the updates are averaged with FedAvg's weights (Ch3 Eq 3.6).
- **Decision, E3CS:** a returned update counts with its station's share of the training rows of all 47 stations, and the current global model stands in for everyone else, as in the paper (Eq 5, p. 6; Algorithm 1, line 9, p. 9).
- **Decision, E3CS with the floor:** the floor's picks go first, have a chance of 1 and keep their weight. The published rule runs on the places and stations left: the minimum chance is 0.5 x places left / stations left, and the weight update uses the same two numbers. With no places left nothing is drawn and no weight changes.
- **Not in the plan:** plan chapter 07 averaged E3CS's updates over the selected stations only. That was a mistake and is corrected there. The papers have no floor, and RBCS-F's paper has times in seconds, 40 clients and no text about averaging weights.
- **Why the target rate:** the paper's 0.15 is 0.75 of its equal share of 8 / 40. With K = 5 an equal share is 5 / 47 = 0.106, so a fixed 0.15 could not be reached and the queues would grow for ever.
- **Why 4.6 seconds:** V weighs time against queue length. In the paper's setup (p. 9) the four classes of clients need about 2.4, 3.7, 5.6 and 11.4 seconds, so the median client needs 4.6. Our times have no unit, so the median is used to set one. It is the same number for all stations and all rounds and tells RBCS-F nothing about a single station.
- **Why the weight update follows the places left:** with one place and 38 stations left, the step for ten places would multiply a weight by 7.5 after one success, against 1.28 without a floor.
- **What follows for the comparison:** with 10 of 47 equally large stations returning, E3CS moves the model 10 / 47 = 0.21 of the way that the baseline does. It learns more slowly per round because of its averaging, whatever stations it selects.
- **Run ids:** the new settings count only in runs of the mechanism they belong to. The finished runs keep their ids.
- **Not tuned:** no value was chosen by looking at an accuracy.
- **Assumed:** all of this, until Yash decides otherwise (`docs/plan/15-assumptions-and-open-questions.md`).
- **Decided by:** recorded for Yash
- **Supporting runs:** `tests/test_selection_rbcs_f.py`, `tests/test_selection_e3cs.py`, `tests/test_selection_published_figures.py`, `tests/test_config_mechanisms.py`

## 2026-12-28: What every selection mechanism gets from the round loop

- **Decision:** a mechanism is told the median of the station times before round 1 and, after each round, how long every station took that answered. The participation floor sits around the mechanism: it picks first, and the mechanism fills the places that are left, also when there are none. Ties inside the floor have a random stream of their own. Mechanisms whose weights do not add up to 1 share one tested sum, w(t) plus each station's change times its weight.
- **Why:** F3AST, RBCS-F and E3CS have to fit one interface, so that the round loop, both engines, the logs and the saved points never ask which one runs (chapter 07 has the picture). RBCS-F learns exchange times and weighs them in seconds, which needs the times of the answers. Its paper gives the settings in seconds, so it also needs a unit that turns our times into theirs. The median station time is that unit and nothing else. No mechanism uses the deadline, so it is not passed on. `mechanism_state.parquet` has a column for each value a mechanism can report, RBCS-F's two times included.
- **Assumed:** the two entries of 2026-12-28 in `docs/plan/15-assumptions-and-open-questions.md`.
- **Decided by:** recorded for Yash
- **Supporting runs:** `tests/test_selection_base.py`, `tests/test_selection_aggregators.py`, `tests/test_engine_native.py`; the baseline under S2, seed 0, ends at 7f818f621ce1 on both engines as before

## 2026-12-28: Validation check 4 built (M5, issue #96)

- **Date:** 2026-12-28
- **Decision:** `ambagai validate check4` plays the simulator's F3AST, RBCS-F and E3CS on made-up stations, without training and without the floor, once with each paper's own clients and settings and once with this study's. Nineteen rules compare them with the papers: the equations in every round, and the published behaviour in the long run. Nineteen broken versions have to be rejected.
- **Not in the plan:** the plan asked for three behaviours of F3AST and the guarantees of the other two. Added are the comparison of every number in every round with a second writing of the equations, the averaging weights read from the averaged model itself, the study's own settings beside the papers', and the broken versions.
- **Why:** a mechanism can reach the right long-run rates with a wrong step in between, and a check that accepts everything looks the same as a passed one.
- **Judged with V = 5 only:** RBCS-F's promise is for endless training. With V = 50 its slowest clients are still below their share after 3,000 rounds, as the paper warns (section 5.2.2, p. 8). The report shows both.
- **E3CS's shares only from below:** it draws stations one after another, so a station's share of rounds is close to its chance but not equal to it. The chances themselves are tested exactly.
- **Not tuned:** no record of this study is used. The limits were set before the simulator's own mechanisms were finished, on small versions of them written from the papers, and not changed afterwards.
- **Assumed:** all limits, until Yash accepts them (`docs/plan/15-assumptions-and-open-questions.md`).
- **Decided by:** recorded for Yash
- **Supporting runs:** `tests/test_check4_paper.py`, `tests/test_check4_run.py`, and all rules on the simulator's own mechanisms with seeds 0 to 9

## 2026-12-28: F3AST and the participation floor are built as Chapter 3 writes them

- **Decision:** F3AST follows Eq 3.7 to 3.11, 3.13 and 3.14. The participation floor follows Eq 3.12 and works around any mechanism. Where the paper by Ribero et al. says something else or leaves a point open, the code follows Chapter 3, and chapter 07 of the plan lists every such point with its page.
- **Why:** the thesis is the source of truth. The plan had one point to confirm: the rate of F3AST counts selections and not returned updates, and the paper does the same (Eq 5, page 5).
- **Checked:** every equation on a hand example; the three guarantees of 3.4.5 on made-up availability; a floor of 0 gives the published mechanism with the same random draws; and the older simulation behind Chapter 3 (`floor_sim.py`), which shares no code with this one, gives the same selections, rates and share of floor places, on made-up stations and on the 47 real ones.
- **Not built:** a limit on F3AST's averaging weights. Neither Chapter 3 nor the paper has one. With a rate step of 1 / T a weight can grow to at most 2.71 times its starting value in 150 rounds.
- **Assumed:** four entries of 2026-12-28 in `docs/plan/15-assumptions-and-open-questions.md`.
- **Decided by:** recorded for Yash
- **Supporting runs:** `tests/test_selection_f3ast.py`, `tests/test_selection_floor.py`, `tests/test_selection_floor_real.py`, `tests/test_engine_run_points.py`

## 2026-12-29: Validation check 3 counts the participation floor again from the records (M5)

- **Decision:** `ambagai validate check3` does ten runs of the adapted mechanism with a floor of 0.10 and works out for every round who was behind the floor and who should have been selected. It takes who was online from the simulator's matrix and who was selected from the round table. The code that does this (`metrics/floor_audit.py`) shares nothing with the floor itself, and what the floor logged is only compared at the end. Every run with a floor also reports `floor_violations` from it, so Experiment 2 is audited run by run.
- **Why:** a check that believed the floor's own log would pass a floor that is wrong and says it is right. It also has to be able to fail, so 12 records with a mistake put in on purpose are judged every time, from no floor at all to one station forgotten in one round.
- **Outcome, F3AST under S2, K = 10, seeds 0 to 9:** passed. In 1,500 rounds nobody behind the floor was left out while there was room. In 4 to 8 rounds per run more than 10 stations were behind, which Chapter 3 allows. Between 15.7% and 16.1% of the places went to stations behind the floor.
- **Still to do:** the check runs with the mechanism that Yash chooses at CP5. Until then it is F3AST.
- **Assumed:** the two entries of 2026-12-29 in `docs/plan/15-assumptions-and-open-questions.md`.
- **Decided by:** recorded for Yash
- **Supporting runs:** `runs/validation_check3/`, 10 runs on Flower; `tests/test_check3_run.py`, `tests/test_metrics_floor_audit.py`

## 2026-12-29: Experiment 2 runs all three mechanisms, and its best one goes into Experiment 3 (M5, issue #114)

- **Date:** decided on 2026-12-29. The rule in full, with the order in a tie and the step at the edge, was written down on 2026-12-30
- **Decision:** F3AST, RBCS-F and E3CS stay modules that one setting switches (`selection.mechanism`). Experiment 2 runs all three with the participation floor: 13 configurations each, 39 in all, 390 runs with 10 seeds. The best configuration goes into Experiment 3 against the baseline.
- **Known when the rule was written:** Experiment 2 itself had not started, but seven of its 39 configurations had been run before for other reasons, six of them with K = 10:
  - Validation check 3 ran F3AST with a floor of 0.10 and all ten seeds. That is one of the 39, setting for setting. Every station reached 0.10 in every seed, and the mean validation score was 0.723. So at least one configuration is feasible at 0.10.
  - The trials of M5 ran all three mechanisms without a floor and with a floor of 0.10, seeds 0 and 1. Their mean validation scores were 0.74 and 0.72 for F3AST, 0.72 and 0.72 for RBCS-F, and 0.59 and 0.59 for E3CS. F3AST without a floor and E3CS both times left stations below 0.10. E3CS without a floor also ran with seed 2 and scored 0.59.
  - One run of E3CS with K = 5 and a floor of 0.10, seed 0, was made in a check. 25 stations stayed below 0.10, and its score was not looked at.
  - Who takes part was known for K = 5 and K = 10, without a floor and with 0.10, from the simulation in the mechanism review (`scripts/compare_participation.py`, the same ten seeds, no training). With K = 5 and a floor of 0.10, F3AST keeps every station at 0.10 in every seed, and RBCS-F and E3CS do not: their lowest rates are 0.093 and 0.053.
  - No validation score was known for K = 5 or K = 15 under S2, or for any other floor.
- **What that means for the rule:** its steps come from the thesis, and none was chosen or changed because of these numbers. Experiment 2 makes all 390 runs in its own folder and does not count the earlier ones. The rule is not changed after its first run.
- **The rule:**
  1. A configuration is feasible when every station's successful participation rate is at least 0.10 in every one of the 10 seeds.
  2. Among the feasible configurations of all three mechanisms together, the highest mean overall balanced accuracy on the validation months wins.
  3. Equal means are settled in a fixed order: the higher lowest participation rate, the smaller K, the smaller floor, and then F3AST before RBCS-F before E3CS.
  4. The target drops to 0.05 only when no configuration of any mechanism is feasible. When none is feasible then either, nothing is chosen and Yash decides.
  5. When the winner lies on the edge of the grid, the grid grows by one step, K + 5 or floor + 0.05, for the winning mechanism only, and the choice is made again. The target stays what it was: once it has dropped to 0.05 it is 0.05 for the added configurations too, and 0.10 is not tried again.
- **What never decides:** a test record, a single seed, or a trial. The report shows the best configuration of every mechanism beside the winner.
- **Each mechanism's own parameters** stay at the values settled in M5. None is tuned for this experiment.
- **From the thesis (3.5):** the target of 0.10, the lower one of 0.05, the highest validation score, no test records, and a grid that may be extended by 5 or 0.05. **Assumed beyond it:** "in every seed" (Yash, Dec 20), one choice over three mechanisms, the order in a tie, one step at the edge and only for the winner, the target that stays at 0.05 once it has dropped, and that one feasible mechanism is enough to keep the target at 0.10 (`docs/plan/15-assumptions-and-open-questions.md`).
- **Not as the thesis has it:** 3.2 lets the review choose the mechanism, and 3.4.10 and 3.5 speak of one mechanism with 13 configurations. The text of the thesis stays as it is (Yash, Dec 29: "We cannot change the writing now"). What differs is described in `docs/thesis-additions/experiment-2-three-mechanisms.md`.
- **Why all three:** the review found no clear winner without training. All three can be measured under the same conditions for about three times the runs, and a rule that is fixed beforehand is fairer than a choice by judgement.
- **Known beforehand, and no reason to change the rule:** a floor of 0.10 leaves no room above the target of 0.10, so at K = 10 all ten seeds reached it in about 90% of simulations; E3CS leaves about 14 of 47 stations below 0.10 even with the floor, because it also draws stations that are offline; and E3CS learns slowly because of the averaging in its paper.
- **Decided by:** Yash (Dec 29, asked why one mechanism has to be picked and offered this plan with its 390 runs: "Yes I can accept that", and later the same day "I already said this why are we repeating"). The details of the rule are recorded for Yash
- **Supporting runs:** none of Experiment 2 yet. The earlier ones above are `runs/validation_check3/` and the trials of M5, which are kept outside the repository. The rule in full is in `docs/plan/11-experiments.md`, "How the configuration is chosen"

## 2026-12-29: Evidence for checkpoint CP5 (M5, issue #114)

- **Date:** 2026-12-29
- **Result:** all five points are met, so M5 passes.

| Point | Result | Where it is proved |
|---|---|---|
| A floor of 0 gives each published mechanism's selection exactly | **Met.** All three choose exactly as published. A second writing of the mechanisms agrees with the simulator in 28,800 rounds of F3AST and 6,240 of RBCS-F and E3CS, 35,040 in all, with and without a floor: 0 rounds differ | `tests/test_selection_floor.py`, `tests/test_selection_huang_floor.py` |
| The three guarantees of the floor hold on made-up availability | **Met.** Each has a test of its own. A recount of real runs agrees: S2 with ten seeds, and S4 with a low tier that is online in 10% of the rounds, where the floor goes unmet and the rounds go on | `tests/test_selection_floor.py`; chapter 07 of the plan, "Participation floor" |
| Check 3: nobody behind the floor is left out while at most K are behind | **Met.** 0 broken rounds in 1,500, and all 12 mistakes put in on purpose are rejected | `ambagai validate check3` |
| Check 4: each mechanism behaves as its paper says | **Met.** All rules hold, and all 19 wrong versions are rejected | `ambagai validate check4` |
| Yash records the mechanism for Experiments 2 and 3, or runs Experiment 2 for all three | **Met.** Experiment 2 runs all three | The entry above, and the end of `docs/mechanism_review.md` |

- **Checked by:** a separate check from a new clone of main at 31453445dd24894d3839f4a9b6f3739863e50f9f, with a new data build
- **Check 3 ran with F3AST.** RBCS-F and E3CS passed it with one seed each. The floor is the same code around all three, and every run of Experiment 2 is counted again in the same way: a single broken round stops the experiment.
- **Decided by:** recorded for Yash
- **Supporting runs:** `runs/validation_check3/`, 10 runs on Flower; the reports in `results/validation/`, made again with the two commands

## 2026-12-30: Experiment 3 is planned from Experiment 2's choice or from values given by hand (M6, issue #99)

- **Decision:** `ambagai exp exp3` runs the adapted mechanism and the baseline in every scenario with every seed, both with the same K. The mechanism, K and floor are in `exp3.adapted`: null takes them from `results/exp2_choice.json`, and a value given by hand wins over the file, whether it is written as `exp3.adapted.K` or as `fl.K`, and also when it equals the default. The baseline runs of Experiment 1 are used again when K = 10 and every other setting is the same.
- **Why:** the full runs wait, and the experiment has to work with any of the three methods until then (Yash, Dec 29: "make sure it is still configurable").
- **Not mixed with the thesis's result:** a comparison with a value given by hand is a trial, also when the value equals Experiment 2's choice. The runs themselves are the same runs, so the full set uses them again.
- **Run ids:** the section `exp3` counts with fixed values in the config hash, as the seeds already do. No finished run gets another id.
- **Not in the plan:** the values by hand, and using a part of Experiment 1's runs when not all of them are finished.
- **Assumed:** the two entries of 2026-12-30 in `docs/plan/15-assumptions-and-open-questions.md`.
- **Decided by:** Yash for the three methods and for keeping it configurable (Dec 29); how it works is recorded for Yash
- **Supporting runs:** `tests/test_experiments_exp3.py`

## 2026-12-30: Paired tests, Holm correction and the outperform verdict built (M6, issues #83 to #86 and #88)

- **Decision:** `ambagai.stats` pairs two sets of runs by seed, gives the mean difference with its 95% interval, the exact two-sided Wilcoxon p, the Holm corrected p and whether the first side is higher, lower or neither, and judges the outperform rule of Ch3 3.5. Experiment 1's report has a new table, T-exp1-paired, which compares every scenario with S0.
- **Not in the plan:** the plan tested five metrics in Experiment 3, all in one family. That is 8 x 5 = 40 tests. Ten seeds give no p below 2 / 1024 = 0.00195, and 40 x 0.00195 = 0.078, so no result could ever have been significant. A family can hold at most 25 tests.
- **Default until Yash chooses:** one family per experiment stays, because Ch3 3.5.5 asks for it: "The Holm correction will be applied to account for multiple statistical comparisons within each experiment." Only the list of tested metrics is open. In Experiment 3 only the two metrics of the outperform rule are tested (16 tests, smallest corrected p 0.031). Low-tier accuracy, time to tau and round duration have their difference and interval. The list is a setting, `stats.tested`. The other setting, `stats.holm_family: per_metric`, departs from 3.5.5 and marks a report as a trial.
- **When to choose:** before Experiment 3 is run. A list of tests that is picked after seeing the results is no fair test.
- **Our own count of the sign patterns:** SciPy's exact mode is not exact when differences are equal. The count gives SciPy's value without ties, and that of its permutation test over all patterns with them.
- **Also new:** a test that could not have been significant, whatever the runs show, says "cannot decide" and not "no significant difference", in the table, the CSV and the log. The verdict has `decidable` beside it.
- **Run ids:** the new settings compare finished runs and change none, so they are not in the config hash. `stats.ci` always counts there with its default, so another interval can be used on finished runs. Every run keeps its id.
- **Assumed:** three entries of 2026-12-30 in `docs/plan/15-assumptions-and-open-questions.md`.
- **Decided by:** recorded for Yash
- **Supporting runs:** `tests/test_stats_wilcoxon.py`, `tests/test_stats_holm.py`, `tests/test_stats_compare.py`, `tests/test_reporting_exp1.py`; the report of the 16 trial runs of Experiment 1, whose older two tables come out the same to the byte

## 2026-12-30: The small version of Experiment 2 passes (M6, issues #89, #92 and #98)

- **Date:** 2026-12-30
- **Result:** the points of checkpoint CP6 on Experiment 2 are **passed on the small version**: seeds 0 and 1 of all 39 configurations, on Flower. The 390 runs of the full set are owed (`docs/plan/13-milestones-and-checkpoints.md`), and #92 and #98 stay open until they are in. #89, the plan of runs, is met in full.

| Point | Result | Where it is proved |
|---|---|---|
| The pilot runs are the cells with K = 10 and a floor of 0.10 | **Passed on the small version.** The 6 pilot runs came first, and the grid took them over without repeating one | The log of the experiment: 6 runs, then 72, then 10 |
| T-exp2 with feasibility and the chosen configuration; the rule for the edge applied if needed | **Passed on the small version.** The best configuration lay on the edge, so its mechanism got 5 more and the choice was made again. The same winner comes out when the choice is worked out from the run summaries without the program's code | `ambagai results report --experiment exp2` writes T-exp2, T-exp2-best and F-4 |
| F-4 | **Passed on the small version** | The same command |

- **What it showed about the program:** all 88 runs finished at the first try. No training failed, no station was skipped, and no floor broke its rule in any of the 10,200 rounds that had one. The same command given again repeats nothing and writes the same choice file to the byte. With all ten seeds it counts these runs as done. A choice from a trial goes into the trial folder, and Experiment 3 refuses it.
- **Time:** 33 minutes for the 78 runs, three at a time on 4 cores, and 12 for the 10 added ones while the tests ran beside them.
- **What it does not show:** which mechanism is best. With two seeds many intervals are wider than the differences between the configurations. The numbers are not used for anything and are not in the repository.
- **Decided by:** recorded for Yash
- **Supporting runs:** `ambagai exp exp2 --set "exp.seeds=[0,1]"` at a14a064 and `ambagai results report --experiment exp2 --set "exp.seeds=[0,1]"`

## 2026-12-30: Only an experiment's own seeds give a result

- **Decision:** a report, a choice and tau count as results only with exactly the seeds of the experiment's own settings: ten for the experiments, three for the tuning. Every other list makes a trial, also one that has all planned seeds and more. The order does not matter.
- **Changes an earlier rule:** since Dec 27 a longer list counted as the full set.
- **Why:** the tables now have p values. When seeds are added after a look at them, a result that is not significant can become so by luck, and the table would not show it. The thesis plans ten seeds (Ch3 3.4.10 and 3.5.5).
- **Runs with an eleventh seed** are not lost: the commands without `--set` use the ten planned ones and name the others in the log.
- **What does not change:** no run gets another id, and no finished run is repeated.
- **Assumed:** the entry "Added seeds" of 2026-12-30 in `docs/plan/15-assumptions-and-open-questions.md`.
- **Decided by:** recorded for Yash
- **Supporting runs:** `tests/test_experiments_runner.py`, `tests/test_reporting_run_groups.py`

## 2026-12-30: Equal seeds are a finding, too few seeds are not

- **Decision:** a paired test says "cannot decide" only when its number of pairs and the number of tests could not have given a significant result, whatever the runs showed. Pairs with the same value on both sides are counted before they are taken out. With enough seeds, mostly equal pairs give "no significant difference", and the table, the CSV and the log have the number of equal pairs.
- **Changes an earlier rule:** in the first version of the same day, equal pairs lowered the number that counts, so ten finished seeds could end at "cannot decide".
- **Why:** in a trial of Experiment 3, the lowest participation was the same on both sides under most seeds. That is something the runs show: the mechanism did not raise it. "Cannot decide" hid that behind the words for a trial that is too small.
- **For the verdict:** the mechanism then does not outperform, and `decidable` stays true. Accuracy that is the same is not lower, so it does not stand in the way.
- **What does not change:** no p value, no corrected p and no "higher" or "lower". The missing values of a time to tau can still lead to "cannot decide".
- **Not claimed:** that the two sides are equal. The mean difference and its interval stand beside the result.
- **Assumed:** the entry "Many equal pairs" of 2026-12-30 in `docs/plan/15-assumptions-and-open-questions.md`.
- **Decided by:** recorded for Yash
- **Supporting runs:** `tests/test_stats_wilcoxon.py`, `tests/test_stats_compare.py`, `tests/test_reporting_exp1.py`

## 2026-12-30: Experiment 3 ends with its tables and figures (M6, issues #99, #102 and #103)

- **Decision:** `ambagai exp exp3` ends with four tables (T-exp3-verdict, T-exp3, T-exp3-measures, T-exp3-tiers) and five figures (F-1, F-2, F-3, F-5, F-6). `ambagai results report --experiment exp3` makes them again from the runs.
- **Before anything is paired:** the two runs of a pair are compared by what they wrote: K and every other setting outside the selection, who was online, all station times, and the first model. A difference stops the report and is named.
- **Time to tau:** left open with the reason until Experiment 1 is complete. A tau from runs with other settings is not used.
- **Not in the plan:** the table with the verdict only, the two tables with every measure of both approaches, a folder for each trial, and "cannot decide" as a verdict of its own. With two seeds no test can succeed, and a plain "no" would look like a finding.
- **Passed on the small version:** 64 runs with seeds 0 and 1 on Flower, none failed and no station was skipped. RBCS-F with K = 10 and a floor of 0.10 in all 8 scenarios beside Experiment 1's 16 runs, F3AST with K = 5 and 0.05, and E3CS with K = 15 and 0.15, each in S0, S2, S4@0.1 and S4@0.7 beside a baseline with the same K. A separate script worked out all 64 rows of the three T-exp3 again from the run folders and got the same numbers.
- **What it does not show:** which method is better. Its numbers are marked as a trial, are kept outside the repository and choose nothing.
- **Still to do:** the full set on Yash's laptop, after Experiments 1 and 2 (list in `docs/plan/13-milestones-and-checkpoints.md`).
- **Assumed:** the four entries on Experiment 3 of 2026-12-30 in `docs/plan/15-assumptions-and-open-questions.md`.
- **Decided by:** recorded for Yash
- **Supporting runs:** `tests/test_reporting_exp3.py`, `tests/test_reporting_run_pairs.py`, `tests/test_experiments_exp3.py`

## 2026-12-31: No result without a completeness check (M6, issues #81 and #82)

- **Decision:** `ambagai results check <experiment>` says whether every planned run is there, whole, on today's data, with every station, and fit to be compared. `ambagai results collect <experiment>` gathers the runs into `results/<experiment>/runs.parquet`, one row per run. `ambagai results report` makes the check first.
- **One list of runs:** the check takes the runs from the plan of `ambagai exp` and judges a folder with the same function, so the two cannot disagree about what is finished. It follows Experiment 2 past the edge of its grid and counts the baseline runs of Experiment 1 in Experiment 3.
- **What stops a report:** damaged runs, and paired runs that did not have the same online times, station times, first model or station tiers. A run whose summary lacks a measure that the tables need counts as damaged, so `ambagai exp` does it again and no report stops halfway. With missing, incomplete or outdated runs a report stays a trial, as before, and now also says that the check did not pass.
- **What stops an experiment:** the same comparison of paired runs, before tau or the choice of Experiment 2 is written.
- **Small versions:** a set with other settings than the experiment's own passes as a small version only. The screen, the log and the table say so.
- **Why:** Ch3 3.5.5 has the results "examined for completeness and consistency before statistical analysis". Until now a report noticed missing runs, but it read only three files of each run, and only Experiment 3 compared what its pairs had met.
- **What does not change:** no run gets another id or another result, and a report on complete runs has the same tables to the byte.
- **Tried on:** the small versions with seeds 0 and 1, on Flower: Experiment 1 (16 runs), Experiment 2 (78 runs and the 10 that follow past the edge) and Experiment 3 with RBCS-F, K = 10 and a floor of 0.10 (32 runs, 16 of them from Experiment 1). All three **pass as a small version**, each in less than 15 seconds. The means in T-exp2 come out the same from the run table. In a copy with one run taken away, one cut off, one without a station, one from other data and one with another speed, each was named with its kind of fault.
- **Quicker tests:** tests about what comes after the runs do their small runs in the test's own process (`play` in `tests/small_plans.py`), because on Windows starting a process takes longer than such a run and the whole suite has a time limit there. Runs in processes of their own keep their tests in `tests/test_experiments_runner.py`, and Experiments 2 and 3 have one small plan each that starts them.
- **Assumed:** the four entries of 2026-12-31 in `docs/plan/15-assumptions-and-open-questions.md`.
- **Decided by:** recorded for Yash
- **Supporting runs:** `tests/test_completeness.py`, `tests/test_run_table.py`

## 2026-12-31: Experiment 3 tests two measures, not all five (M6)

- **Date:** 2026-12-31, before any full run of Experiment 3
- **Decision:** in Experiment 3, only the minimum participation rate and the overall balanced accuracy get a p value. Low-tier balanced accuracy, time to tau and mean round duration are reported with their mean difference and its 95% interval. This was the default since 2026-12-30 and is now settled.
- **Why not all five:** eight scenarios with five measures are 40 tests, and Holm multiplies the smallest p by the number of tests.

  ```
  smallest p of ten seeds = 2 / 2^10 = 2 / 1024 = 0.00195
  40 x 0.00195 = 0.078
  24 x 0.00195 = 0.047
  16 x 0.00195 = 0.031
  ```

  Ten seeds that all point the same way are 1 of 1,024 patterns, in either of two directions. That is the clearest result there can be. With 40 tests even that one ends at 0.078, above 0.05, so nothing could be significant. With the two measures it ends at 0.031.
- **Why these two:** Ch3 3.5 names them for the outperform rule, so they decide whether the mechanism outperforms the baseline. RQ5 also asks about station-level balanced accuracy and the cost in time to the threshold and round duration. The other three measures answer that part, with their differences and intervals.
- **Trial runs:** two-seed trials of Experiment 3 were there before this choice. The reason does not rest on them: it is the count of tests and the rule in Ch3 3.5.
- **Why not a separate correction for each measure:** Ch3 3.5.5 corrects "within each experiment".
- **Why not three, with low-tier balanced accuracy:** it was the other option. 24 tests end at 0.047, so there is almost no room: 12 of them need all ten seeds on one side before a test with one small exception can count. With 16 tests it is 4.
- **What does not change:** no training, no model, no choice of a configuration and no run id. The list is used after the runs (`stats.tested`). The text of the thesis stays as it is.
- **Decided by:** Yash (Dec 31: "Approved", with the wish to have the reason in `docs/`)
- **Written down in:** `docs/plan/10-evaluation-metrics-statistics.md`, "How many tests ten seeds can carry"; Q9 in `docs/plan/15-assumptions-and-open-questions.md`; `docs/thesis-additions/paired-tests.md`
- **Supporting runs:** none needed; `tests/test_stats_compare.py` has the families of 16 and 40 tests

## 2027-01-01: Evidence for checkpoint CP6 (M6, issue #115)

- **Date:** 2027-01-01
- **Result:** the last of the six points is passed in full, and the other five are **passed on the small version** (seeds 0 and 1). So M6 passes, by the rule of 2026-12-27 on small versions.

| Point | Result | What was seen |
|---|---|---|
| `ambagai results check` passes for Experiments 1 to 3 | **Passed on the small version** | 16 of 16, 88 of 88 and 32 of 32 runs are there and whole, all on Flower. Asked for all ten seeds, it says that the check did not pass, names the missing runs and ends with status 4 |
| The pilot runs are the cells of T-exp2 with K = 10 and a floor of 0.10 | **Passed on the small version** | 6 pilot runs, then 72, then 10: 88 in all, so none was done twice |
| T-exp2 with feasibility and the chosen configuration; the rule for the edge applied if needed | **Passed on the small version** | 24 of 44 configurations keep every station at 0.10 or more. The best one lay on the edge, so 5 were added and the choice was made again. The scores and the choice are those of the small version of December 30 |
| The baseline of Experiment 3 has the chosen K, and Experiment 1 counts again only with K = 10 | **Passed on the small version** | With K = 10, 16 of the 32 runs came from Experiment 1. With K = 5 none did, and the baseline was run anew. K was given by hand, because the choice of a trial may not be used |
| T-exp3 with the interval, both p values and the verdict; F-4, F-5 and F-6 | **Passed on the small version** | All are there, and the differences worked out separately from the run table agree. Every verdict is "cannot decide", which is right with two seeds. The upper half of F-6, the time to tau, stays open until Experiment 1 has its ten seeds |
| Holm and Wilcoxon tested against statsmodels and SciPy | **Passed** | `tests/test_stats_holm.py` and `tests/test_stats_wilcoxon.py`. The 201 tests of this part pass |

- **Checked by:** a separate check from a new clone at 6803a591352d30aa641f8bcc84bb5c5e5ef7aafa, with the packages of `uv.lock` and a new data build. Main at fe84d581560328d0d2c54dd4df8c0de7cce67d81 has the same files.
- **The runs:** 124 small runs, all finished at the first try. No training failed and no station was skipped. No table or record names a station.
- **Shown to Yash:** the trial tables and figures, on January 1, 2027: T-exp1, T-exp2-best, T-exp3-verdict, F-4 and F-5.
- **What it does not show:** which mechanism is best, or whether it outperforms the baseline. The numbers of two seeds are no results. They choose nothing and are not in the repository.
- **Still owed:** the full runs of Experiments 1, 2 and 3 on Yash's laptop (list in `docs/plan/13-milestones-and-checkpoints.md`). They hold no milestone up before CP9. Since 2027-01-02 CP9 does not wait for them either: the full runs come after all milestones ([entry](#2027-01-02-the-full-runs-come-after-all-milestones)). #97, #92, #98 and #99 stay open until they are in.
- **Also met:** #103, the figures F-1 to F-6 as PNG and PDF in the shared style.
- **Moved to M8:** #87, the robustness table, and the rest of #102, the table T-sens. Both need the sensitivity runs.
- **Decided by:** recorded for Yash, who asked to finish M6 (Dec 31) and that full runs block no milestone
- **Supporting runs:** the commands of `docs/run-experiments.md` with `exp.seeds=[0,1]`

## 2027-01-02: All results of Experiments 1 to 3 come from one command (M7, issue #119)

- **Decision:** `ambagai results all` makes every table and figure of Experiments 1 to 3 again from the run folders, with `results/tau.json` and `results/exp2_choice.json` in between. It trains nothing.
- **Order:** Experiment 1, 2, 3. Experiment 3 reads tau and the choice that were written just before it.
- **Nothing is worked out twice:** tau and the choice come from the code that ends `ambagai exp`, the tables from `ambagai results report`. A test compares the bytes.
- **When runs are missing:** the other experiments are still made. The command names the one that lacks runs, the question it leaves open and the command that goes on, and ends with exit status 5. Results of that experiment from before are not touched (a trial is written over), because in a new clone they can be the results of Yash's laptop.
- **Small versions:** the same `--set` values go to all three experiments, and everything lands in the folders `trial`.
- **Not in it:** the tuning and the pilot. Their tables were made before any question was asked, and `ambagai exp tuning` and `ambagai exp pilot` write them from their own finished runs. The tables about the data and the reports of the validation checks are not in it either: they answer other questions and have their own commands.
- **Decided by:** recorded for Yash (Dec 31: "start working with M7")
- **Supporting runs:** `tests/test_study_remake.py`

## 2027-01-02: What makes a checkout clean (M7, issue #119)

- **Decision:** a run is recorded as made with uncommitted changes (`dirty` in `provenance.json`) only when a file that a run could use is changed or new. The folders `docs`, `notebooks`, `presentation`, `results` and `thesis` no longer count.
- **Why:** Experiment 1 ends by writing `results/tau.json` and its tables. With the earlier rule every run of Experiments 2 and 3 after that would have been recorded as made with changed code, although the code was the one of the commit. The record could then not show what M7 asks for, a clean checkout.
- **Also new:** `ambagai exp` warns before the first run when a file that counts is in no commit, because after the runs it is too late.
- **What does not change:** no run gets another id or another result, and finished runs still count.
- **Assumed:** that no run reads those five folders. None does today; a part that would read one has to take it off the list in `logging/provenance.py`.
- **Decided by:** recorded for Yash
- **Supporting runs:** `tests/test_logging_provenance.py`, `tests/test_experiments_plan_events.py`

## 2027-01-02: Results are checked against their runs (M7, issue #119)

- **Decision:** `ambagai results verify` makes every result of Experiments 1 to 3 again in a folder that is thrown away and compares it with `results/`, value by value. It names each difference with its file, row and column and ends with exit status 6, which no other command has.
- **A second count:** the main numbers are also averaged straight from `summary.json`, without the code that makes the tables. A table that is made again repeats a mistake of that code, and this would show it.
- **Clean checkout and frozen settings:** the same command reads what the runs recorded. A run with uncommitted changes, a run without a commit, settings that are in no commit, or a value in `configs/` that is not the one recorded here for the tuning or the pilot end it with exit status 4.
- **Runs from different code do not pass:** when a file that can change a run differs between the commits of the runs, the command ends with exit status 4 as well, and names the versions, their experiments and the files. M7 asks for one clean checkout, and two programs are not one. A single run with an uncommitted change fails the check, so a hundred runs of another version may not pass it. The full sets take days, and a `git pull` in between is easily done.
- **The numbers are judged apart from that:** the command still says when every number matches its runs, because nothing is wrong with the tables then. What is open is whether the experiments can stand beside each other. `docs/run-experiments.md` says how to avoid it and how it is settled, without repeating a run first.
- **Several commits with the same code are only said:** results or documents can be committed between two experiments.
- **Kept small:** intervals, p values and verdicts are not counted a second time here. They are tested against SciPy and statsmodels.
- **Assumed:** the entries of 2027-01-02 in `docs/plan/15-assumptions-and-open-questions.md`.
- **Decided by:** recorded for Yash
- **Supporting runs:** `tests/test_study_verify.py`, `tests/test_study_compare.py`, `tests/test_study_origin.py`

## 2027-01-02: Evidence for checkpoint CP7 (M7, issue #116)

- **Date:** 2027-01-02
- **Result:** both points are **passed on the small version** (seeds 0 and 1). So M7 passes, by the rule of 2026-12-27 on small versions.

| Point | Result | What was seen |
|---|---|---|
| All result tables are made again from run folders with one command | **Passed on the small version** | `ambagai results all` made them from 16, 88 and 32 runs in 43 seconds and trained nothing. All tables and figures are the same to the byte as those of CP6; in the 18 record files only the commit differs |
| The numbers in `results/` match the run folders' summaries | **Passed on the small version** | `ambagai results verify` compared 55 files with 9,476 values and worked 392 numbers out once more from the summaries. All are the same |

- **Checked by:** a separate check from a new clone at 112525ea245c32c1cf9a21fb0ce17f595d832c9a, with the packages of `uv.lock` and a new data build. The runs are the small ones of CP6, from 6803a591352d30aa641f8bcc84bb5c5e5ef7aafa.
- **Also tried:** the way of the full sets, with two seeds as the committed settings. tau, the choice and 56 files came out, none of them a trial, and all numbers matched. Values, rows, pictures, tau and the choice were changed on purpose, and each change was named. Runs were taken away and damaged, and the commands were stopped in the middle; nothing wrong was called passed.
- **Changed after the check:** runs from different versions of the code no longer pass (the entry above). The check had found that they did.
- **Shown to Yash:** the trial tables and figures, on January 1, 2027. Those made here are identical to them.
- **What it does not show:** any result. The numbers of two seeds choose nothing and are not in the repository.
- **Still owed:** the rerun itself, which is the full sets of Experiments 1, 2 and 3 on Yash's laptop (list in `docs/plan/13-milestones-and-checkpoints.md`). They hold no milestone up before CP9. Since 2027-01-02 CP9 does not wait for them either: the full runs come after all milestones ([entry](#2027-01-02-the-full-runs-come-after-all-milestones)). #119 stays open until they are in, with #97, #92, #98 and #99.
- **Decided by:** recorded for Yash, who asked to start M7 (Dec 31) and that full runs block no milestone
- **Supporting runs:** the commands of `docs/run-experiments.md`, "All three experiments, one after the other", with `exp.seeds=[0,1]`

## 2027-01-02: When a finding counts as robust, settled before the sensitivity runs (M8, issue #87)

- **Decision:** a finding is one measure in one scenario. It is robust when the sign of "adapted mechanism minus baseline" in the main run is the sign in all seven variants (Ch3 3.5.5). The outperform verdict of each scenario is held against the variants in the same way.
- **What Ch3 leaves open, and what is used:** a zero in the main run is no direction; a zero in a variant makes a finding not robust without being a flip; every sign counts, however small the difference; a variant without all its runs, and a verdict that cannot be decided, leave the answer open; the time to tau has the sign of the seeds that reached it, however few. The reasons are in `docs/plan/15-assumptions-and-open-questions.md`, entries of 2027-01-02.
- **Why before the runs:** a rule chosen with the numbers at hand could be the one that makes the most findings robust.
- **What "robust" does not say:** it is about the direction only, as in Ch3. Noise with the same sign in all eight sets of runs is robust as well, and because they share their seeds that is not rare: about half of the cases with a correlation of 0.8 and no true difference at all (`docs/plan/10-evaluation-metrics-statistics.md`). The discussion has to read a robust finding together with its intervals.
- **No new tests:** significance is not part of the rule. Each variant has the 16 tests of Experiment 3, corrected together, and the other three measures have their difference and interval only.
- **One way to a number:** the main run and the variants go through the same comparison (`reporting/exp3_compared.py`), which was inside Experiment 3's report before. The tables of Experiment 3 did not change.
- **Decided by:** recorded for Yash, who asked to continue the milestones within the implementation plan (Jan 2)
- **Supporting runs:** `tests/test_stats_robustness.py`, `tests/test_reporting_exp3.py`

## 2027-01-02: Each sensitivity variant is an experiment of its own (M8, issues #100 and #154)

- **Decision:** the seven variants of Ch3 3.5.5 and of the decision of 2026-12-26 on noise are `ambagai exp sensitivity_surge13`, `_surge20`, `_random_tiers`, `_deadline_short`, `_deadline_long`, `_round_noise_low` and `_round_noise_high`. Each is Experiment 3 with one thing changed: the same code, mechanism, K, floor, scenarios, seeds, checks and tables. They take the setup from `results/exp2_choice.json`, or from values given by hand, as Experiment 3 does.
- **Runs:** 7 x 8 scenarios x 2 approaches x 10 seeds = 1,120. When Experiment 2 picks another K than 10, the two surge variants need 10 more each for their threshold, 1,140 in all.
- **Labels (surge13, surge20):** the data is labelled again in a build beside the main one, with its own features and class weights. tau comes from the baseline under S0 with the same labels at K = 10, and is worked out from the runs each time (Q16).
- **Tiers (random_tiers):** drawn again for every seed. The report had refused tiers that differ between seeds, because three of its figures and one table need fixed ones. It still does for Experiments 1 and 3.
- **Late stations (both noise variants):** a table of their own, T-late, says how often selected stations were late, offline or in time. A noise run also keeps the time of every station in every round, and the check of the pairs compares those now.
- **Together with the rest:** `results all` and `results verify` ask for the variants once one of them has a run, and then for all seven.
- **What does not change:** the ids, settings and results of Experiments 1 to 3. The names and config hashes of the 1,124 runs that the tuning, the pilot and the three experiments plan were compared before and after, for two choices of mechanism, K and floor, and are the same.
- **Still open in M8 then:** the table over all variants, T-sens (issue #87, in the next entry), and the full sets.
- **Assumed:** the entries of 2027-01-02 on sensitivity in `docs/plan/15-assumptions-and-open-questions.md`.
- **Decided by:** recorded for Yash, who asked to continue the milestones within the implementation plan (Jan 2)
- **Supporting runs:** `tests/test_experiments_sensitivity.py`, `tests/test_reporting_sensitivity.py`

## 2027-01-02: The robustness table shows what it lacks (M8, issues #87 and #102)

- **Decision:** `ambagai results all` makes T-sens as its last step, from the comparison that Experiment 3 and each variant already have. Nothing is trained or tested again. `ambagai results verify` compares it with the runs, and works out the differences, their signs and the answer once more straight from `summary.json`.
- **Not in the plan, which asks for one table:** two small ones beside it. T-sens-verdict has the outperform verdicts, because they belong to a scenario and not to a measure. T-sens-flips is the list for the discussion that CP8 asks for. Each cell of T-sens has the interval, and not only the sign and the significance, because the sign alone says nothing about luck.
- **A variant with more than its one change is not compared.** The settings that the runs wrote down are held against those of the main run. Otherwise a flip could come from something nobody meant to change. Other data is allowed only in the two surge variants, whose labels are others.
- **Missing numbers:** a variant without all its runs keeps its column, which says why. The title then says "NOT COMPLETE", no finding counts as robust, and every file is a trial.
- **When the mean and the test disagree:** the Wilcoxon test looks at ranks, so one seed that is far off can turn the mean the other way. The direction stays that of the mean, as in the rule, and the cell says "significant the other way, by ranks".
- **Agreement that comes by itself is named.** The small runs showed that both deadline variants train exactly the models of the main run, because the server waits for every station it can reach. Other labels change no participation and no round duration. T-sens says for every finding which variants have the same numbers, and that these say nothing about robustness. The seven variants and the rule of Ch3 3.5.5 stay as they are.
- **No command of its own:** the table needs all eight sets of runs, and `results all` is the command that has them.
- **Assumed:** the entries of 2027-01-02 on the robustness table in `docs/plan/15-assumptions-and-open-questions.md`.
- **Decided by:** recorded for Yash, who asked to continue the milestones within the implementation plan (Jan 2)
- **Supporting runs:** `tests/test_reporting_robustness.py`, `tests/test_study_robustness.py`

## 2027-01-02: Evidence for checkpoint CP8 (M8, issue #117)

- **Date:** 2027-01-02
- **Result:** both parts are **passed on the small version** (seeds 0 and 1, RBCS-F with K = 10 and a floor of 0.10 given by hand). So M8 passes, by the rule of 2026-12-27 on small versions.

| Point | Result | What was seen |
|---|---|---|
| Robustness table T-sens | **Passed on the small version** | `ambagai results all` made it from the run folders in 60 seconds and trained nothing. All eight columns have numbers, apart from the time to tau (below): Experiment 3 and the seven variants, each in 8 scenarios and 5 measures |
| Any finding whose direction flips is listed for the discussion chapter | **Passed on the small version** | The signs in T-sens were compared once more, apart from the project's code. Every change of sign between the main run and a variant has its row in T-sens-flips, and no row is there without one |

- **The runs:** 344, made from a new clone at 493c1e7a63dbbadc0d6f16727508375f34b8c2b6 with the packages of `uv.lock` and a new data build: 16 for Experiment 1, 88 for Experiment 2, 16 more for Experiment 3, and 32 for each variant. All 32 commands ended with 0.
- **The numbers match the runs:** `ambagai results verify` compared 154 files with 42,567 values and worked 2,392 numbers out once more from the summaries. All are the same, and the 344 runs come from one clean checkout with the frozen settings.
- **Checked by:** a separate check of this same set, in a new clone with a new data build. It worked out all 2,000 cells of T-sens from the run folders with its own code, and they are the same. It found the same changes of sign as T-sens-flips, none missing and none too many. `ambagai results all` once more gave every table, figure and record file the same to the byte.
- **What it does not show:** any result. Every table is marked as a trial, and no number of it is quoted here as a finding.
  - **No verdict.** With two seeds no test can be significant, so each verdict is "cannot decide", and whether it stays the same is "cannot tell" in all 8 scenarios.
  - **No answer on the time to tau.** tau needs all ten seeds of Experiment 1, so it is open in the main run and in five variants. Only surge13 and surge20 have one, because they make their own.
  - **"Robust" is the direction only.** It says that the sign is the same in all eight columns, however small the difference, and nothing on its size or significance.
  - **Not every variant can disagree.** Only three of the seven can turn the lowest participation rate (random tiers and the two levels of noise), and five the balanced accuracy (those three and the two surge thresholds). This is so with ten seeds too ([chapter 11](plan/11-experiments.md#which-variant-can-disagree)).
- **Shown to Yash:** the three tables of this set, on January 2, 2027, marked as a trial.
- **Changed after the runs:** documents only. The laptop guide had the last lines of `results all` in the wrong order, and it did not say which files look changed afterwards and when they may be put back, how all seven are tried in small, and what stays open then.
- **Still owed:** the full sets of the seven variants (#100, #154), after those of Experiments 1 to 3. They come when all milestones are done (Yash, January 2, 2027), and no milestone waits for them.
- **Decided by:** recorded for Yash, who asked to continue the milestones within the implementation plan (Jan 2)
- **Supporting runs:** the commands of `docs/run-experiments.md`, "The sensitivity runs", with `exp.seeds=[0,1]`

## 2027-01-02: The full runs come after all milestones

- **Decision:** the official full runs start when all milestones are done. No full run exists yet. The final freeze, which is the last numbers, their archive and the tag `v1.0-results`, comes after them as the last step of the plan.
- **What changes:** CP9 passes on the small version, like CP4 to CP8. Until now it was assumed to wait for the full runs. M10 still starts after CP9.
- **What does not change:** the numbers of a small version are no results. The list of full runs still owed stays in `docs/plan/13-milestones-and-checkpoints.md`, and issues whose own text asks for full results stay open until they are in.
- **Why one pull is enough:** nothing is run before the last milestone, so all full runs come from the same finished code. The laptop guide says to pull once then, and not again until all of them are checked.
- **Assumed:** the Python package of M11 (#204) waits for stable thesis results, and that now means after the final freeze. It is the one task that may come after the full runs, and CP11 does not wait for it.
- **Decided by:** Yash (Jan 2: "I do not have any runs and I don't plan on making any official full runs until all milestones are done")
- **Supporting runs:** none (planning only)

## 2027-01-02: Questions answered during implementation (M9, issue #107)

- **Decision:** the questions of `docs/plan/15-assumptions-and-open-questions.md` that have an answer are gathered here and are no longer listed as open there. Nothing was decided anew.

| Question | Answer | When and by whom | Entry |
|---|---|---|---|
| Q7. The medians of training time and bandwidth | A typical station trains as long as it uploads. The time per sample is 1.0 and the bandwidth 87.2 | Dec 26, Yash ("I agree"); the value followed from the tuning on Dec 27 | [2026-12-26](#2026-12-26-training-and-upload-take-equal-time-at-a-typical-station-q7) |
| Q9. Which measures of Experiment 3 are tested | The two of the outperform rule, lowest participation and overall balanced accuracy, in one Holm family per experiment | Dec 31, Yash ("Approved") | [2026-12-31](#2026-12-31-experiment-3-tests-two-measures-not-all-five-m6) |
| Q12. The mechanism for Experiments 2 and 3 | Experiment 2 runs all three, and a written rule picks the best configuration for Experiment 3 | Dec 29, Yash ("Yes I can accept that") | [2026-12-29](#2026-12-29-experiment-2-runs-all-three-mechanisms-and-its-best-one-goes-into-experiment-3-m5-issue-114) |
| Q13. The software | PyTorch with Flower as the default engine. The native engine stays and gives the same results | Dec 25 and 26, Yash ("Keep Flower"), and Dec 27 ("Default flower") | [2026-12-25](#2026-12-25-flower-is-the-default-fl-engine-with-native-and-nvidia-flare-as-switches), [2026-12-27](#2026-12-27-all-experiments-run-on-flower) |
| Q14. The five medicine groups | They are right as they stand, and "Clonidine 150mg" is 150 mcg | Dec 26, Yash ("Yes, they're right") | [2026-12-26](#2026-12-26-medicine-groups-confirmed-clonidine-150-mg-is-150-mcg) |
| Q15. Two details of F3AST | The rate counts selections, in Chapter 3 and in the paper alike. Neither has a limit on the weights, so none is built | Dec 28, from the paper (Ribero et al., 2023, Eq 5, page 5); not a choice of Yash's | [2026-12-28](#2026-12-28-f3ast-and-the-participation-floor-are-built-as-chapter-3-writes-them) |
| Q17. Three or two test months in Table 3.5 | Two. The thesis now says "a two-month test window (November and December 2025)", as the code does | Seen in the thesis document on Jan 2 | this one |
| Q18. Stations slower than the deadline | They still return, and the round time is capped at the deadline | Dec 26, Yash ("I agree") | [2026-12-26](#2026-12-26-reachable-stations-slower-than-the-deadline-still-return-q18) |
| Q19. Noise between rounds | The main runs stay without it. Two sensitivity runs have it, at 0.2 and 0.5 | Dec 26, Yash ("Yes, build it" and "Yes, use both") | [2026-12-26](#2026-12-26-an-extra-sensitivity-run-with-real-world-noise) |

- **For the results chapter:** Chapter 3 lists six software options. Q13 settles which one is used, and the comparison of the six is not written yet.
- **Still open:** Q5 (E3CS and the floor), Q10, Q11, Q16 and some smaller ones. They keep their defaults, and the list is in chapter 15.
- **The answers of December 20 and 25** (labels, history, zero months, feasibility in every seed) were given before the implementation and stay at the top of chapter 15.
- **Decided by:** the people in the table; gathered for T-DOC-03
- **Supporting runs:** none

## 2027-01-02: A page on the computer science contribution

- **Decision:** `docs/thesis-additions/cs-contribution.md` explains what the thesis contributes, how the participation floor works, and what of it is ours and what is published.
- **Why it is here although the plan does not have it:** Yash asked for it (Jan 2): "that is our CS contribution right? Kindly document it properly thanks".
- **What comes first:** the claim of Chapter 1, adapting a mechanism and testing it on real records. The floor supports it. The overlap with RBCS-F has a part of its own, because Yash saw it too (Jan 2: "So our contribution is close or overlaps with rbcs f").
- **How far the claim goes:** "among the mechanisms reviewed in this study". RBCS-F and E3CS have minimums of their own, so the floor is not called the first fairness rule.
- **What weakens the claim is on the page:** with a smaller V, RBCS-F comes close to the floor by itself. It was simulated without training (S2, seeds 0 to 39, `scripts/compare_participation.py`), and no setting of any experiment changes because of it.
- **Trial numbers:** the page has a few from the small version of Experiment 2, marked as a trial. The full runs replace them.
- **What does not change:** the thesis text, the code and every run.
- **Decided by:** Yash asked for the page; its wording is for Yash to check
- **Supporting runs:** the small version of Experiment 2 (the entry of 2027-01-01 on CP6)

## 2027-01-02: Every result leads back to its runs (M9, issue #104)

- **Decision:** `results/README.md` says for every table and figure which research question and objective it belongs to, which measure of Chapter 3 it shows, and which runs, settings and command are behind it. `ambagai results trace` reads that page and follows every output back to its runs, and `ambagai results archive` keeps the summaries of those runs.
- **Not in the plan, which asks for the page and the archive:** the command that checks. CP9 says that every number traces to a `.meta.json` and run IDs, and by hand that would be a few hundred numbers. With `--chapter` it also reads a text and names the places that have each of its numbers. It does not replace reading: nearly every number with up to three decimals is in some table, so a typing mistake is rarely noticed.
- **What is public:** the list of runs with their hashes. The archives stay beside the dataset, because a summary has one value for each station. A test looks for every station id in both.
- **An archive never gets smaller by accident:** on a computer without all the runs, the archive and the list from before stay as they are. A run that two experiments have is kept for both.
- **Checks 2 and 4 now have a `.meta.json`** with their seed and the hash of their settings. They draw their own numbers and have no runs, and nothing said so before.
- **What does not change:** run ids, settings, training, timing and every number in a table.
- **No results chapter exists yet**, so `--chapter` could only be tried on a made-up text.
- **Assumed:** the entries of 2027-01-02 on the archive and the trace in `docs/plan/15-assumptions-and-open-questions.md`.
- **Decided by:** recorded for Yash, who asked to go on with M9 within the implementation plan (Jan 2)
- **Supporting runs:** `tests/test_trace_archive.py`, `tests/test_trace_check.py`, `tests/test_trace_guide.py`, `tests/test_trace_chapter.py`

## 2027-01-02: A changed number is noticed in every table (M9, issue #118)

- **Decision:** every `.meta.json` now has the hash of each file it belongs to, and `ambagai results trace` compares them. The check of the guide had changed a number in T-tune, and neither `trace` nor `verify` noticed it.
- **What it covers:** every table and figure, the data tables, and the reports of the four checks. For Experiments 1 to 3 and the sensitivity runs `verify` still works the numbers out again from the runs, which is stronger.
- **What it does not cover:** somebody who changes a file and its hash together, and the two files that later experiments read, `tau.json` and `exp2_choice.json`. Those have no `.meta.json`, and `ambagai results verify` compares them with the runs.
- **Files from before** are refused, without a word against their numbers. One line counts them and names the commands that make them again.
- **T-tune and T-pilot** were written again from their 334 runs for this. Every number in them is the same, and only their `.meta.json` changed.
- **With it:** the summary in a run folder is held against the public list, a folder with another run of the same name is mentioned, and `--chapter` can be held against one table with `--table`.
- **Assumed:** the entry of 2027-01-02 on changed numbers in `docs/plan/15-assumptions-and-open-questions.md`.
- **Decided by:** recorded for Yash, who asked to go on with M9 within the implementation plan (Jan 2)
- **Supporting runs:** `tests/test_trace_outputs.py`, `tests/test_trace_check.py`

## 2027-01-02: Tables in the look of the thesis, on one page (M9, issue #120)

- **Decision:** `ambagai results export` writes one HTML page with every table and figure, in the order of the research questions and in the look of the thesis document. Tables are copied from there by hand, and figures come from their PDF or PNG, which have had their style since M4.
- **Why a page:** the thesis is a Google Doc. A table copied from a browser keeps its lines and its font there, and in Word. It needs no new package.
- **What it leaves alone:** the numbers, their rounding and the thesis document itself.
- **The last steps of the plan** are in `docs/run-experiments.md`, "The last step: freeze the results". They wait for the full runs, and so does the tag `v1.0-results`.
- **Assumed:** the entry of 2027-01-02 on the export in `docs/plan/15-assumptions-and-open-questions.md`.
- **Decided by:** recorded for Yash, who asked to go on with M9 within the implementation plan (Jan 2)
- **Supporting runs:** `tests/test_export_page.py`

## 2027-01-02: Evidence for checkpoint CP9 (M9, issue #118)

- **Date:** 2027-01-02
- **Result:** **passed on the small version**. That small versions count, and that the full runs come after all milestones, is Yash's decision ([entry](#2027-01-02-the-full-runs-come-after-all-milestones)).
- **Our own assumption, and not Yash's decision:** CP9 passes while there is no results chapter. The chapter needs the final numbers, and those come after all milestones, so waiting for it would hold up M10. What can be checked before is checked: everything that the chapter can quote from. `ASSUMPTION` in [chapter 15](plan/15-assumptions-and-open-questions.md).

| Point | Result | What was seen |
|---|---|---|
| Every number in the results chapter traces to a `.meta.json` and run IDs | **Passed on the small version**, for everything the chapter can quote from. The chapter itself does not exist yet | `ambagai results trace --trial` looked at all 61 tables, figures, reports and handed-on files that `results/README.md` names. Each has its `.meta.json`, apart from `exp2_choice.json`, which names its runs itself, and all 694 runs they name were found. It ends with "passed as a small version only". Only tau is left open, because it needs all ten seeds |

- **The set:** the 344 runs of CP8 (made at 493c1e7), in a new clone at eb95811b02f92029b7973d267f556ce7667e2a7b with a new data build (48 checks passed). The data tables, the four checks and every table and figure of the experiments were made there. The tuning and the pilot, 334 runs, are known from their public lists.
- **The 694 runs** were counted with the code of 6f04e4148f17816bc0a3183f677ee2fd1357fc26. At eb95811 the same outputs pass, but the trace says 782, because it counted the 88 runs of Experiment 2 twice: the file with its choice doesn't give their model hashes. 694 are 342 of CP8, because Experiments 2 and 3 share two, 334 of the tuning and the pilot, ten of check 1, and eight of check 3, whose other two are also in Experiment 2. The separate check of the pull request before this one counted 677, because it gave checks 1 and 3 one seed in place of ten.
- **The numbers match the runs:** `ambagai results verify` compared 154 files with 42,567 values and worked out 2,392 numbers once more from the run folders. All are the same.
- **It also holds without the run folders:** after `ambagai results archive`, once with `--trial` and once without, because checks 1 and 3 had all their seeds, a copy with only the lists passed too, all 694 runs from the lists.
- **A wrong number is noticed:** one digit was changed in each of the 52 CSV files of that copy, and the trace named all 52.
- **There is no results chapter yet, so its own numbers could not be traced.** #118 stays open for that. The command was tried on a made-up text instead. In four sentences with nine numbers of T-exp3, one had two digits swapped. With `--table exp3/tables/T-exp3` the eight right ones were found and the wrong one was named. Against all tables at once the wrong one was found somewhere by chance. So a section is held against its own tables, and a person compares each place with its sentence.
- **What it does not show:** any result. Every table of an experiment is marked as a trial.
- **Shown to Yash:** the page with all 42 tables and 9 figures of this set, on January 2, 2027, marked as a trial, to look at its form and not at its numbers. There is no answer on the look yet.
- **Still owed:** the final freeze, as the last step of the plan: the full runs, the final tables, the archive, the trace of the real chapter, and the tag `v1.0-results` ([steps](run-experiments.md#the-last-step-freeze-the-results)). #118 and #120 stay open until then.
- **Decided by:** recorded for Yash, who asked to go on with M9 within the implementation plan (Jan 2)
- **Supporting runs:** `tests/test_trace_check.py`, `tests/test_trace_chapter.py`
