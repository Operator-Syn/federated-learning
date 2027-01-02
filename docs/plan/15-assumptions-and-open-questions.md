# 15. Assumptions and Open Questions

## Settled (Yash's answers on Dec 20, written into Ch1 and Ch3 on Dec 25)

| Question | Answer (his words) | What the plan does |
|---|---|---|
| Q1. Which series sets the demand label: registered patients or allocation? | "both because there is relation on it based on the dataset" | `labels.series` supports `registered` and `allocation`; registered and allocation features are always both model inputs. Ch3 3.3.2 and Table 3.3 now make registered the default label series with allocation as a switch; Ch1 Key Definitions and Appendix A were brought in line on Dec 25. |
| Q2. How much history before a month gets a label? | "Six months" | `labels.min_positive_history = 6`; now in Ch3 Eq 3.4 (no label if N_P < 6). |
| Q3. Does a month with a current value of 0 get a label? | "Not supplied flag" | Such a month is not supplied: no label, not a target (`labels.zero_current = exclude`); `not_supplied_lag1..3` flags carry the information into later targets' inputs. |
| Q4. Stations slower than the deadline? | "Keep it as is" | Fixed speeds for the whole run, no per-round jitter; `n_stations_d_gt_D` reported for every seed. This holds for all main runs; only the two noise sensitivity runs of Dec 26 change speeds between rounds. In the main runs those stations still return (Q18). |
| Q5. Feasibility over seeds? | "Every seed" | A configuration is feasible only when every station reaches the participation target u(s) >= 0.10 in every one of the 10 seeds. Not yet written in Ch3 3.5, so the plan marks it `ASSUMPTION`. |

Label shares under the new default (registered, six months, zero months excluded): train 8,009 targets,
validation 2,058, test 2,066; training below usual 1.5%, usual 84.8%, surge 13.7%. The same rules on
allocation give 8,013 / 2,094 / 2,068 and 1.1% / 90.0% / 8.8%. Ch1 1.4 now quotes about 14% surge and about
1% below usual (data-check/scripts/ch1_class_shares.py).

Also settled by the Dec 25 chapter changes:

- **Experiments map to objectives:** SO4 is split into (a) Experiment 1 for RQ3, (b) Experiment 2 for RQ4,
  (c) Experiment 3 for RQ5.
- **Names:** rho is the participation floor; 0.10 is the participation target (config `exp2.participation_target`).
- **Round duration:** Ch3 3.5.4, Eq 3.20, RD(t) = min(D, slowest selected station), unreachable counts as D.
- **Outperform (RQ5):** minimum participation significantly higher and overall BA not significantly lower,
  by Wilcoxon with Holm. This also settles the core of the old Q9 (which tests decide RQ5).

## Open questions for Yash

Each open question has a default so the code can run now. The default is in `04-config-reference.md`.

**Q5. E3CS and the floor.** E3CS does not see availability as published (failed clients are replaced by the
global model). Eq 3.12 and Ch3 3.4.5 define floor stations among checked-in stations under every
mechanism, so the default (fixed Dec 25 after the plan review) is: the floor picks only behind stations
that checked in, and E3CS's own rule fills the remaining places from all 47. Still open: should E3CS's own
rule also see check-ins in this design? Only matters if E3CS is the mechanism used.

**Q7. Timing reference values.** Ch3 3.4.9 leaves the medians of time per sample and bandwidth as
"[values to be set]". Default: 1.0 each in arbitrary units, model size = parameters x 4 bytes. Only ratios
matter, but the split between training time and upload time depends on these values.
Measured Dec 26 with the timing code, the real training-row counts, E = 2 and an MLP of about 7,600
parameters (30,220 bytes), averaged over 1,000 test seeds. "Typical station" has 191 training rows and both
medians; time per sample stays 1.0 in every option.

| Option | `timing.median_bandwidth` | Based on | Training / upload, typical station | D | D / middle station's time | Stations with d(s) > D (D x0.5) |
|---|---|---|---|---|---|---|
| 1. Plan default | 1 | Ch3 3.4.9: only ratios matter, medians are reference values | 1% / 99% | 114,600 | 3.8 | 0.6 (9.9) |
| 2. Equal halves | 80 | Ch3 3.4.9: stations differ in both their computers and their connections | 50% / 50% | 2,290 | 2.9 | 0.3 (12.7) |
| 3. Example from FLASH | 190 | Yang et al. (2024), Section 5.2, p. 491, as an example within its range (see below) | 71% / 29% | 1,660 | 3.1 | 0.6 (11.4) |

Under option 1 a station's number of training rows and E barely affect its time, so tuning E or the sizes of
the stations cannot show up in round duration. D is in arbitrary units and must not be compared across
options; its ratio to the middle station's time can be.

Where option 3 comes from: Yang et al. (2024, p. 491) report that most devices download and upload in under
30 seconds and train for 1 to 5 minutes with 5 epochs. One epoch is then 12 to 60 seconds, and two epochs are
24 to 120 seconds. Against 30 seconds of transfer, training is between 24 / (24 + 30) = 44% and
120 / (120 + 30) = 80% of the time. The 71% in the table is one point in that range (3 minutes for 5 epochs,
so 72 / (72 + 30)), not a figure from the paper. The devices are phones, their model is much larger, and the
30 seconds is an upper limit that includes the download, while Eq 3.15 counts only the upload. It is an example
of a proportion, not evidence about health stations.

The shares also depend on the model size and E. Training share of a typical station at E = 2:

| Hidden layers | Parameters | Bandwidth 1 | Bandwidth 80 | Bandwidth 190 |
|---|---|---|---|---|
| 32/16 | 3,267 | 3% | 70% | 85% |
| 64/32 (default) | 7,555 | 1% | 50% | 71% |
| 128/64 | 19,203 | 0% | 28% | 49% |

Answered Dec 26, 2026 (Yash): option 2, an equal split of training and upload for a typical station. The time
per sample stays 1.0, and the bandwidth median is set once M4 has picked the model and E, because both move the
split:

```
timing.median_bandwidth = B / (n x E x u)
```

Upload takes B / b and training takes n x E x u, so the two are equal when b = B / (n x E x u). Here n is the
training rows of a typical station (the median, 191) and u is 1.0. With the default model and E = 2 that is
30,220 / (191 x 2 x 1) = 30,220 / 382 = 79, the 80 in the table. The code keeps 1.0 until then, so round times
from runs made before that step follow option 1. The step is T-EXP-02b in `14-todos.md`. It changes round times
only: with Q18 as answered, it changes no update, participation rate or accuracy, so the tuning runs stay valid.
Done on Dec 27, 2026: the tuning chose 8,323 parameters and E = 2, so b = 33,292 / 382 = 87.2.

**Q9. Holm family and extra tested metrics.** The outperform rule fixes two tests per scenario (minimum
participation, overall BA). Do station-level BA (low-tier mean), time to threshold and round duration also go
through Wilcoxon in the same Holm family? Default: yes, one family per experiment.
Changed on Dec 30, 2026: with ten seeds, five metrics in eight scenarios are 40 tests in one family, and then no result can
be significant (chapter 10, "How many tests ten seeds can carry"). The one family is not open: Ch3 3.5.5 corrects "within
each experiment". What 3.5.5 leaves open is which metrics are tested.
Answered Dec 31, 2026 (Yash: "Approved"), before the full runs of Experiment 3: only the two metrics of the outperform rule
(Ch3 3.5) are tested, minimum participation and overall BA. Low-tier mean BA, time to threshold and round duration have their
difference and interval. Why not all five is in chapter 10, in the same part, and in `docs/thesis-additions/paired-tests.md`.

**Q10. Experiment 1 comparisons.** Default: each intermittent scenario against S0 for the baseline, paired by seed.

**Q11. Tuning details.** Hidden-layer grid (default 32/16, 64/32, 128/64 for the MLP, one layer of 16, 32 or 64 units
for the LSTM) and number of tuning seeds (default 3).

**Q12. Mechanism for initial results.** No mechanism is locked in. Default: F3AST for the first Exp 2 and
Exp 3, since Ch3 writes out its equations; RBCS-F and E3CS added in M5. Alternative: run Exp 2 for all three
and let the results chapter justify the choice.
Answered Dec 29, 2026 (Yash: "Yes I can accept that"): Experiment 2 runs all three, and the best configuration goes into
Experiment 3. The rule was written down on Dec 30, before Experiment 2 started (chapter 11, "How the configuration is chosen").

**Q13. Software.** Default: native PyTorch engine first, Flower adapter second with an equivalence test.
Project notes from Dec 14 recorded Flower plus PyTorch; Ch3 now lists six options.
Answered Dec 25 and 26, 2026 (Yash): Flower is the default ("Keep Flower"), and it is built. The native engine
stays selectable and gives the same results. The comparison of the options for the results chapter is still open.

**Q14. Therapeutic groups.** Confirm the five-group mapping in `05-data-pipeline.md` (Carvedilol and
Metoprolol are placed with antihypertensives; "Clonidine 150mg" is likely 150 mcg).
Answered Dec 26, 2026 (Yash): the five groups are right, and "Clonidine 150mg" is a typo for
150 mcg. `medicine_groups.csv` shows it as "Clonidine 150mcg"; the file-name spelling stays the
medicine key.

**Q15. F3AST details to check against Ribero et al. (2023).** Whether the rate update counts selection or
successful return (Ch3 writes selection), and whether the unnormalized weights p/r need any safeguard.

**Q16. Threshold for the surge sensitivity runs.** Recompute tau under the 1.3 and 2.0 labels from a
baseline S0 run on those labels (default), or keep the main tau? Built on January 2, 2027, with the default, at K = 10
as the main tau (entry of that date below).

**Q18. Reachable stations slower than the deadline.** Ch3 3.4.1 and 3.4.4 say every reachable selected
station returns (F3AST's selected stations "return within the round"), while Ch3 3.5.1 mentions stations
that "fail to complete their assigned tasks within the round deadline". Default (`timing.timeout_reachable
= false`): they return and the round time is capped at D by Eq 3.20. Alternative (`true`): a reachable
station with d(s) > D sends no update. `n_stations_d_gt_D` shows how often it matters; mostly in the
deadline x0.5 sensitivity run.
Measured Dec 26 (same 1,000 test seeds, default medians): on average 0.6 of the 47 stations are slower than D
(none in 70% of the seeds, at most 4), 9.9 with the deadline x0.5 (6 to 18) and none with x1.5. Speeds are
fixed for the run, so under `true` a slower station never returns in that run: its participation rate is 0
under both approaches, and that seed cannot meet the participation target. With `timing.median_bandwidth` at
190 about 41% of the seeds have such a station instead of 30%, so Q7 and Q18 are best decided together.
Answered Dec 26, 2026 (Yash): the default stays. A reachable station slower than the deadline still returns its
update, and the round time is capped at D.
For the paper (Yash rewords these; the plan does not edit the thesis): two sentences in Ch3 say otherwise.
Ch3 3.5, in the paragraph on excluded configurations, says stations may "fail to meet the round deadline", and
3.5.1 says they may "fail to complete their assigned tasks within the round deadline". Ch3 3.4.1 says the server
waits until every reachable selected station has returned, which is what the code does. Both sentences are true
only in the noise sensitivity runs added on Dec 26 (Q19), where late updates are dropped.

**Q19. Noise between rounds.** Answered Dec 26, 2026 (Yash: "Yes, build it"; on the levels: "Yes, use both"):
keep the main simulation as it is and add one extra sensitivity test in which station speeds change every round
and late updates are dropped, at the levels 0.2 and 0.5. The switch is built and off by default (chapter 06,
"Noise between rounds"); the runs belong to M8 (T-EXP-12). The levels stay an `ASSUMPTION` in the paper: neither
the thesis nor the stations' records give a value, and no source is claimed for them. Another level needs one
number changed in `configs/base.yaml` and in the variant's experiment file.
For the paper (Yash writes it; the plan does not edit the thesis): 3.4.9 and 3.5.5 each need an addition, and the
limitations table a row. The reasons, the worked formulas, the draft text and the thesis sentences it affects are
in `docs/thesis-additions/noisy-sensitivity-run.md`.

**Q17. Test window wording in Ch3 Table 3.5.** The limitations row says "a three-month test window", while
3.3.3 tests on November to December 2025 (two months). The plan follows 3.3.3. A wording fix for the doc,
not a code question.

## Assumptions made in this plan

| Area | Assumption | Where to change |
|---|---|---|
| Features | log1p scaling, no pooled statistics; missing filled with 0 plus indicator; one-hot calendar month; level lags = input window; a "no level" category | `features.*` |
| LSTM | 1 layer, 32 units, static features concatenated after the LSTM | `model.lstm.*` |
| MLP | ReLU, no dropout | `model.*` |
| Training | plain SGD without momentum or weight decay; new optimizer each round | `train.*` |
| Class weights | balanced formula over classes present at the station | `train.class_weights` |
| Evaluation | last-round model; validation every round; pooled server-side evaluation | `metrics.*` |
| Timing | medians 1.0, B = parameters x 4; empty round lasts D; no server time (no per-round jitter in the main runs is Yash's decision) | `timing.*` |
| Floor | ties broken at random; counts are selections | `selection.floor.*` |
| Tiers | random tier assignment redrawn per seed in the sensitivity run | `tiers.assignment` |
| Statistics | t-based 95% CI; exact two-sided Wilcoxon, zero differences left out; pairs dropped when one side never reaches tau; which metrics are tested in Experiment 1 (those of Experiment 3 are Yash's choice, Q9) | `stats.*` |
| Tuning | LSTM sizes 16, 32 and 64 beside the thesis's MLP sizes; a tie goes to the smaller model, then to fewer local epochs, then to the shorter window | `exp.tuning_grid`, `experiments/tuning.py` |
| Pilot | "still rising" = mean val BA of rounds 141 to 150 exceeds rounds 126 to 135 by more than 0.005; T goes from 150 to 200 to 300 | `exp.pilot_rule` |
| Experiment 2 | one choice over all three mechanisms; feasible in every seed; ties by lowest participation rate, K, floor, then the order of Ch3 3.2; one step at the edge of the grid, for the winner only; a target that has dropped to 0.05 stays there | `exp2.*`, `experiments/exp2.py` |
| Validation | check 1 tolerance 0.05 BA after equally many training steps (both are Yash's decision, Dec 27); check 2 limits of 3.9 standard errors per station, 0.01 per tier, 10% of L and 5% for the spread of the number online, over 10,000 independent rounds | `validation.*` |
| Validation | check 4 limits: 0.02 for F3AST's example, 0.01 for its rate, 0.01 below RBCS-F's promised share, 5% growth of its queues in the last quarter, 3.9 standard errors below E3CS's minimum, 0.02 for its successes; every equation within 0.000001 in every round | `validation.check4_*` |
| Engine | Flower by default, native gives the same results; deterministic CPU runs | `engine.*` |
| Early track | Dec 26 to Jan 17 dates for M0 to M4 | `13-milestones-and-checkpoints.md` |

## Fixed after the plan review (Dec 25)

Yash (Dec 25): the thesis draft chapters are the source of truth, so these changes bring the plan in line with them.


- E3CS floor: floor stations come only from checked-in stations under every mechanism (Eq 3.12, Ch3 3.4.5).
- Pilots: the T pilot (baseline, S0) runs in M4; the Experiment 2 pilot (adapted, S2, K = 10, rho = 0.10)
  runs in M6 after the mechanism exists.
- Experiment 3 baseline: reused from Experiment 1 only if Experiment 2 picks K = 10; otherwise rerun at the
  chosen K.
- Feasibility in every seed: kept, marked `ASSUMPTION` because Ch3 3.5 does not say it yet.
- Slow reachable stations: the plan now follows Ch3 3.4.1 and 3.4.4 (every reachable selected station
  returns); the case of d(s) > D is Q18.
- Wording matched to the doc: contribution source (Tab 13), `splits.train` note, tau source, Ch1 1.2
  record counts added to the expected counts, superseded reference outputs named.

## Raised during implementation

(The coding agent adds new questions here with the date and the default it used.)

- 2026-12-25: The default engine changed to `flower`; `native` and `nvflare` are selectable through `engine.name`. Decision by Yash, recorded in `docs/decisions.md`. Default used: `flower`.
- 2026-12-25: Config schema carries the chapter's grids as `exp.tuning_grid`, `exp2.K_grid` and `exp2.rho_grid`, none of which is a key in chapter 04. Default used: the grid values named in Ch3 3.4.10 and Table 3.3. Question: keep these as config keys or leave grids only in experiment YAMLs?
- 2026-12-25: `timing.model_size` stays null at config parse because the input dimension comes from the built feature matrix. Default used: `ResolvedConfig.with_model_size(n_parameters)` fills `n_parameters * 4` once a model exists; no feature dimension is invented at parse time.
- 2026-12-25: Scenario, mechanism, model and data YAMLs are fragments, merged by the loader's `extends` key; only `configs/base.yaml` is a complete config. Default used: loader consumes `extends`; experiment files are overlays.
- 2026-12-25 The plan copy in `docs/plan/reference/` redacts station names and the source document's personal name for the public repository; see `docs/decisions.md`.
- 2026-12-25 `scripts/check_glossary.py` still looks for `src/ambagai_eda/federation/policies.py` and will report `spec-check` skipped while the simulation lives in `src/ambagai/`. Default used: leave the check unchanged at M0 and point it at the `ambagai` selection registry when selection is implemented (M4/M5). Question: should `spec-check` compare glossary policy ids (`adaptive_sampling`, `resource_aware`, `fair_sampling`, `baseline_uniform`) with config mechanism names (`baseline_fedavg`, `f3ast`, `rbcs_f`, `e3cs`), and if so, what is the mapping?
- 2026-12-25: The copied plan's assumptions table names `exp.pilot_rule` and `validation.*` as config homes, but neither is a key in chapter 04 and the M0 schema does not include them. Default used: omit them at M0; add them with `ASSUMPTION` defaults when M4 (pilot and validation checks) reaches those keys.
- 2026-12-26 Station id map: built at `data build` time into the git-ignored `data/interim/station_ids.csv` (ids `BHS01` to `BHS47`, alphabetical by trimmed name) instead of a committed `data/reference/station_ids.csv`, because `AGENTS.md` keeps station names out of this public repository. Question: is a local map enough, or should the ids follow another order?
- 2026-12-26 Stock balance (T-DATA-02): the "Stock Balance" heading sits at block offset +8 in 657 of the 753 blocks and every one of its cells is blank, so the cells table carries `stock_balance_raw` and nothing uses it. Default used: read and keep, never used.
- 2026-12-26 Raw folder and file names: `data build` reads every `.xlsx` under `data.raw_dir` recursively (the README keeps them in `data/raw/lrd/`), and the medicine name is the file name without its trailing version tag (`... V2`). Each file's SHA-256 is checked against `data/lrd-manifest.json`.
- 2026-12-26 Standard deviations: `p_std12` and the coefficient of variation in the characterization table use the population form (divide by n). The z-score scalings use the sample form (divide by n - 1), pandas' default. Default used: as stated. Question: should both use one form?
- 2026-12-26 Missing indicators: one `missing_<field>` column per lagged numeric feature (`p_lag1`, `p_mean3`, `p_mean6`, `p_med12pos`, `p_std12`, `a_lag1`, `g_lag1`); the flags (`zero_alloc_lag*`, `oos_lag*`, `not_supplied_lag*`) read 0 when the earlier month has no value. The sequence view carries `missing_p`, `missing_a` and `missing_g` per step.
- 2026-12-26 Sequence flags: each LSTM step carries its zero-allocation, out-of-stock and not-supplied flags for all `features.input_window` steps, so with a window of 6 the sequence has six months of flags while the flat view keeps the configured three. Default used: as stated.
- 2026-12-26 Scaling of the sequence view: the same registry scaling is applied to the step counts (P, A) and gaps (G), each step column fitted on its own under the z-score options.
- 2026-12-26 Literal Eq 3.4 (`labels.zero_current: label`): a zero month with enough history is labelled below usual, because 0 is under the lower cut-off. This reproduces the "min 1, zero labelled" reference row.
- 2026-12-26 Count checks apply to the Ch3 data rules only: when `data` differs from the default rules (for example `amlodipine10_band2_year: 2024`), the window and tier counts are logged as skipped rather than failed; label counts are asserted for the four variants with a reference row and logged as skipped for any other.
- 2026-12-26 Typo handling (Yash, Dec 26: "Put it in M1 instead"): `data build` flags suspicious cells in `data/processed/quality_report.md` and never changes a value without a decision recorded in the corrections file. Unreadable month headers, headers naming another month than their place, unknown station names and a station listed twice in a block stop the build with the cell; text or odd numbers in count cells are listed to look at; medicine labels that differ from the file name and counts far above usual are listed for information only. Every value is kept as typed. Defaults used: the `data.quality.*` values in chapter 04, each marked ASSUMPTION.
- 2026-12-26 Far above usual rule: a count v is flagged when v > ratio x M and v >= min_value, where M is the median of the same station's other positive months for the same medicine in the window (both years, the month itself left out). It never looks at other stations or at the surge label. Stations with small usual counts reach the ratio with fewer patients, so the local quality report shows the rate per tier. Counts are used as entered (Yash, Dec 26): the unusually high ones in this dataset are reported for information, were not compared with paper records, and are not marked as accepted or checked. Ratio 5 with minimum 20 (changed from 10 on Dec 26): an extra zero on a usual count gives exactly 10 times it, so a ratio of 10 missed most of them. Multiplying each judged count by 10 and checking whether it would be listed, a ratio of 5 catches 77%, 75% and 66% of such slips at high, medium and low-tier stations (a ratio of 10 catches 30%, 28% and 20%). It also treats stations more evenly: low-tier stations are listed about 3 times as often as high-tier ones instead of about 11 times. Since high counts are information only, the extra notes cost nothing. Question: should the minimum scale with the station?
- 2026-12-26 After a confirmed correction changes a count, the plan 05 count totals no longer describe the data, so a failed total that a count can move (the window count totals, tiers, labels and clients without training rows) is logged as skipped with the number of corrections. Every other check (raw workbooks, headers, window blocks and cells, stations, medicines, client files, feature rows) still asserts, and after a correction of a header or a station name nothing is skipped. A correction's new value is checked like a typed one: a header must be readable, name its block's month and fall in the study window; a station must be a known one; a count must be a number. A `correct` entry confirms nothing, so a corrected value that still looks odd stays listed. An `accept` entry is checked against its cell's text too, so a re-sent workbook stops the build. Default used: as stated.
- 2026-12-26 Report tables go to the git-ignored `results/tables/` (one row per station, derived from partner records). T-DATA-20 (EDA notebook update) is not part of the first M1 pull request.
- 2026-12-26 Timing: clipping uses the 5th and 95th percentiles of the log-normal distribution itself, not of the 47 drawn values, so the bounds are the same in every run. All u(s) are drawn first, then all b(s), from the one timing generator. Default used: as stated.
- 2026-12-26 Timing: P90 in Eq 3.16 uses linear interpolation (NumPy's default, and the convention in the technical specification). For 47 stations it lies 0.4 of the way from the 42nd to the 43rd fastest station. Default used: as stated.
- 2026-12-26 Timing: a round in which nobody is selected lasts D by default (`timing.empty_round_duration`, chapter 06). The technical specification (`docs/spec/sections/06-metrics.tex`, "Round duration and elapsed time") gives a round with no answer 0 and has no deadline. Ch3 3.5.4 has the deadline, so the code follows Ch3. Question: should the specification be brought in line?
- 2026-12-26 Timing: the trace option (#47) reads `timing.trace_file` and gives each station a different device, picked once per run with the timing stream; values are used as recorded, with no clipping. The chapter 06 text calls it a stub until a trace is chosen: no trace file is chosen or committed, and the CSV format in chapter 04 is what a chosen trace has to be converted to.
- 2026-12-26 Timing: u, b, d, D, B and `n_stations_d_gt_D` go in one `timing.json` (chapter 12 and issue #46). Chapters 06 and 09 name separate `u.npy`, `b.npy` and `d.npy` files, which are not written.
- 2026-12-26 Timing: a station with no training rows is allowed, and its round time is its upload time. The default data has none, but a confirmed correction to the workbooks could make one.
- 2026-12-26 Timing: a run needs one training-row count per station (`fl.n_clients`, 47), so a missing station stops it, and every number in the `timing` section must be finite. Default used: as stated.
- 2026-12-26 S4 in one run: Table 3.2 gives the sweep's four low-tier values, and each is its own condition, but no key said which one a run uses. Default used: a new key `availability.S4_low_tier_p` (one of `S4_low_tier_values`); an S4 run without it stops with the key and the values. The planner (M6) sets it from a label such as `S4@0.3`.
- 2026-12-26 Random tiers: drawn from the seed's availability stream before the availability matrix. A station takes the S2 chance of the tier it lands in, whatever its own records say. Default used: as stated (Ch3 3.5.5 only says "assigned randomly").
- 2026-12-26 Shared draws: every scenario turns the same uniform numbers (one per round and station) into online or offline, so under one seed the scenarios differ only through their chances, S3 with stickiness 0 equals S2 exactly, and raising T keeps the earlier rounds. Ch3 asks only that both approaches share a sequence. Default used: as stated.
- 2026-12-26 Chapter 06 lists `results/tables/tiers.csv`; it is not written. The zero-allocation share and tier are already in T-data-3 (`client_characterization.csv`), and each run's `tiers.json` has the tier and assigned chance per station.
- 2026-12-26 Validation check 2 under S3 (for M4, T-EXP-05): the per-station 99% binomial interval assumes independent rounds, and S3's rounds are not. Simulated with a correct generator, about 56% of stations fall outside it under S3, against about 1% under S2. Over T = 150 rounds the finished low-tier outages also average about 18 rounds instead of 21, because long ones are still running when the run ends. No default is needed in M2, whose tests use tier averages and 10,000 rounds. The interval is also too strict without outages: with 47 stations at 99% each, all of them are inside only 0.99 x 0.99 x ... (47 times) = 62% of the time. Suggested rule, not a decision:
  - Simulate 10,000 rounds.
  - Allow each station 3.9 standard errors, a limit set for the 47 stations together. One standard error is the square root of p x (1 - p) / 10,000. For p = 0.5 that is 0.005, so the limit is 3.9 x 0.005 = 0.0195.
  - Under S3 multiply the limit by 4.4 (0.0195 x 4.4 = 0.0858). Each round resembles the one before, so 10,000 rounds tell as much as 10,000 / 19 = 526 independent ones: (1 + 0.9) / (1 - 0.9) = 19, and the square root of 19 is about 4.4.
  - Keep the mean outage length within 10% of L.

  With this rule a correct generator has all 47 stations inside in about 99% of simulated tries, with or without outages. The other limit in #94, tier averages within 0.01, still fails correct code under S3 in about 1 try in 10 at 10,000 rounds. Question: should M4 use the suggested rule for check 2, and widen the tier limit under S3 the same way? Answered on 2026-12-27: another rule, which widens nothing under S3 (see the entry of that day), accepted by Yash.
- 2026-12-26 Noise between rounds: the time per sample and the bandwidth get separate log-normal factors with middle value 1, drawn for all rounds and stations before training from a new stream `round_noise`, placed after the existing ones so that no earlier number changes. The factors are not clipped. Default used: off (`timing.per_round_jitter: 0.0`).
- 2026-12-26 Noise files: `round_times.npy` and `round_noise.json` are written only when the noise is on. The lateness counts there cover every station in every round, because that is the same for both approaches; the late stations among those selected are the `timeouts` column of `rounds.parquet` (M3 and M4).
- 2026-12-26 The two noise variants join `sensitivity.variants`, which is part of the resolved config, so every config hash and condition id changes once. No run exists yet, so nothing has to be redone.
- 2026-12-26 Weighted loss (`train.loss_reduction`): Ch3 3.4.7 names a class-weighted loss but not what a batch's weighted sum is divided by. Decided by Yash (Dec 26: "Yes, lock in rows"): `rows`, the number of rows in the batch. The class weights then keep their effect in a batch with a single class, where dividing by the sum of the weights cancels them. `rows` also scored higher on the pooled validation records at all three learning rates (table in chapter 08). For the paper, Yash's to word: 3.4.7 needs one or two sentences; a draft is in `docs/thesis-additions/class-weighted-loss.md`.
- 2026-12-26 The new key `train.loss_reduction` is part of the resolved config, so every config hash and condition id changes once. No run exists yet, so nothing has to be redone.
- 2026-12-26 Mean training loss: each batch's loss is counted once per row, over all local epochs, and measured just before that batch's step. Default used: as stated.
- 2026-12-26 A station without training rows returns the global model with n(s) = 0 and no loss (NaN). The default data has none, but a confirmed correction to the workbooks could make one.
- 2026-12-26 Local training that runs away returns its NaN or infinite values as they are. The round loop rejects such an update; the centralized trainer has nothing to fall back on and stops with the epoch and the learning rate.
- 2026-12-26 Starting weights are PyTorch's default initialization, drawn from the `model_init` stream. Dropout, off by default, draws from a child of the station's `local(s, t)` stream, so turning it on does not change the order of the batches.
- 2026-12-26 Centralized trainer: its batches are shuffled with `streams.local(47, 0)`, one position after the last station, so no new stream was needed. Default used: as stated.
- 2026-12-26 Balanced accuracy with a missing class: Eq 3.18 averages three recalls, so the overall score stops when a class never occurs in the records. The average over the classes present (Ch3 3.5.2) has to be asked for and is meant for single stations. Default used: as stated.
- 2026-12-26 Averaging: when the returned stations have no training row between them, N(t) in Eq 3.6 is 0 and the global model is kept, the same as in a round where nobody returned. Default used: as stated.
- 2026-12-26 Rejected updates: Ch3 does not say what happens to a returned model with NaN or infinite values. It is left out of the average and listed in `rejected`, and the round does not count towards that station's participation. Default used: as stated.
- 2026-12-26 Baseline order: the drawn stations are kept in ascending order, and the average adds them in that order, so neither depends on the order of the draw.
- 2026-12-26 Run records: `log.round_level: summary` has no definition in chapter 04. It writes `rounds.parquet` and leaves out the two larger tables. Default used: `full`.
- 2026-12-26 Run records: `host` in `provenance.json` is a code made from the computer's name instead of the name, which often holds a person's name.
- 2026-12-26 Validation loss with class weights: the validation months have their own class shares, so the training weights do not fit them. `val_loss_weighted` is the plain average of the three class means: each demand level counts one third. Default used: as stated.
- 2026-12-26 Rounds that are scored: `metrics.eval_every` skips validation in the rounds between, and the last round is always scored. Default used: 1, every round.
- 2026-12-26 Prepared data: a run stops when the prepared files are missing, were built with other data settings, changed since the build, come from two different builds, or have a failed check in the data report. The message says to run `ambagai data build`.
- 2026-12-26 First model: the event `model_built` of the log has the hash of the model before round 1, so two paired runs can be checked for the same starting point without storing that model.
- 2026-12-26 Exact repeats: the same config and seed give the same `rounds.parquet` and final model, bit for bit, on one machine with the locked library versions. PyTorch does not promise this between processors or versions. `provenance.json` records both. Seen while the Windows guide was tried: the same made-up data, config and seed gave another final model on one of three Windows computers of GitHub, with the same scores to three decimals. The cause was not looked into. Default used: runs that are compared with each other are made on one computer.
- 2026-12-26 A station that fails: it tries once more in the same round, is skipped when that fails too, and every try is logged. The run goes on (Yash, Dec 26: "retry once then skip then log"; this replaces the earlier rule that a crash stops the run). `ASSUMPTION`, because Chapter 3 does not settle it: a skipped station counts as one that did not answer, so the round lasts until D and it does not count as taking part; a station that recovers changes nothing, also not the simulated time; a reply with another number of rows than the server counted is a failure; on Flower a try ends after 10 minutes without any reply, and the native engine has no such limit. A run with a skipped station is marked in `summary.json`, because it should be repeated before a paired comparison uses it.
- 2026-12-26 Two engines, one condition: `engine.name` is part of the config hash, so the runs of two engines get different condition ids and folders, and `config.resolved.yaml` says which engine made a run. The number of workers is not part of the hash, because it changes nothing but the speed. Their results are the same, so an experiment uses one engine throughout and never counts both.
- 2026-12-26 Flower version: held at 1.47, because the only call that starts its simulation from Python (`run_simulation`) is announced for removal. A newer Flower needs a change in `engine/flower/runtime.py` first.
- 2026-12-26 Usage reports: Flower and Ray send usage reports to their makers by default. The Flower package of this project switches both off before they load, whatever the computer's own settings say.
- 2026-12-26 Parallel runs (for M6): each Flower run starts its own workers, one per core less one by default. When the planner runs several runs side by side, it should set `engine.workers: 1` or use the native engine. Question: which engine should the about 1,640 runs use? Answered by Yash on Dec 27 ("Default flower", "Then all the reason to default flower"): Flower for all of them, because it is closer to real stations and gives the same results. The planner gives each run side by side its share of the cores (`engine.workers`). One baseline run took about 35 seconds on Flower with 3 workers and 15 seconds on native with one core, with the same results.
- 2026-12-27 Time to threshold in a run's summary: `time_to_tau` and `reached_tau` stay null in `summary.json`. tau exists only after Experiment 1's S0 runs are finished, a finished run folder is never changed, and a run that read `results/tau.json` would give another summary depending on whether that file was there. Default used: the analysis works both out from `rounds.parquet` and `tau.json`.
- 2026-12-27 Lowest 10% of stations: 10% of 47 is 4.7. Default used: rounded up, so the 5 stations with the lowest scores; of equal scores the station with the lower number comes first.
- 2026-12-27 Station scores and missing levels: 28 of the 47 stations have no record of some demand level in the two test months, November and December 2025, and the score of such a station averages over the levels it has (Ch3 3.5.2). The low tier lacks levels most often: 14 of its 16 stations lack at least one level, 13 of them below usual, the level that is hardest to find, against 7 of 16 in the high tier, so its mean score can be higher than the high tier's although its months are not predicted better. Default used: Ch3's definition stays, and `summary.json` and the tables show beside it how many stations of each tier lack a level and the recall of each level over the tier's pooled months. Yash may want a sentence on this in 3.5.2.
- 2026-12-27 Size of a diagram in the plan: at most 18 boxes, and 36 characters in a line of a box, because GitHub shrinks a wider one until it needs zooming. Not in the original plan; the diagrams were asked for by Yash (`docs/decisions.md`, 2026-12-27). Default used: as stated, checked by `scripts/check_diagrams.py`.
- 2026-12-27 Spread of participation: the standard deviation divides by 47, not 46, because the 47 stations are all stations and no sample. Default used: as stated.
- 2026-12-27 Nobody ever took part: Jain's index is 0 divided by 0 then. Default used: no value, and a warning in the log.
- 2026-12-27 Floor audit: a run without a participation floor has no value for `n_below_rho` and `floor_slot_share`. A 0 would read as a floor that was kept.
- 2026-12-27 Runs behind tau: `tau.json` is refused when its runs have different settings, are not the baseline under S0, went on without a station that failed, or do not cover every seed in `exp.seeds`. A tau from fewer runs can only be made as a trial, and is refused when it is read as the real one. Default used: as stated.
- 2026-12-27 Figures of single stations (F-2, F-3): a bar or point is the mean of one station over the seeds, because 10 seeds with 47 stations each do not fit into one panel. The lowest rate within single runs, which the participation target is about, is in T-exp1. Default used: as stated.
- 2026-12-27 Results and trials: numbers count as results only when the settings are fixed (the bandwidth is no longer the placeholder) and the experiment's own, every planned seed and scenario has a run, and no run went on without a station. Default used: anything else is marked as a trial and kept out of git.
- 2026-12-27 Rule of validation check 2 (T-EXP-05). Accepted by Yash on Dec 27 ("Yes, accept it"); the wider limit per station was explained right after it (`docs/decisions.md`). Chapter 3 names no limit, so the thesis has to state it as an assumption. It replaces the suggestion of 2026-12-26 above, whose reasoning was checked with a separate simulation. Ch3 3.5.5 asks for the comparison and names no limit. What the simulation of a correct generator showed, over 10,000 rounds and 2,000 tries (400 for S2):

  | Rule | S2 | S3 |
  |---|---|---|
  | Stations outside their own 99% interval | 1% | 55% |
  | Tries with all 47 stations inside it | 60% | 0% |
  | Tries with all stations within 3.9 standard errors (S3: times 4.4) | 99.8% | 99.4% |
  | Tries with all tier averages within 0.01 | 100% | 92% |
  | Tries with all mean outages within 10% of L | not measured | 100% |

  So the wording in #94 rejects correct code. Widening the tier limit under S3 as well (0.01 x 4.4 = 0.044) would accept it, but also wrong code: with every chance 0.02 too low 82% of tries passed, and with 0.03 too low 22%. The rule used instead widens nothing. S3 is drawn for 19 times as many rounds, because 19 of its rounds tell as much as one independent round:

  ```
  (1 + lambda) / (1 - lambda)
  ```

  With lambda = 0.9 that is 1.9 / 0.1 = 19, so 19 x 10,000 = 190,000 rounds. The same limits then hold for every scenario: 3.9 standard errors per station, 0.01 per tier, 10% of L for the mean outage of a tier. A correct generator passed in 150 of 150 tries, and one with every chance 0.01 too low or one station 0.05 too high failed in 40 of 40. The finished check gave the same picture on 48 seeds: the simulator passed on all, and each of the eight wrong generators was rejected on all. The seed is the first of `exp.seeds` (0), fixed beforehand and not changed after a failure. The report shows the result under the wording of #94 beside it. The stations' chances are compared with Table 3.2 as the config holds it, written out separately from the simulator, so a wrong chance is noticed too.
- 2026-12-27 Stations that go offline together (validation check 2). Part of the same rule. Explained to Yash right after the yes of Dec 27, who had no objection (`docs/decisions.md`); also an assumption to state in the thesis. Table 3.2 gives every station a chance of its own and nothing in Chapter 3 lets one station depend on another. Shares per station and per tier cannot show such a mistake: if all stations shared one draw per round, each would still be online as often as it should. The number of stations online shows it, because it would jump between all and none. Its usual distance from the average, when no station depends on another, is:

  ```
  spread = sqrt( sum over the stations of p x (1 - p) )
  ```

  Under S2 the sum is 16 x 0.107 + 15 x 0.165 + 16 x 0.249 = 8.2, and its root is 2.9: about 33 of the 47 stations are online, give or take 2.9. The spread found has to be within 5% of this. With 40 seeds a correct generator was at most 1.9% off, in S1, S2, S3 and S4@0.1. Two more wrong generators have to be rejected now. In one, all stations share a draw in 1 of 50 rounds, which made the spread 13% to 31% too large. In the other every chance falls during the run, from 0.05 above to 0.05 below what it should be, which made it 10% to 15% too large. Both were rejected for all 40 seeds under S2 and S3; with seed 0 no other limit noticed them. Not noticed: a single station whose chance changes during the run while its average stays right.
- 2026-12-27 LSTM sizes in the tuning grid: Table 3.3 tunes the hidden layers and names no sizes for the LSTM. Default used: one layer of 16, 32 or 64 units, so both models get three sizes and 54 combinations. The LSTM with its starting size of 32 has 6,259 parameters and the MLP with 64/32 has 7,555, while Ch3 3.4.7 calls the LSTM the larger one. For the paper, Yash's to word.
- 2026-12-27 Ties in the tuning: Ch3 3.4.10 does not say what happens when two combinations have the same mean score. Default used: the model with fewer parameters, then fewer local epochs, then the shorter input window.
- 2026-12-27 Small differences in the tuning: one of the 23 below-usual validation rows moves a score by 1/23/3 = 0.014, so differences below about 0.03 are noise. The rule still takes the highest mean, because it was fixed before the first run. T-tune shows the spread over the seeds, and what is written about the choice has to say which combinations cannot be told apart from it.
- 2026-12-27 Pilot rule at another T: the two stretches move with T. The last 10 rounds are compared with the 10 rounds that end 15 rounds earlier, both averaged over the 10 seeds. The values of T are tried in the order 150, 200, 300. If the score still rises at 300, no T is fixed and Yash decides.
- 2026-12-27 The new keys `exp.pilot_rule` and `exp.tuning_grid.lstm_hidden` change every config hash and condition id once. No result exists yet, so nothing has to be redone. The final model of a run does not change.
- 2026-12-27 The plan is not part of a run's id: `exp.tuning_grid` and `exp.pilot_rule` say which runs there are, and what one run does is in its other settings. In the hash they always stand with today's values. So a T above 300 or another model size, if Yash asks for one, adds runs and repeats none. Two runs that differ never share an id, because their own T and model size count. `exp.tuning_seeds` still counts.
- 2026-12-27 More seeds repeat no finished run: `exp.seeds` stands in the hash as 0 to 9, whatever the list is, because a run's own seed is in the name of its folder. So with an eleventh seed only the new runs are played. One exception: the 324 runs of the tuning have their own three seeds in their ids. Until December 30 this also held for an experiment that was started with exactly 0, 1 and 2, so its runs had other ids than the same runs of the full set. Now the exception is for the tuning alone, which is known by the placeholder bandwidth of 1.0 in its settings; every experiment refuses that value. Runs that were made with exactly those three seeds before the change have to be done again. tau is made when every seed of the plan that is running has its run, also when the finished runs were made with a shorter list.
- 2026-12-27 A run with `log.level: WARNING` in which nothing went wrong has empty log files, and counts as complete. The level a run was made with is read from its own settings. At `INFO` and `DEBUG` an empty log is still damage. Default used: as stated; keep `INFO` for the runs of the thesis, because the log explains them.
- 2026-12-27 Engine of the tuning and the pilot: native, named in `configs/experiments/tuning.yaml` and `pilot.yaml`. The plan's default is Flower. The native engine takes about half the time per run with one core for each, and both ended at the same model whenever they were compared (S2, seed 0, before and after the choice). The engine is part of a run's id, so the 324 runs count only for this engine. The experiments run on Flower.
- 2026-12-27 The median bandwidth is rounded to three digits, 87.2 instead of 87.15. A typical station then trains for 382 time units and uploads for 381.8.
- 2026-12-27 Tuning runs keep the starting values: `configs/experiments/tuning.yaml` names the settings that a freeze changes in `configs/base.yaml`, among them T = 150 and the placeholder bandwidth. The bandwidth only changes round durations, which the tuning does not read. Without this, freezing would turn every finished tuning run into a run of another condition.
- 2026-12-27 A plan and its failures: a run that fails is repeated once after the others, and an experiment with a run missing is not concluded. A finished run that went on without a station after errors is repeated before it counts. A run may take 2 hours. Default used: as stated (chapter 11, "Running an experiment").
- 2026-12-27 Saved points of a station: not in the original plan, added because Yash asked for it (Dec 27: "Don't forget to implement check pointing so stations can seamlessly continue from whatever failing point that they have"). Chapter 3 does not say where a second try starts. Default used: after the last finished epoch. `ASSUMPTION`: epochs are fine enough, because a station's whole training takes about 16 ms here; a point after every batch would cost more time than it saves. The rule "retry once then skip then log" stays, and no result changes. On a GPU the second try starts from the beginning (`docs/plan/09-fl-engine.md`, "Saved points of a station").
- 2026-12-27 Saved points of a run: not in the original plan either, added for the same reason. A run that was stopped goes on after its last saved round. `ASSUMPTION`: a point every 10 rounds (`log.save_every`), because it costs 0.18 seconds in a run of 24 to 39 seconds and a power cut then costs at most about 2 seconds of rounds. `ASSUMPTION`: a point is used only with the same source files, package versions and processor, although most changes would not touch a result; a run that is half old and half new could not be repeated. The setting changes no result, so it is not part of a run's id (`docs/plan/09-fl-engine.md`, "Saved points of a run").
- 2026-12-27 Trials: an experiment run with `--set` for a setting of the study is marked as a trial and kept out of `results/<name>/`. The engine is not such a setting, because both engines give the same results. The seeds are one: since 2026-12-30 every other list than the experiment's own is a trial, also a longer one (entry of that day). Until then a list with all ten planned seeds and more counted as the full set.
- 2026-12-27 Overfitting: the plan has no check for it. Default used: the chosen settings are scored on the training and the validation months after every round (`scripts/measure_overfitting.py`), with the test months left alone. A gap that grows while the validation score stands still or falls is read as overfitting. At round 150 there is none (0.725 against 0.726); it starts at about round 200, so T is not raised without a rising validation score. Ch3 3.4.10 fixes T beforehand, so a run does not stop early on its own validation score.
- 2026-12-27 The score of the chosen combination: the best of 108 is partly the luckiest, so its tuning mean of 0.736 (three seeds) is too high. Default used: where a validation score of the chosen settings is needed, the mean of the ten pilot seeds, 0.723. A validation score is never reported as the performance of the model: the validation months serve the tuning, the pilot, tau and the choice of Experiment 2, for both approaches alike. The test months are read by no choice and give the reported scores only. A table of everything in tuning, freeze and pilot that the original plan does not say is in `docs/decisions.md` (2026-12-27).
- 2026-12-27 Milestones that need full runs: they pass on a small version (Yash, Dec 27), and the full sets still owed are listed in chapter 13. Yash's words do not say when the list has to be empty. Default used: before CP9, because every number in the thesis comes from a full set. Until then no small version gives a tau, a frozen setting or a number in the text.
- 2026-12-27 Runs side by side: the number follows from the real cores less one and from the free memory, with 2.2 GB for a run on Flower (2.0 measured with one worker), 1 GB on native and 1.5 GB left alone. Each run trains with one worker, and with two when it is the only one. It changes the time and no result.
- 2026-12-27 Open-source readiness (M11), added by Yash and not in the original plan. The reason: an application to OpenAI's Codex for Open Source program, and a repository that others can use. Default used: M11 waits for Yash's word; only the Python package also waits until the thesis results are stable, read as after CP9; neither the release draft nor CP11 waits for the package; the application brief stays out of the repository, which is an addition to Yash's brief; its changes come as branches and pull requests. Open questions: may M11 use branches and pull requests, since the brief says not to push commits (#192); who owns the code, and what may be done with papers whose license does not allow sharing (#194); which license (#195); what to do about the papers in the source archive of a release, since both the package's own and GitHub's hold the whole repository (#204); how a first release v0.1.0 goes together with the tag `v1.0-results` of M9 (#199). The program's page is not at the address in the brief any more; what the current page asks is in #200.
- 2026-12-27 How long the pooled model of check 1 trains (T-EXP-04). **Decided by Yash (Dec 27: "Do not overfit so do what you can to avoid that"): equal training steps decide.** Ch3 3.5.5 asks to compare federated with centralized training on the pooled records and does not say how long the centralized model trains. This plan said equal passes. Both are reported with their curves.

  **Equal passes**, the plan's first wording. Every record is used equally often on both sides:

  ```
  passes = T x E
  ```

  With T = 150 and E = 2 that is 300 passes.

  **Equal steps.** Both models take equally many training steps. The 47 stations of a round train side by side, all from the same model, and the server averages them. So their steps are not added up. The averaged model moves by the average of the stations' moves, each weighted by its share of the records as in Eq 3.6, and its steps are counted with the same weights:

  ```
  steps in a round = E x sum over the stations of [ n(s) / N x ceil( n(s) / B ) ]
  passes           = T x (steps in a round) / ceil( N / B ), rounded, at least 1
  ```

  n(s) is a station's number of training records, N that of all stations, B the batch size of 16. Two stations with 160 and 32 records take 10 and 2 steps in one local pass. Their shares are 160 / 192 = 0.83 and 32 / 192 = 0.17, so the average moves 0.83 x 10 + 0.17 x 2 = 8.7 steps. With the prepared data and E = 2 a round is 24.2 steps and 150 rounds are 3,635. The pooled model takes 501 steps in one pass, so it gets there after 3,635 / 501 = 7.3, rounded 7 passes. With equal passes it takes 300 x 501 = 150,300 steps, 41 times as many.

  Why not equal passes: the pooled model overfits. With the tuned settings and 10 seeds its validation score, averaged over 5 passes, is highest at pass 11 (0.721) and falls to 0.623 at pass 300, while its score on the training months rises from 0.744 to 0.927. The federated model scored 0.733 on the validation months, the pooled one 0.719 after equal steps (gap 0.014) and 0.625 after equal passes (gap 0.108). The limit is 0.05.

  Not used: stopping the pooled model at its best pass. That would tune it on the validation months, which the federated model is not. The report shows that pass and does nothing with it. Check 1 uses no score of the test months.
- 2026-12-27 The exact case in check 1. `ASSUMPTION`. A gap within 0.05 cannot show that the simulator averages correctly, because federated and pooled training differ for good reasons: stations take several steps before they are averaged, and each weighs the demand levels by its own records. So the check also plays 20 rounds in which every station takes one step over all of its records without class weights. Then nothing may differ:

  ```
  sum over the stations of [ n(s) / N x (mean loss of s) ] = mean loss of all N records
  ```

  Two stations with 3 and 1 records and losses of 6 and 4 in total: 3/4 x 6/3 + 1/4 x 4/1 = 1.5 + 1 = 2.5, and together (6 + 4) / 4 = 2.5. The two models may be apart by 0.01% of the distance they moved, which leaves room for rounding; 0.0002% was found. The same rounds are played with three averages that are wrong on purpose: the largest station counts double, the largest station is left out, every station counts the same. Each has to be noticed.
- 2026-12-27 Finished trainings of check 1 are used again as long as their settings and the prepared data are the same, also after a change in the code. After a change that alters training, delete `runs/validation_check1/` first. The report names the versions that made the trainings.

## Checks 1 and 2 beside the original plan

What the two checks do that Ch3 3.5.5, the first version of chapter 11 or the issues #93 and #94 did not say. The numbers behind each reason are in the entries above. Text for the paper is in `docs/thesis-additions/validation-checks.md`.

| Check | The plan said | What is done | Why | Accepted by Yash |
|---|---|---|---|---|
| 1 | The pooled model trains for T x E = 300 passes | It is judged after equally many training steps, about 7 passes; 300 passes are shown beside it | After 300 passes it has overfitted, which widens the gap | Yes, Dec 27 |
| 1 | Only the validation curve | Its scores in training and in validation after every pass, and the pass from which it overfits | So that overfitting is seen when it starts | Yes, Dec 27 ("do what you can to avoid that") |
| 1 | Nothing | A case in which both models have to be equal, and three wrong averages that have to be noticed | A small gap alone does not show that the averaging is right | Not asked yet |
| 1 | K = 47 | A rule that all 47 stations were averaged in every round | A station that failed would make it another comparison | Not asked yet |
| 1 | Within 0.05, no reason given | The same limit, for a gap in either direction | A federated model that is much better needs an explanation too | Yes for the limit, Dec 27 ("Keep 0.05"), asked with the measured 0.014 in hand. That it holds in either direction was not in the question |
| 2 | Every station inside its own 99% interval | Every station within 3.9 standard errors | With 47 stations correct code fails the first wording in 4 of 10 tries. Its result is shown beside the new one | Yes, Dec 27; explained right after the yes |
| 2 | The same number of rounds for every scenario | 190,000 rounds under S3, 10,000 in the others | Under S3 19 rounds tell as much as one independent round | Yes, Dec 27, with the rule |
| 2 | Mean outage within 10% of L under S3 | The same in every scenario that has outages | Eq 3.5 with lambda = 0 gives L for the others too | Yes, Dec 27, with the rule |
| 2 | Nothing | The number of stations online spreads within 5% of what independent stations give | Stations that go offline together pass every other rule | Yes, Dec 27; explained right after the yes |
| 2 | Nothing | The simulator's chances have to equal Table 3.2, written out a second time | A wrong chance is found directly and not only through its effect | Yes, Dec 27, with the rule |
| 2 | Nothing | Twelve generators that are wrong on purpose have to be rejected | A check that accepts everything would look the same as a passed one | Yes, Dec 27, with the rule |
| 2 | Which seed is not said | The first seed of the study, 0, fixed beforehand; the finished rule was tried on 40 seeds | One draw of 190,000 rounds is enough, and choosing a seed afterwards would be cheating | Yes, Dec 27, with the rule |
| both | Nothing | A check with other settings or seeds is a trial and never replaces the real report | A quick look must not be mistaken for a result | Not asked yet |
| both | A report and a curve or plot | Also the numbers behind them as CSV, and a log of every use | Everything in a report can be worked out again | Yes for the log, Dec 26 |

How Yash accepted the rule of check 2 on Dec 27: the longer draw under S3 and the limit of 0.01 per tier were explained first, and the answer was "Yes, accept it". The wider limit per station and the test on stations that go online and offline together were explained right after that. Yash answered "address that", and later "as long as everything is properly and visually documented (like mermaid diagrams and all) i am good so i can trace it".
- 2026-12-28 RBCS-F, what the paper leaves open (T. Huang et al., 2021; pages in `docs/mechanism_review.md`): V = 5, the fairest of the four values it tries; equal queues are settled at random; every station has the same context, because the timing model has no cold start and no changing computing share; a selected station that sends nothing still counts as served, and no time is learned from it; the updates are averaged as in FedAvg, because the paper's text gives no weights. The target rate is 0.75 x K / 47, the paper's own part of an equal share (0.15 of 8 / 40), because 47 stations cannot all reach 0.15 when K = 5. The median station time of a run counts as 4.6 seconds, what the median client of the paper needs (p. 9), because V only means something together with a unit; it is one number for the whole run and no estimate of a station's speed. Default used: as stated. Question for Yash: keep these?
- 2026-12-28 E3CS, what the paper leaves open (T. Huang et al., 2022; pages in `docs/mechanism_review.md`): the minimum chance is half an equal share, 0.5 x K / 47, the paper's E3CS-0.5, because Ch3 3.4.3 wants a minimum in every round and this one did best on uneven data; a rejected update counts as a failure. Default used: as stated.
- 2026-12-28 E3CS, averaging: chapter 07 averaged over the selected stations only. The paper (Eq 5, p. 6; Algorithm 1, line 9, p. 9) weighs by the share of all clients' rows, and the current global model stands in for everyone who sent nothing. Default used: the paper's way. With 10 of 47 equally large stations returning, the model moves 10 / 47 = 0.21 of the way that FedAvg would move it, so E3CS learns more slowly per round than the baseline whatever stations it selects. A trial shows that the averaging is the reason and not the selection (S2, K = 10, no floor, 150 rounds, seeds 0 to 2, balanced accuracy on the validation months): 0.59 with the paper's averaging, 0.72 when the same mechanism averages like FedAvg, and 0.73 for the baseline. The paper trains for 400 and 2,500 rounds with a momentum of 0.9 (Table I, p. 11), and this study for 150 rounds with none. Question for Yash: keep the published averaging for the comparison at CP5?
- 2026-12-28 E3CS with the floor: the paper has no floor. Default used: the floor's picks take their places first, have a chance of 1 and keep their weight. The published rule runs on the places and stations left, with a minimum chance of 0.5 x places left / stations left and the same two numbers in the weight update. With no places left nothing is drawn and no weight changes. With rho = 0 this is the published mechanism. Question for Yash: keep it?
- 2026-12-29 What the floor counts: Eq 3.12 counts how often a station is selected, and the target of Experiment 2 is about the rounds in which its update arrived (Ch3 3.5.1). F3AST and RBCS-F select only online stations, so for them the two are the same as long as no station fails. E3CS also draws stations that are offline. With a floor of 0.10 every station is then selected in at least 0.10 of the rounds, but the updates of 13.9 of the 47 stations arrive in fewer (S2, K = 10, average of seeds 0 to 9, `scripts/compare_participation.py`). Default used: Eq 3.12 as it stands. Open question, only if E3CS is chosen at CP5: should the floor count the updates that arrived? Since Dec 29 E3CS runs in Experiment 2 with this default, like the other two.
- 2026-12-28 Random order of the floor: stations that are equally far behind are ordered by a stream of their own, `floor_ties`, and not by the mechanism's stream. With one stream, a floor of 0.10 would also change every later draw of E3CS, and Experiment 2 could not tell the effect of the floor from other random numbers. The stream was added after the others, so no finished run changes (S2, seed 0 of the baseline still ends at 7f818f621ce1).
- 2026-12-28 What a mechanism is told: the median of the 47 station times before round 1, and after every round how long each station took that answered. A real server sees the second. The first is only the unit in which RBCS-F counts time, in place of the seconds of its paper. It names no station; a real server would take it from a few test exchanges. A mechanism is never told the time of a station that did not answer, and never the availability chances.
- 2026-12-28 Rules of validation check 4 (T-EXP-07, #96). Chapter 3 says that each mechanism has to behave as its reference study describes and names no limit. Default used: every equation of the papers, written out a second time, has to give the simulator's numbers in every round, and the long-run behaviour has to be the paper's within the limits in the table above. The limits were set before the simulator's own mechanisms were finished, on small versions written from the papers. They were not changed afterwards, and the finished mechanisms keep them for seeds 0 to 9. Beside the original plan: nineteen broken versions that have to be rejected, and the study's own settings on 47 made-up stations. For Yash to accept with the report.
- 2026-12-28 RBCS-F's promise is judged with V = 5 only. The proof is for endless training, and with V = 50 the slowest clients are still below their share after 3,000 rounds: one of 40 had 0.056 instead of 0.150. The paper says so itself (section 5.2.2, p. 8). The report shows V = 50 beside it.
- 2026-12-28 E3CS's rate of selection is tested only from below. The paper takes the chance for the exact rate, but it draws stations one after another, and then the two differ: in the check, clients with an average chance of 0.485 were selected in 0.439 of the rounds, and those with 0.102 in 0.117.
- 2026-12-28 F3AST, equal scores: Ch3 and the paper do not say which station goes first when two have the same score, which happens in round 1 for stations with equally many training rows. Default used: station order. It draws no random number, and after one round the rates of the two differ.
- 2026-12-28 F3AST, a station that fails: it was selected, so its rate goes up as Eq 3.10 says, and it has no averaging weight. In the paper every selected client returns.
- 2026-12-28 F3AST, which rate weighs an update: the paper gives both (chapter 07, "Where Chapter 3 and the paper differ"). Default used: Eq 3.11, the rate before the round's update.
- 2026-12-28 Behind the floor: c(s, t) < rho x t is worked out in whole fractions, so a station with exactly the selections that are due is never behind because of rounding. The floors of Experiment 2 give the same answer either way.
- 2026-12-29 Validation check 3 (T-EXP-06). `ASSUMPTION`. Ch3 3.5.5 has the selection records examined, and the plan asks for zero rounds in which a checked-in station behind the floor was left out while at most K were behind. The check counts everything again from who was online and who was selected, and does not use the floor's own log. Added to the plan: with more than K behind, the K furthest behind have to be selected (3.4.5 says "furthest behind first"); the round table has to list the stations that the simulator drew as online; every round has K stations; the floor's log has to agree with the recount; and 12 records with a mistake put in on purpose have to be rejected. No limit had to be chosen, because every rule accepts 0 rounds.
- 2026-12-29 The order of the floor can hardly be seen in a real run. When more than K stations are behind under S2, all of them are nearly always equally far behind, so every order is right (1 round in 1,500 over ten seeds was different). The mistakes put in on purpose therefore include a made-up power cut: 15 stations are offline for 40 rounds and 8 of them come back for one round in between. After it, a wrong order shows in every scenario.
- 2026-12-30 Experiment 2, one choice over three mechanisms. Ch3 3.5 describes one mechanism. Default used: its rule over the feasible configurations of all three together, so the mechanism is chosen by the same measure as K and the floor. A choice within each mechanism first and then between the three best gives the same winner.
- 2026-12-30 Experiment 2, the lower target of 0.05. Ch3 3.5: "If no configuration satisfies the feasibility criterion". Default used: no configuration of any mechanism. A mechanism without a feasible configuration at 0.10 takes no part in the choice then, and T-exp2 says so.
- 2026-12-30 Experiment 2, equal means. Ch3 3.5 has no rule. Default used: the higher lowest participation rate (over all stations and seeds), because reaching every station is what the floor is for; then the smaller K, which costs fewer transfers; then the smaller floor, which changes the published mechanism less; then F3AST, RBCS-F, E3CS, the order of Ch3 3.2. No test record is involved. Two means over ten runs are hardly ever equal in 12 decimals, so this settles what almost never happens.
- 2026-12-30 Experiment 2, the edge of the grid. Ch3 3.5 says that the grid "may be extended by increments of 5 for K or 0.05". Default used: one step, for the winning mechanism only, with a complete new row or column of the grid. More steps would go towards selecting everybody, where selection no longer matters, and the other mechanisms cannot win any more: what is added can only raise the winner's own best. The number of steps is the setting `exp2.max_extensions`.
- 2026-12-30 Experiment 2, the target after it has dropped. When nothing reaches 0.10, the winner is chosen at 0.05, and if it lies on the edge, the grid grows. An added configuration could then reach 0.10. Default used, not decided by Yash: the target stays at 0.05 and 0.10 is not tried again. So one target holds for all configurations that are compared, and the added ones can only raise the winner's own best score. The case cannot come up with today's code and data, because F3AST with K = 10 and a floor of 0.10 reached 0.10 in all ten seeds in validation check 3.
- 2026-12-30 Experiment 2, how sure the winner is. The best of 39 configurations is partly the luckiest, as in the tuning. Default used: the rule stands whatever the distance to the next one, T-exp2 shows every interval, and no claim is made that the winner is better than a close second. Experiment 3 measures it again on the test months.
- 2026-12-30 Experiment 2, run ids: the grid and the rule of the choice say which runs there are and which one wins, and what one run does is in its other settings. Default used: they count with fixed values in the hash, or not at all when they are newer than the first runs, so another floor in the grid adds runs and repeats none. Every finished run keeps its id. `exp2.participation_target` still counts, because each run reports how many stations are below it.
- 2026-12-30 Experiment 2, which file Experiment 3 trusts. Not in the original plan. `results/exp2_choice.json` is compared with the experiment's own settings in `configs/` and not only with what it says itself, so a trial whose mark was removed is refused. Default used: another engine or another place for the logs is accepted, because neither changes a number, and the file names it (`without_effect`). What cannot be noticed is a file in which every number was changed to fit the others; the runs themselves would show it.
- 2026-12-30 Experiment 2, a second table. Not in the original plan. T-exp2-best has one row for the best configuration of each mechanism and says how far the winner is ahead of it, seed by seed, with a 95% interval. A row of T-exp2 has the spread of each configuration by itself, which is larger, because some seeds are harder for all of them. Default used: no p value, because Ch3 3.5.5 plans none for Experiment 2, and the winner was picked for its high score.
- 2026-12-30 Experiment 2, a broken floor. Default used: when the recount of any run finds a round in which the floor broke its rule, the experiment stops with an error and chooses nothing. It is a mistake in the code and no property of a configuration.
- 2026-12-30 Zero differences in the paired test: Ch3 3.5.5 names the Wilcoxon signed-rank test and not what happens to a seed under which both approaches score the same. Default used: it is left out before ranking, Wilcoxon's own rule and SciPy's default. It costs a pair, so the smallest p that is left goes from 0.00195 to 0.0039.
- 2026-12-30 Many equal pairs: Ch3 3.5.5 does not say what to report when most seeds give the same value on both sides, as the lowest participation did in a trial of Experiment 3. No significant p is possible then. Default used: with enough seeds the result is "no significant difference", with the number of equal pairs beside it, because the runs could have shown a difference and did not. "Cannot decide" is kept for too few seeds, too many tests or missing values. It is no proof that the two are equal: the interval of the mean difference stands beside it.
- 2026-12-30 Which measures get a p value (`stats.tested`): Ch3 3.5.5 asks for one correction within each experiment, and 3.5 names two measures for the outperform rule. With ten seeds a family can hold at most 25 tests. Default used: three measures in Experiment 1 (21 tests), the two of the rule in Experiment 3 (16 tests), none in Experiment 2, whose rule compares means. Settled for Experiment 3 on 2026-12-31: Yash approved the two measures (Q9). The list of Experiment 1 stays an assumption.
- 2026-12-30 Experiment 1 against S0 (Q10): no comparison is made before all runs of all scenarios are there, because a part of the tests would be corrected less than all of them.
- 2026-12-30 Added seeds: Ch3 3.4.10 and 3.5.5 plan ten seeds. A report with more counted as a full result, which was harmless while the tables had no p values. Now it is not: someone who adds seeds and looks each time will meet a significant result by luck sooner or later. Default used: only exactly the experiment's own seeds give a result and a tau, in any order; every other list makes a trial. The list comes from the experiment's settings, so the tuning keeps its three.
- 2026-12-30 Experiment 3 stays configurable. Yash (Dec 29): "Since we don't want to run the full run right now for experiment 3 make sure it is still configurable". The mechanism, K, the floor, the scenarios and the seeds are settings. Default used: Experiment 2's choice fills what is left open, a value given by hand wins over it, and every comparison with a hand-given value is marked as a trial, even when it equals the choice. `selection.mechanism`, `fl.K` and `selection.floor.rho` mean the same there and win too, also with a value that is the default anyway; two different values for one of the three stop the experiment. `ASSUMPTION` for how it works.
- 2026-12-30 Baseline runs of Experiment 1 in Experiment 3. The plan reuses them when Experiment 2 picks K = 10. Default used: a run counts when K is Experiment 1's own and its config hash is the same, so every other setting is the same too, and its data has to be today's. With only some of them finished, the others run in `runs/exp3/`. `ASSUMPTION` for the case of a part.
- 2026-12-30 Experiment 3, a comparison of a part: as with Experiment 1 against S0, nothing is tested before every scenario has both approaches under every seed. The tables of means and the figures are written from what is there. `ASSUMPTION`.
- 2026-12-30 Experiment 3, time to tau in the tables: the mean of one approach is over its runs that reached tau, and the difference is over the seeds under which both did. The two can therefore disagree. How many runs got there stands beside the mean and in F-6. `ASSUMPTION`; Ch3 does not say what happens with a run that never reaches tau.
- 2026-12-31 The completeness check, what "analysis refuses to run" means. Ch3 3.5.5: "Experimental results will be examined for completeness and consistency before statistical analysis." The plan says that analysis refuses to run until the check passes, and the reports already wrote what is there as a trial. Default used: the report makes the check itself. Damaged runs, and runs that are compared and met different conditions, stop it. With missing, incomplete or outdated runs it stays a trial, and no comparison is tested while a run is missing. So every result has a check behind it, and an early look stays possible. `ASSUMPTION`.
- 2026-12-31 The completeness check, which runs are paired. The plan names the online times and the station times. Default used: runs of one seed that differ only in the selection and in K must share both, and runs that may also differ in the scenario must share the station times. The first model is compared too, because Ch3 3.5.5 lets the seed decide it as well. The tiers come from the stations' records (Ch3 3.3.4), so all runs must have the same ones, whatever their seed. `ASSUMPTION`.
- 2026-12-31 The completeness check on a computer without the prepared data: the runs then have to have read the same build as each other, and the screen says that they could not be compared with today's data. Default used, so that run folders that were sent to someone else can be checked there. `ASSUMPTION`.
- 2026-12-31 The table of `results collect`: which columns it has is not in the plan. Default used: the settings that the experiment varies, all of `summary.json`, and codes for the conditions a run met. It is not in git, because one command makes it again. `ASSUMPTION`.
- 2027-01-02 A clean checkout. The plan asks for one in M7 and does not say what makes it unclean. Default used: a change under `docs`, `notebooks`, `presentation`, `results` or `thesis` does not, because no run reads those folders and every experiment writes its results there before the next one starts. Everything else that Git does not ignore counts, also a new file in the repository's own folder. `ASSUMPTION`.
- 2027-01-02 One experiment without its runs. The plan wants all result tables from one command and does not say what happens when some runs are missing. Default used: the other experiments are made, the missing one is named with the question it leaves open, and its results from before stay. Only a trial from before is written over. `ASSUMPTION`.
- 2027-01-02 When a number in `results/` matches the runs. CP7 says "match" and no more. Default used: the same text, or a number that differs by less than a billionth of itself or by no more than 1e-15 (the rounding of a zero); for a picture, every point within 2 of 255 steps of each colour. Two processors can differ in the last digits, and nobody can see or quote those. `ASSUMPTION`.
- 2027-01-02 Runs from several commits. M7 reruns everything from one clean checkout and does not say when two commits are still one. Default used: when a file under `src/ambagai/`, `configs/`, `pyproject.toml` or `uv.lock` differs between the commits of the runs, or this clone does not have them all, the check does not pass, although the numbers can match. Commits that differ in results or documents only are said and do not fail it. `ASSUMPTION`.
- 2027-01-02 Robustness, a difference of zero. Ch3 3.5.5 asks whether the direction stays the same, and zero has none. Default used: zero in the main run is "no direction", which is neither robust nor a flip; zero in a variant makes a finding not robust, and it is listed apart from the flips. Settled before any sensitivity run was there. `ASSUMPTION`.
- 2027-01-02 Robustness, a difference too small to matter. Ch3 3.5.5 has no smallest difference. Default used: none is added, so every sign counts. A limit would need one number for each measure, and nobody has given any. So "robust" is about the direction only: noise with the same sign everywhere is robust as well, which is likely, because the main run and the variants share their seeds (chapter 10 has the arithmetic). T-sens therefore shows every interval, and the list of flips says whether both leave out zero, which is no test. `ASSUMPTION`.
- 2027-01-02 Robustness, missing runs. Default used: a variant is compared only when all its runs are there, and a finding or a verdict is then "cannot tell" instead of robust. A flip in a variant that is complete stands, because no further run can take it back. `ASSUMPTION`.
- 2027-01-02 Robustness, the time to tau with fewer seeds. A seed under which one side never reached tau has no time and is left out of its pair, as in Experiment 3. Default used: the sign of the pairs that are left counts, even of a single one, because Ch3 3.5.5 asks for the direction and names no smallest number of seeds. T-sens shows the number of pairs wherever some are missing. `ASSUMPTION`.
- 2027-01-02 Robustness, verdicts that cannot be decided. Default used: such a verdict is neither the same as another one nor a change of it. It happens with two seeds, never with the ten seeds and 16 tests of the full sets. `ASSUMPTION`.
- 2027-01-02 Robustness, how the p values of the variants are corrected. Chapter 10 says "same as Exp 3 per variant". Default used: each variant is a repeat of Experiment 3 with its own 16 tests. All eight sets together would be 128 tests, and 128 x 0.00195 = 0.25, so nothing could ever be significant with ten seeds. `ASSUMPTION`.
- 2027-01-02 Sensitivity, tau under other labels (Q16). Ch3 3.5.5 does not say which threshold the surge variants use. Default used: tau is the baseline's under S0 with the same labels, because a score under other labels does not compare with the main tau. It is made at K = 10, as the main one, also when Experiment 2 picks another K; the two variants then have 10 more runs each. It is worked out from the runs every time and kept in no file, so it cannot be out of date. The other five variants have the main labels and use `results/tau.json`. `ASSUMPTION`.
- 2027-01-02 Sensitivity, the tiers of `random_tiers`. Ch3 3.5.5 asks for a random assignment. Default used: a new one for every seed, in the sizes of the main run, drawn by the seed's own stream, so both approaches have the same tiers. The report allows other tiers between seeds only there, and not between the two runs of a pair. What is a count of a fixed tier in Experiment 3, the stations that lack a level, is a mean over the seeds. `ASSUMPTION`.
- 2027-01-02 Sensitivity, no figures. The plan names one table as the output and no figure. Default used: a variant gives the tables of Experiment 3 and no figures, because the question is whether a direction stays, and a figure by tier or by station has no meaning where a station's tier changes with the seed. `ASSUMPTION`.
- 2027-01-02 Sensitivity, what "late" counts in T-late. The plan asks how often selected stations were late. Default used: the share of all places given to a station in a run, so late, offline and in time make 1 together; a station that is offline is not late. The share of all stations, selected or not, stands beside it, to compare with `docs/thesis-additions/noisy-sensitivity-run.md`. `ASSUMPTION`.
- 2027-01-02 Sensitivity, when `results all` and `results verify` ask for the variants. The plan does not say. Default used: not before one of them has a run, so that the full sets of Experiments 1 to 3 can be closed first; then all seven, because a finding is only robust when all seven agree. `ASSUMPTION`.
- 2027-01-02 Sensitivity, one version of the code. M7 asks it of Experiments 1 to 3. Default used: the variants too, because each is held against Experiment 3. `results verify` looks at all ten together. `ASSUMPTION`.
- 2027-01-02 Robustness table, what stands in a cell. Chapter 11 asks for "sign and significance". Default used: the difference with its sign and 95% interval, the number of pairs where a seed is missing, and what the test found for the two tested measures. A sign without its interval would look surer than it is. `ASSUMPTION`.
- 2027-01-02 Robustness table, a variant that differs in more than its change. The plan does not expect one. Default used: it is not compared, and its column says "cannot be used" with the settings that differ. Compared are the settings written down by the runs, and the data behind them, which may be another build only when the variant changes the labels. `ASSUMPTION`.
- 2027-01-02 Robustness table, variants that cannot disagree. Ch3 3.5.5 counts every sensitivity configuration, and some of them cannot change some measures (chapter 11, "Which variant can disagree"). Default used: the rule stays as it is, and the table names every variant with the main run's value in all seeds, so nobody takes that agreement for robustness. Values count as the same when they differ by less than a billionth. `ASSUMPTION`.
- 2027-01-02 Robustness table, a mean and a test that point in opposite directions. The rule goes by the mean and the test by ranks. Default used: the direction is that of the mean everywhere, and the cell says that the test points the other way. `ASSUMPTION`.
