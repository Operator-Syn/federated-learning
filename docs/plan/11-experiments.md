# 11. Experiments, Validation Checks and Sensitivity (module `experiments`)

Source: Ch3 3.4.10, 3.5, 3.5.5. Everything is fixed across experiments except what each one varies:
prepared data, splits, model, local training settings and software stay the same (Ch3 3.5).

## Order of work

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    DATA["Prepare the data<br/>ambagai data build"]
    TUNE["Tuning, 324 runs<br/>ambagai exp tuning"]
    BASE(["Model, E, learning rate and window<br/>fixed in configs/base.yaml"])
    PILOT["Are 150 rounds enough? 10 runs<br/>ambagai exp pilot"]
    CHECK12["Validation checks 1 and 2"]
    EXP1["Experiment 1, 80 runs<br/>ambagai exp exp1"]
    TAU(["Threshold tau<br/>results/tau.json"])
    BUILD["Adapted mechanism and floor,<br/>validation checks 3 and 4"]
    EXP2["Pilot of Experiment 2, then<br/>Experiment 2: K and the floor"]
    EXP3["Experiment 3<br/>baseline against adapted"]
    SENS["Sensitivity runs"]

    DATA --> TUNE
    TUNE --> BASE
    BASE --> PILOT
    PILOT --> CHECK12
    CHECK12 --> EXP1
    EXP1 --> TAU
    CHECK12 --> BUILD
    BUILD --> EXP2
    EXP2 --> EXP3
    TAU --> EXP3
    EXP3 --> SENS

    classDef planned stroke-dasharray:5 4
    class BUILD,EXP2,EXP3,SENS planned
```

Read it from the top. A box uses the results of the boxes that point to it. The dashed boxes are not built yet (M5, M6
and M8). Tuning, freezing and the median bandwidth are described in [08](08-models-and-training.md), "Tuning".

## Running an experiment

### What the planner does with every run

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    START(["ambagai exp exp1"])
    LIST["List every condition and seed<br/>experiments/planner.py"]
    LOOK{"What is in the<br/>run's folder?"}
    ASIDE["Move the folder aside,<br/>nothing is deleted"]
    RUN["Do the run, several side by side<br/>experiments/processes.py"]
    ALL{"All runs<br/>finished?"}
    OPEN(["Not finished: the same<br/>command goes on from here"])
    REAL{"Own settings,<br/>all seeds?"}
    TAU(["results/tau.json"])
    TRIAL(["Trial: no tau, and never<br/>shown as a result"])
    DATA(["Stop: made from other<br/>prepared data"])

    START --> LIST
    LIST --> LOOK
    LOOK -->|"nothing yet"| RUN
    LOOK -->|"finished"| ALL
    LOOK -->|"damaged, or skipped a station"| ASIDE
    LOOK -->|"other data"| DATA
    ASIDE --> RUN
    RUN --> ALL
    ALL -->|"no, after a second try"| OPEN
    OPEN --> START
    ALL -->|"yes"| REAL
    REAL -->|"yes"| TAU
    REAL -->|"no"| TRIAL

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class ASIDE,TRIAL later
```

Follow one run from the top. It does not matter why the command was stopped: when it starts again it looks at every
folder first, keeps the finished runs and does the others (`experiments/runner.py`, `experiments/run_state.py`). A run
that was stopped half way starts again from its first round. Yellow marks what the original plan did not have. Tuning
and pilot use the same planner and write their own tables instead of tau.

```bash
uv run ambagai exp tuning --dry-run     # list the conditions and how many of their runs are done
uv run ambagai exp tuning --workers 3   # run what is missing, three runs at a time
uv run ambagai exp tuning --freeze      # also fix what it chose in configs/base.yaml and docs/decisions.md
```

- **Stopping:** the same command goes on where it was, after Ctrl+C, a crash or a power cut. A finished run is
  never repeated, and two of the same command cannot run at once.
- **What counts as finished:** a run folder without the prefix `unfinished_`, whose files can all be read and fit each
  other, whose config hash is the job's, and which used the prepared data that is there now. The hashes of the saved
  settings and of the final model are worked out again. The rounds, the stations online, the stations that
  returned, the failures, the tiers and the deadline are compared with the other files.
- **A damaged folder** is renamed to `damaged_seed_<k>_<n>` and its run is repeated. So is a run that
  went on without a station after errors (`skipped_station_seed_<k>_<n>`). The log names the damaged file.
- **Other data:** a run made with another build of the data stops the plan. Whether to keep it is a decision for a person.
- **A run that fails** gets one more try after the others. If it fails again, the experiment is not concluded:
  no table is written and the message names the run. Five failures in a row stop the plan at once.
- **How many at once:** as many as the real cores less one and the free memory allow, 2.2 GB for a run on Flower and 1 GB on
  native. Each gets one worker (`engine.workers`). Measured on 4 cores with Flower: four runs take 62 seconds side by side with one
  worker each, 87 seconds two at a time, and about 160 seconds one after another. The models are the same. `--workers` sets another number.
- **Before each run** the plan checks that 300 MB are free on the disk.
- **Two input windows:** data for other settings than those in `data/processed` is built by itself under
  `data/variants/<hash>/`.
- **A trial:** with `--set` for anything but `engine.*`, `log.*` and seeds beyond the ten planned ones, the tables are marked as a trial and go to
  `results/<name>/trial/`, nothing can be frozen, and Experiment 1 gives no tau.
- **The full sets** run on Yash's laptop, by the steps in `docs/run-experiments.md`.

The exit status is 0 when the experiment is concluded, 5 when it is not finished, 3 for missing data and 2 for a wrong option.

## Tuning (Ch3 3.4.10)

- Baseline, S0, K = 10, T = 150, tuning seeds (`ASSUMPTION` 3).
- Grid: E {1, 2, 5}; lr {0.1, 0.01, 0.001}; hidden layers (`ASSUMPTION` MLP {32/16, 64/32, 128/64}, LSTM {16, 32, 64});
  window {3, 6}. 108 combinations, 324 runs. Rule, ties and how to read small differences: chapter 08, "Tuning".
- Choose by mean final overall validation BA. Freeze the result into `configs/base.yaml` and record it in
  `docs/decisions.md`. Model option (MLP or LSTM) is compared the same way. Table: T-tune.
- The runs use the native engine (`configs/experiments/tuning.yaml`, and `pilot.yaml` for the pilot). It is twice as fast as Flower on one core per run, and
  both end at the same models. The experiments run on Flower (Yash, Dec 27).
- The median bandwidth follows from the chosen model and E (T-EXP-02b, formula under Q7 in chapter 15), rounded to three
  digits. The pilot
  and Experiment 1 do not start while it is still the placeholder 1.0.

## Pilot runs (two separate pilots)

Ch3 names two pilots, and they are run at different points.

### T pilot (Ch3 3.4.10), milestone M4

- Baseline only, S0 (every station available), K = 10, 10 seeds. It does not need the adapted mechanism.
- Check whether validation BA is still rising at round 150 (`ASSUMPTION` rule: the mean validation BA over
  rounds 141 to 150 exceeds the mean over rounds 126 to 135 by more than 0.005). If so, raise T (for example
  to 200, then 300) and rerun the pilot. Record the final T. The T found here is used by every later run,
  both approaches included. The two means are taken over the 10 seeds together.
- The keys are `exp.pilot_rule.*`. At another T the two stretches move with it: the last 10 rounds against the
  10 that end 15 rounds earlier. If the score still rises at 300, no T is fixed and Yash decides. Table: T-pilot.

### Experiment 2 pilot (Ch3 3.5, Experiment 2), milestone M6

- Adapted mechanism with the floor, S2, starting at K = 10 and rho = 0.10 (Ch3 3.5: "Pilot runs will begin
  with K = 10 and rho = 0.10"), 10 seeds, T from the T pilot.
- Runs only after M5 (mechanism, floor, validation checks 3 and 4).
- Purpose: confirm the Exp 2 pipeline end to end (feasibility check against the participation target,
  floor slot share, floor violations) before the full 13-configuration grid. Its runs are the
  (K = 10, rho = 0.10) cell of the grid, so the planner reuses them rather than running that cell twice.

## Validation checks (Ch3 3.5.5), all before any comparison

| Check | What | Pass rule (`ASSUMPTION` thresholds) | Output |
|---|---|---|---|
| 1 | Federated training under S0 with all 47 stations selected every round (baseline, K = 47) vs centralized training, same model, pooled training records | Final overall validation BA within 0.05 of the centralized run (mean over seeds); larger gaps are investigated and explained in the log | `results/validation/check1.md`, curves of both |
| 2 | Observed availability rate per station vs assigned probability, every scenario | Over 10,000 independent rounds (190,000 under S3): every station within 3.9 standard errors of its assigned p; tier averages within 0.01; mean outage length per tier within 10% of L; the spread of the number of stations online within 5% of that of independent stations; every generator that is wrong on purpose rejected. The first wording, a 99% binomial interval per station, rejects correct code and is shown beside it (chapter 15) | `check2.md`, `check2.csv`, `check2.png` in `results/validation/` |
| 3 | Floor rule in the adapted mechanism's selection records | Zero rounds where a checked-in station with c < rho t was left out while the floor set had at most K members; report rounds with more than K behind and the floor slot share | `check3.md` |
| 4 | Mechanism behaves as its reference study describes, under controlled conditions | F3AST: with rho = 0, the rate estimates track realized selection frequencies, low-rate stations get larger aggregation weights, and the toy setting from Ribero et al. (2023) shows the expected pattern (transcribe the setting from the paper); RBCS-F and E3CS: their published guarantees (queue-backed long-term rate, minimum probability) hold on synthetic availability | `check4.md` |

These checks confirm the implementation, not the real stations' computing and connectivity (Ch3 3.5.5).

### How check 2 decides

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    DRAW["Draw 8 scenarios for 10,000 rounds<br/>or more, with the simulator's code"]
    WRONG["Draw 12 versions that are<br/>wrong on purpose<br/>experiments/check2/wrong.py"]
    MEASURE["Compare with Table 3.2<br/>experiments/check2/measure.py"]
    PLANNED["Each tier within 0.01<br/>Mean outage, Eq 3.5, within 10%"]
    ADDED["Chances exactly as in Table 3.2<br/>Each station: 3.9 standard errors<br/>Spread of number online within 5%"]
    CAUGHT["All 12 wrong versions rejected"]
    ALL{"Do all six<br/>rules hold?"}
    PASS(["Passed<br/>results/validation/check2.md"])
    FAIL(["FAILED, exit status 4,<br/>with the same report"])

    DRAW --> MEASURE
    WRONG --> MEASURE
    MEASURE --> PLANNED
    MEASURE --> ADDED
    MEASURE --> CAUGHT
    PLANNED --> ALL
    ADDED --> ALL
    CAUGHT --> ALL
    ALL -->|"yes"| PASS
    ALL -->|"no"| FAIL

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class WRONG,ADDED,CAUGHT later
```

Read it from the top; the command is `ambagai validate check2`. The three boxes in the middle hold the six rules, each
with the largest difference it accepts. The yellow boxes are not in the original plan: its limit per station rejected
correct code, and nothing would have noticed stations that go offline together
([15](15-assumptions-and-open-questions.md), entries of 2026-12-27 on validation check 2).

## Experiment 1: baseline under intermittent connectivity (RQ3, SO4(a))

- Approach: baseline. Scenarios: S0, S1, S2, S3, S4 at 0.1, 0.3, 0.5, 0.7. K = 10, T as fixed. 10 seeds. Engine: Flower (Yash,
  Dec 27).
- Outputs: participation table (min u, mean u per tier, stations below 0.10), overall test BA, station BA
  per tier, round duration, validation curves per scenario.
- The S0 runs give BA_base and tau (`results/tau.json`), written when all 80 runs are finished.
- `ambagai results report --experiment exp1` writes T-exp1, T-exp1-tiers, F-1, F-2 and F-3 from the finished runs.
  It shows means with intervals and no p values; the paired comparison with S0 is part of the statistics (M6).

## Experiment 2: configuration of the adapted mechanism (RQ4, SO4(b))

- Approach: adapted mechanism with floor. Scenario: S2. Grid K {5, 10, 15} x rho {0, 0.05, 0.10, 0.15, 0.20}.
- Exclude configurations with rho > K / 47 (K = 5 allows rho up to 0.106, so 0.15 and 0.20 drop): 13 configurations.
- Feasible: every station's successful participation rate u(s) is at or above the participation target of
  0.10 in every one of the 10 seeds. Any station below 0.10 in any seed makes it infeasible. `ASSUMPTION`:
  Ch3 3.5 states the target but not "in every seed"; this follows Yash's Dec 20 answer until Ch3 says so.
- Choose the feasible configuration with the highest mean overall validation BA. Test records are not used.
- No feasible configuration: lower the participation target to 0.05 and choose again.
- Chosen configuration on the grid edge (K = 5 or 15, rho = 0 or 0.20): extend the grid by 5 for K or 0.05
  for rho in that direction and rerun those cells.
- Also report: rounds where an available behind station was not selected (especially when more than K were
  behind), and the share of slots filled through the floor.
- Outputs: 13-row table (K, rho, mean val BA with CI, min u, feasible yes or no, floor slot share), heat
  maps of val BA and min u over (K, rho), the chosen configuration in `results/exp2_choice.json`.

## Experiment 3: adapted mechanism vs baseline (RQ5, SO4(c))

- Both approaches, chosen (K, rho) for the adapted mechanism (the baseline uses the same K, Ch3 3.4.2).
- Baseline runs: if Experiment 2 picks K = 10, reuse the Experiment 1 baseline runs (same seeds, scenarios,
  T and settings). If it picks any other K (5, 15, or a grid extension), rerun the baseline at that K for
  all 8 scenario conditions and 10 seeds (80 runs) and use those; the planner checks that the baseline's
  K equals the chosen K before any paired test. tau stays as computed from the Experiment 1 S0 baseline
  (Eq 3.19) whichever K is chosen.
- Scenarios S0, S1, S2, S3, S4 at 0.1, 0.3, 0.5, 0.7. In S4 rho stays at the Exp 2 value (Ch3 3.3.4); the
  floor cannot be met by stations available less than rho of the time, and this is reported, not treated as a failure.
- Identical availability, speeds, bandwidths, initial model and training settings within each seed.
- Outputs: per scenario, mean with CI for each metric and approach (participation, overall and station-level
  BA, time to tau, round duration from Eq 3.20), the paired difference, Wilcoxon p, Holm adjusted p, and the
  outperform verdict (min participation significantly higher and overall BA not significantly lower); the
  connectivity level in S4 where the approaches separate.

## Sensitivity (Ch3 3.5.5)

These runs check whether the answer to RQ5 holds. Repeat Experiment 3, changing one thing at a time:

| Variant | Change | Note |
|---|---|---|
| `surge13` | `labels.upper_ratio = 1.3` | relabels the data (same 6-month and not-supplied rules); new features and class weights; tau recomputed from a baseline S0 run under the same labels (`ASSUMPTION`) |
| `surge20` | `labels.upper_ratio = 2.0` | as above |
| `random_tiers` | `tiers.assignment = random` | tier membership shuffled per seed |
| `deadline_short` | `timing.deadline_scale = 0.5` | |
| `deadline_long` | `timing.deadline_scale = 1.5` | |
| `round_noise_low` | `timing.per_round_jitter = 0.2`, `timing.timeout_reachable = true` | station speeds change every round and late updates are dropped (chapter 06, "Noise between rounds"); level `ASSUMPTION` |
| `round_noise_high` | `timing.per_round_jitter = 0.5`, `timing.timeout_reachable = true` | as above |

The two noise variants change two settings, because they stand for one thing: a deployment where speeds vary
and the server does not wait. Report how often selected stations were late (`timeouts` in `rounds.parquet`).

A finding is robust when the sign of the adapted-minus-baseline difference matches the main run in every
variant; also report whether the outperform verdict per scenario stays the same. Output one robustness table: rows = metric x scenario, columns = main and each variant, cells =
sign and significance.

## Result tables and figures (Ch3 3.5.5: comparative tables, participation plots, station-level BA distributions, validation BA curves)

| ID | Content |
|---|---|
| T-data-1 | Prepared dataset summary (Table 3.1 figures) |
| T-data-2 | Class shares per split; excluded observations per split by reason |
| T-data-3 | Client characterization (47 rows): registered patient counts, demand-level frequencies, months without allocation (RQ2) |
| T-tier | Tiers with zero shares and S2 probabilities |
| T-tune | Tuning grid results |
| T-val | Validation checks 1 to 4 |
| T-exp1 | Baseline participation, BA and round duration per scenario |
| T-exp1-tiers | Baseline per scenario and tier: mean station BA beside the stations that lack a level and the recall of each level |
| T-exp2 | 13 configurations with feasibility (participation target 0.10, every seed as an `ASSUMPTION`) and choice |
| T-exp3 | Paired comparison per scenario with Wilcoxon and Holm |
| T-sens | Robustness table |
| F-1 | Validation BA curves per round, both approaches, per scenario (mean with CI band) |
| F-2 | Participation per station (sorted bars, coloured by tier), both approaches |
| F-3 | Station-level BA distributions per tier (box or strip plots) |
| F-4 | Exp 2 heat maps over (K, rho) |
| F-5 | S4 sweep: metric against low-tier availability, both approaches |
| F-6 | Time to threshold and round duration per scenario |
