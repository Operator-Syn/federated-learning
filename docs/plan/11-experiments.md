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
    CHECK12["Validation checks 1 and 2<br/>ambagai validate check1, check2"]
    EXP1["Experiment 1, 80 runs<br/>ambagai exp exp1"]
    TAU(["Threshold tau<br/>results/tau.json"])
    BUILD["Three mechanisms and the floor,<br/>validation checks 3 and 4"]
    EXP2["Experiment 2, 390 runs, pilot first<br/>ambagai exp exp2"]
    BEST(["Best mechanism, K and floor<br/>results/exp2_choice.json"])
    EXP3["Experiment 3, adapted against<br/>baseline: ambagai exp exp3"]
    SENS["Sensitivity runs: Experiment 3<br/>again, in seven variants"]

    DATA --> TUNE
    TUNE --> BASE
    BASE --> PILOT
    PILOT --> CHECK12
    CHECK12 --> EXP1
    EXP1 --> TAU
    CHECK12 --> BUILD
    BUILD --> EXP2
    EXP2 --> BEST
    BEST --> EXP3
    TAU --> EXP3
    EXP3 --> SENS

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class EXP2,BEST,SENS later
```

Read it from the top. A box uses the results of the boxes that point to it. The yellow boxes hold something newer than the original plan: Experiment 2 runs all three mechanisms and also chooses
between them (Yash, Dec 29), and two of the seven sensitivity variants have station speeds that change every round
(Yash, Dec 26). Tuning, freezing and the
median bandwidth are described in [08](08-models-and-training.md), "Tuning".

## Running an experiment

### What the planner does with every run

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    START(["ambagai exp exp1"])
    LIST["List every condition and seed<br/>experiments/planner.py"]
    LOOK{"What is in the<br/>run's folder?"}
    ASIDE["Move the folder aside,<br/>nothing is deleted"]
    RUN["Do the run, or go on with a stopped<br/>one: experiments/processes.py"]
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
that was stopped half way goes on from its last saved round ([09](09-fl-engine.md#saved-points-of-a-run)). Yellow marks
what the original plan did not have.

The other experiments use the same planner and end in another file instead of tau: tuning and pilot with their tables,
Experiment 2 with `results/exp2_choice.json`, and Experiment 3 with its report. Before tau or the choice is written, runs that
are compared must have met the same conditions ([12](12-logging-outputs-reporting.md#completeness-check-ch3-355)).

```bash
uv run ambagai exp tuning --dry-run     # list the conditions and how many of their runs are done
uv run ambagai exp tuning --workers 3   # run what is missing, three runs at a time
uv run ambagai exp tuning --freeze      # also fix what it chose in configs/base.yaml and docs/decisions.md
```

- **Stopping:** the same command goes on where it was, after Ctrl+C, a crash or a power cut. A finished run is
  never repeated, a run that was in the middle goes on from its last saved point (chapter 09, "Saved points of a run"),
  and two of the same command cannot run at once.
- **What counts as finished:** a run folder without the prefix `unfinished_`, whose files can all be read and fit each
  other, whose config hash is the job's, and which used the prepared data that is there now. The hashes of the saved
  settings and of the final model are worked out again. The rounds, the stations online, the stations that
  returned, the failures, the tiers and the deadline are compared with the other files.
- **A damaged folder** is renamed to `damaged_seed_<k>_<n>` and its run is repeated. So is a run that
  went on without a station after errors (`skipped_station_seed_<k>_<n>`). The log names the damaged file.
- **Other data:** a run made with another build of the data stops the plan. Whether to keep it is a decision for a person.
- **A run that fails** gets one more try after the others, which goes on from the last saved point. If it fails again, the experiment is not concluded:
  no table is written and the message names the run. Five failures in a row stop the plan at once.
- **How many at once:** as many as the real cores less one and the free memory allow, 2.2 GB for a run on Flower and 1 GB on
  native. Each gets one worker (`engine.workers`). Measured on 4 cores with Flower: four runs take 62 seconds side by side with one
  worker each, 87 seconds two at a time, and about 160 seconds one after another. The models are the same. `--workers` sets another number.
- **Before each run** the plan checks that 300 MB are free on the disk.
- **Two input windows:** data for other settings than those in `data/processed` is built by itself under
  `data/variants/<hash>/`.
- **A trial:** with `--set` for anything but `engine.*` and `log.*`, the tables are marked as a trial and go to
  `results/<name>/trial/`. Other seeds than the experiment's own count too, also a longer list. Then nothing can be frozen,
  and Experiment 1 gives no tau.
- **The full sets** run on Yash's laptop after all milestones, by the steps in `docs/run-experiments.md`.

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

- Each of the three adapted mechanisms with the floor, S2, starting at K = 10 and rho = 0.10 (Ch3 3.5: "Pilot runs will
  begin with K = 10 and rho = 0.10"), 10 seeds, T from the T pilot: 30 runs.
- Runs only after M5 (mechanism, floor, validation checks 3 and 4).
- Purpose: confirm the Exp 2 pipeline end to end (feasibility check against the participation target,
  floor slot share, floor violations) before the rest of the 39 configurations. Its runs are the
  (K = 10, rho = 0.10) cell of each mechanism's grid, so the planner reuses them rather than running those cells twice.

## Validation checks (Ch3 3.5.5), all before any comparison

| Check | What | Pass rule (`ASSUMPTION` thresholds) | Output |
|---|---|---|---|
| 1 | Federated training under S0 with all 47 stations selected every round (baseline, K = 47) vs centralized training, same model, pooled training records | Final overall validation BA within 0.05 of the centralized run after equally many training steps (mean over seeds). The first wording let the centralized model train for equally many passes, 300, after which it has overfitted; that comparison is shown beside it (Yash, Dec 27; chapter 15). All 47 stations averaged in every round. With one step per station the averaged model equals the pooled one up to rounding, and three wrong averages do not. Larger gaps are explained in the report | `check1.md`, `check1.csv`, `check1_curves.csv`, `check1.png`, `check1_training.png`, `check1.meta.json` in `results/validation/` |
| 2 | Observed availability rate per station vs assigned probability, every scenario | Over 10,000 independent rounds (190,000 under S3): every station within 3.9 standard errors of its assigned p; tier averages within 0.01; mean outage length per tier within 10% of L; the spread of the number of stations online within 5% of that of independent stations; every generator that is wrong on purpose rejected. The first wording, a 99% binomial interval per station, rejects correct code and is shown beside it (chapter 15) | `check2.md`, `check2.csv`, `check2.png` in `results/validation/` |
| 3 | Floor rule in the adapted mechanism's selection records | Worked out again from `rounds.parquet` and `availability.npy`, in every round of every seed: zero rounds where a checked-in station with c < rho t was left out while the floor set had at most K members; with more than K behind, the K furthest behind are selected; the round table lists who was really online; K stations per round; the floor's own log says the same. Every floor that is wrong on purpose rejected. Reported and not judged: rounds with more than K behind and the floor slot share | `check3.md`, `check3.csv`, `check3.png`, `check3.meta.json` in `results/validation/` |
| 4 | Mechanism behaves as its reference study describes, under controlled conditions | F3AST: with rho = 0, the rate estimates track realized selection frequencies, low-rate stations get larger aggregation weights, and the toy setting from Ribero et al. (2023) shows the expected pattern (transcribe the setting from the paper); RBCS-F and E3CS: their published guarantees (queue-backed long-term rate, minimum probability) hold on synthetic availability. Nineteen rules in all, and 19 broken versions that have to be rejected; see "How check 4 decides" | `check4.md`, `check4.csv`, `check4.png` in `results/validation/` |

These checks confirm the implementation, not the real stations' computing and connectivity (Ch3 3.5.5).

### How check 1 decides

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    KNOWN["Play 20 rounds whose answer is known<br/>experiments/check1/exact.py"]
    FED["Federated: S0, all 47 stations,<br/>10 seeds, 150 rounds"]
    POOL["Pooled: one model on all records,<br/>10 seeds, 300 passes<br/>training/centralized.py"]
    STEPS["Its score after as many training<br/>steps as the federated model<br/>experiments/check1/effort.py"]
    RIGHT["Averaged model is the pooled one,<br/>3 wrong averages are noticed"]
    EVERY["All 47 stations averaged<br/>in every round"]
    GAP["Validation scores within 0.05,<br/>mean over the seeds"]
    ALL{"Do all four<br/>rules hold?"}
    PASS(["Passed<br/>results/validation/check1.md"])
    FAIL(["FAILED, exit status 4,<br/>with the same report"])

    KNOWN --> RIGHT
    FED --> EVERY
    FED --> GAP
    POOL --> STEPS
    STEPS --> GAP
    RIGHT --> ALL
    EVERY --> ALL
    GAP --> ALL
    ALL -->|"yes"| PASS
    ALL -->|"no"| FAIL

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class KNOWN,RIGHT,STEPS,EVERY later
```

Read it from the top; the command is `ambagai validate check1`. The first box on the way to the rules holds two of them.
The original plan compared the scores after 300 passes. By then the pooled model has overfitted, so Yash
chose equal training steps, and the other gap is shown beside it. The reasons, with the arithmetic, are in
[the text for the thesis](../thesis-additions/validation-checks.md) and in
[15](15-assumptions-and-open-questions.md), "Checks 1 and 2 beside the original plan".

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

### How check 3 decides

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    RUNS(["10 runs with a floor<br/>runs/validation_check3/"])
    ONLINE["Who was online<br/>availability.npy"]
    CHOSEN["Who was selected<br/>rounds.parquet"]
    AGAIN["Count again who was behind<br/>metrics/floor_audit.py"]
    WRONG["12 records with a mistake<br/>put in on purpose<br/>experiments/check3/wrong.py"]
    PLANNED["Nobody behind is left out<br/>while there is room"]
    ADDED["Too many behind: furthest first<br/>Tables: who was online, K stations<br/>The floor's log says the same"]
    CAUGHT["All 12 mistakes rejected,<br/>the right floor accepted"]
    ALL{"Do all six<br/>rules hold?"}
    PASS(["Passed<br/>results/validation/check3.md"])
    FAIL(["FAILED, exit status 4,<br/>with the same report"])

    RUNS --> ONLINE
    RUNS --> CHOSEN
    ONLINE --> AGAIN
    CHOSEN --> AGAIN
    ONLINE --> WRONG
    WRONG --> AGAIN
    AGAIN --> PLANNED
    AGAIN --> ADDED
    AGAIN --> CAUGHT
    PLANNED --> ALL
    ADDED --> ALL
    CAUGHT --> ALL
    ALL -->|"yes"| PASS
    ALL -->|"no"| FAIL

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class WRONG,ADDED,CAUGHT later
```

Read it from the top; the command is `ambagai validate check3`. The check does its runs, or uses the finished ones again,
and then ignores what the floor said about itself. It counts every station's selections, works out who was behind in every
round, and compares that with who was selected. Only the rule on the log uses the floor's own words. The yellow boxes are
not in the original plan ([15](15-assumptions-and-open-questions.md), entry of 2026-12-29 on validation check 3).

### Running checks 1, 2 and 3

All need `ambagai data build` once. From the repository folder:

```bash
uv run ambagai validate check1    # 10 federated runs and 10 pooled trainings
uv run ambagai validate check2    # draws only, no training
uv run ambagai validate check3    # 10 runs of the adapted mechanism with a floor of 0.10
```

| Command | On 4 cores |
|---|---|
| `validate check1 --workers 4`, all 10 seeds on Flower, the default engine | about 9 minutes |
| `validate check1 --seed 0`, a small version with one seed | about 3 minutes |
| `validate check2` | about 10 seconds |
| `validate check3 --workers 4`, all 10 seeds on Flower | about 4 minutes; 10 seconds when the runs are finished |

`--workers` says how many trainings run at once. Without it the cores and the free memory decide, and one core stays
free for other work. With `--set engine.name=native` it runs without Flower. All 10 seeds ended at the same models on both
engines, with the tuned settings and all 47 stations, so the scores are the same. A check that is stopped goes on where
it was when the same command is given again. The small version is a trial: it writes
`check1_trial.*` and leaves the real report alone.

Check 3 uses the mechanism of `configs/experiments/validation_check3.yaml`, F3AST. Another one can be tried with
`--set selection.mechanism=rbcs_f` or `e3cs`; that is a trial too. The floor is the same code around all three, and every run of
Experiment 2 counts its floor again in the same way (`floor_violations`), so RBCS-F and E3CS are checked there in every run.

### How check 4 decides

Check 4 needs no data and takes about 40 seconds:

```bash
uv run ambagai validate check4
```

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    STAGE["Made-up stations, online at random<br/>experiments/check4/stages.py"]
    OURS["The simulator's F3AST,<br/>RBCS-F and E3CS"]
    BROKEN["19 versions that are<br/>wrong on purpose<br/>experiments/check4/faults.py"]
    PLAY["Play thousands of rounds,<br/>without training<br/>experiments/check4/play.py"]
    PAPER["The papers' equations,<br/>written a second time<br/>experiments/check4/paper.py"]
    EXACT["Every round: same rate, queue<br/>or chance, choice and weights"]
    LONG["In the long run: the paper's<br/>rates, promise and figure"]
    CAUGHT["All 19 broken versions rejected"]
    ALL{"Do all 20<br/>rules hold?"}
    PASS(["Passed<br/>results/validation/check4.md"])
    FAIL(["FAILED, exit status 4,<br/>with the same report"])

    STAGE --> PLAY
    OURS --> PLAY
    BROKEN --> PLAY
    PLAY --> EXACT
    PAPER --> EXACT
    PLAY --> LONG
    PLAY --> CAUGHT
    EXACT --> ALL
    LONG --> ALL
    CAUGHT --> ALL
    ALL -->|"yes"| PASS
    ALL -->|"no"| FAIL

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class BROKEN,CAUGHT,PAPER,EXACT later
```

The yellow boxes were added after the original plan. Every mechanism plays the clients of its own paper and 47 made-up
stations with the chances of S2 and the study's settings, always without the floor:

| Mechanism | Made-up clients | The same as its equations in every round | Where it has to end |
|---|---|---|---|
| F3AST | 2 clients online in 37.5 and 80% of 20,000 rounds, one place (p. 1 and 2) | rate, choice, weight = data share / rate, and a lower rate always weighs more | selected in 0.375 and 0.5 of the rounds; on the 47 stations the estimated rate is the real share |
| RBCS-F | 40 clients in four speeds, 8 places, online in 80% of 3,000 rounds, V = 5 and 50 (p. 9) | queue, cheapest group, weight = share of the returned rows | every station gets its promised share with V = 5; the queues level off; the larger V gives shorter rounds and longer queues |
| E3CS | 100 clients that succeed in 10, 30, 60 and 90% of 2,500 rounds, 20 places (p. 11) | chance, minimum, K stations drawn, weight = share of all rows with the old model for the rest | selected at least as often as the minimum chance; the most reliable first; 65% successes, as in Fig 4 (p. 12) |

- **Chance and share are not the same under E3CS.** Stations are drawn one after another, so a small chance is drawn a
  little more often than it says and a large one less often. The chances are tested exactly and the shares only from below.
- **The promise of RBCS-F needs time.** With V = 50 some slow clients are far below it after 3,000 rounds, as the paper
  warns (section 5.2.2, p. 8). This is shown in the report and not judged.
- **These are no results of the study.** The stations are made up, and no model is trained.

## Experiment 1: baseline under intermittent connectivity (RQ3, SO4(a))

- Approach: baseline. Scenarios: S0, S1, S2, S3, S4 at 0.1, 0.3, 0.5, 0.7. K = 10, T as fixed. 10 seeds. Engine: Flower (Yash,
  Dec 27).
- Outputs: participation table (min u, mean u per tier, stations below 0.10), overall test BA, station BA
  per tier, round duration, validation curves per scenario.
- The S0 runs give BA_base and tau (`results/tau.json`), written when all 80 runs are finished.
- `ambagai results report --experiment exp1` writes T-exp1, T-exp1-tiers, T-exp1-paired, F-1, F-2 and F-3 from the
  finished runs.
- T-exp1-paired compares each of the seven other scenarios with S0, seed by seed, on overall test BA, min u and the
  low-tier mean BA: 21 tests, corrected together (chapter 10, "Statistics"). While a run is missing, the file says which
  one instead: fewer tests would be corrected less, and their p values would look too good.

## Experiment 2: configuration of the adapted mechanism (RQ4, SO4(b))

- Approach: all three adapted mechanisms with the floor, F3AST, RBCS-F and E3CS (Yash, Dec 29,
  [decisions.md](../decisions.md)). Ch3 3.5 describes one mechanism; every rule it gives is used for each of the three.
- Scenario: S2. Grid K {5, 10, 15} x rho {0, 0.05, 0.10, 0.15, 0.20}.
- Exclude configurations with rho > K / 47 (K = 5 allows rho up to 0.106, so 0.15 and 0.20 drop): 13 configurations for each
  mechanism, 39 in all, 390 runs with 10 seeds. Everything else is the same in all of them. Each mechanism's own
  parameters stay at the values settled in M5 (chapter 07) and are not tuned here.
- Also report: rounds where an available behind station was not selected (especially when more than K were
  behind), and the share of slots filled through the floor. A round in which the floor broke its own rule stops the
  experiment before anything is chosen.
- Outputs: T-exp2 with 39 rows by mechanism (K, rho, mean val BA with CI, min u, feasible yes or no, floor slot share), F-4
  with heat maps of val BA and min u over (K, rho) for each mechanism, the chosen configuration with its mechanism in
  `results/exp2_choice.json`. The best configuration of every mechanism stands beside the winner, in T-exp2-best.

### How the configuration is chosen

Yash decided on December 29, 2026 that all three mechanisms run and the best one goes on. The rule in full was written down on
December 30, before Experiment 2 started. Seven of the 39 configurations had been run before, for validation check 3 and as trials
and checks of M5, so some numbers were known; [decisions.md](../decisions.md) lists them. Experiment 3 gets the winner.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    RUNS(["39 configurations x 10 seeds, S2<br/>13 each for F3AST, RBCS-F, E3CS"])
    AUDIT{"Did every floor<br/>keep its rule?"}
    STOP(["Stop: a mistake in the code"])
    TARGET{"Is any configuration feasible?<br/>Every station takes part in 0.10<br/>of the rounds or more, every seed"}
    LOWER["Lower the target to 0.05<br/>for all 39"]
    BEST["Of all feasible ones: highest mean<br/>validation balanced accuracy"]
    TIE["Equal means: a fixed order,<br/>see step 4"]
    EDGE{"Is it on the edge<br/>of the grid?"}
    MORE["One step further, for this<br/>mechanism only: K + 5 or rho + 0.05.<br/>Run those cells and choose again<br/>with the same target"]
    WINNER(["results/exp2_choice.json<br/>for Experiment 3"])

    RUNS --> AUDIT
    AUDIT -->|"no"| STOP
    AUDIT -->|"yes"| TARGET
    TARGET -->|"no"| LOWER
    LOWER --> BEST
    TARGET -->|"yes"| BEST
    BEST --> TIE
    TIE --> EDGE
    EDGE -->|"yes"| MORE
    EDGE -->|"no"| WINNER
    MORE --> WINNER

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class RUNS,AUDIT,STOP,TIE,MORE later
```

The yellow boxes hold something that is not in Ch3 3.5 or the original plan: three mechanisms and so 39 configurations
instead of 13, the check of the floor, the order for equal means, and the one step for the winning mechanism only.

1. **Feasible.** Every station's successful participation rate u(s) is at or above the participation target of 0.10 in
   every one of the 10 seeds. Any station below 0.10 in any seed makes the configuration infeasible. `ASSUMPTION`: Ch3 3.5
   states the target but not "in every seed"; this follows Yash's Dec 20 answer until Ch3 says so.
2. **Lower target.** Only when no configuration of any mechanism is feasible, the target drops to 0.05, for all of them.
   One mechanism without a feasible configuration is no reason to lower it (`ASSUMPTION`). When none reaches 0.05 either,
   nothing is chosen and Yash decides.
3. **Best.** Among the feasible configurations of all three mechanisms together, the highest mean overall validation BA over
   the seeds wins. Test records are not used, and neither is a single seed.
4. **Equal means** (`ASSUMPTION`). Means that are the same in 12 decimals are settled in this order: the higher lowest
   participation rate, the smaller K, the smaller rho, and then F3AST before RBCS-F before E3CS, the order of Ch3 3.2.
5. **Edge of the grid.** Ch3 3.5 says that the grid may be extended. It is, one step, for the winning mechanism only, and
   the choice is made again. From K = 15 the step goes to K = 20 with every floor of the grid. From rho = 0.20 it
   goes to rho = 0.25 with every K that allows it (0.25 is above 10 / 47 = 0.213, so not K = 5 or 10). Below K = 5 and
   rho = 0 there is nothing to add. The target of step 2 stays: once it has dropped to 0.05, the added configurations are
   held to 0.05 as well and 0.10 is not tried again (`ASSUMPTION`). A choice that is still on the edge after the one step stands, and the report says so
   (`ASSUMPTION`: one step, because at K = 25 and more half of the stations are selected and selection matters less and less).

**Running it.** `uv run ambagai exp exp2` does all of this. The runs come in stages, and each starts when the one before is finished:

1. The pilot: K = 10 with a floor of 0.10 for each mechanism, 30 runs. The log shows its numbers (`pilot_measured`).
2. The other 36 configurations, 360 runs.
3. Only when the best one lies on the edge: the added configurations.

The progress lines count the runs of the current stage. `--dry-run` lists all 39 configurations. The rule itself is in
`experiments/exp2/choice.py`, and `results/exp2_choice.json` holds the winner with the numbers of every configuration. Reading the
file applies the rule once more, so a file that was changed by hand is refused. So is one that does not come from the full experiment,
whatever it says of itself: it needs all 39 configurations and what follows past the edge, the ten seeds, the settings of the
experiment in every run, the two targets, and no broken floor (`experiments/exp2/full_set.py`). With fewer seeds or another grid the choice is a
trial: it goes to `results/exp2/trial/`, and Experiment 3 does not use it.

### The tables and the figure of Experiment 2

`uv run ambagai results report --experiment exp2` writes them from the finished runs and trains
nothing. It works at any time. As long as runs are missing, the files hold what is there, carry the trial mark and name no winner.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    RUNS(["Finished runs in runs/exp2/"])
    GRID{"Are all 390 runs<br/>of the grid there?"}
    PART["Read what is there.<br/>Name no winner"]
    RULE["Apply the rule again<br/>(experiments/exp2/choice.py)"]
    EDGE{"Did it go past<br/>the edge?"}
    MORE["Read those runs too<br/>and choose again"]
    WAITS["Count again the rounds in which a<br/>station behind the floor waited<br/>metrics/floor_audit.py"]
    OUT(["T-exp2: every configuration<br/>F-4: heat maps over K and floor"])
    WINNERS(["T-exp2-best:<br/>best of each mechanism"])

    RUNS --> GRID
    GRID -->|"no"| PART
    GRID -->|"yes"| RULE
    RULE --> EDGE
    EDGE -->|"yes"| MORE
    EDGE -->|"no"| WAITS
    MORE --> WAITS
    PART --> WAITS
    WAITS --> OUT
    WAITS --> WINNERS

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class WINNERS later
```

The yellow table was added after the original plan. It is written only when there is a winner.

| File | One row or panel | What it shows |
|---|---|---|
| T-exp2 | configuration, by mechanism | mean validation BA with its interval, lowest u of any station in any seed, feasible or not, the floor's share of the places, the rounds in which an online station behind the floor was not selected, and the winner |
| T-exp2-best | mechanism, the winner first | the best configuration of each, and how far the winner is ahead, seed by seed, with an interval and no p value |
| F-4 | mechanism, in two rows | validation BA and lowest u over K and floor. A frame marks the winner, a cross what is not feasible |

No table has a test score. The rounds with a station that waited are no mistake: with a floor that works, it happens only when
more stations are behind than there are places.

What to know when reading the outcome, none of it a reason to change the rule:

- **A floor of 0.10 leaves no room above a target of 0.10.** At K = 10 all ten seeds reached it in about 90% of simulations of S2,
  and at K = 5 in about 18%. So a configuration can miss the target by one round of one station.
- **E3CS** draws stations without knowing who is online. With a floor of 0.10 about 14 of the 47 stations stay below 0.10 at
  K = 10. It also learns more slowly because of the averaging in its paper (chapter 07).
- **The winner's validation score is a little too high,** because the best of 39 is partly the luckiest. Experiment 3 compares
  on the test months, which played no part in the choice.

## Experiment 3: adapted mechanism vs baseline (RQ5, SO4(c))

- Both approaches. The adapted one is the winner of Experiment 2: its mechanism, K and rho (the baseline uses the same K, Ch3 3.4.2).
- **What is compared is a setting.** `exp3.adapted` has the mechanism, K and rho. Each is null, which takes it from
  `results/exp2_choice.json` through Experiment 2's own reader, so a trial's choice or a file changed by hand is refused; a
  value given by hand wins, one by one. Without the file and without a value the experiment
  stops and names both ways. The usual names `selection.mechanism`, `fl.K` and `selection.floor.rho` mean the same here,
  also with a value that is the default anyway. The log (`adapted_setup`) and the tables say which of the two was used. Anything given by hand is a trial.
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

### How the runs are planned

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    HAND["Given by hand?<br/>exp3.adapted"]
    CHOICE["Chosen by Experiment 2<br/>results/exp2_choice.json"]
    SETUP["Mechanism, K and floor<br/>experiments/adapted_setup.py"]
    PLAN["Every scenario and seed, twice:<br/>adapted and baseline, same K<br/>experiments/exp3.py"]
    SAME{"Baseline: has Experiment 1<br/>done this very run?"}
    AGAIN["Use it again<br/>runs/exp1/"]
    NEW["Run it<br/>runs/exp3/"]
    STOP(["Stop: finish Experiment 2,<br/>or give the values by hand"])

    HAND -->|"yes"| SETUP
    HAND -->|"no"| CHOICE
    CHOICE --> SETUP
    CHOICE -->|"no file"| STOP
    SETUP --> PLAN
    PLAN -->|"baseline"| SAME
    PLAN -->|"adapted"| NEW
    SAME -->|"yes, K = 10 and<br/>the same settings"| AGAIN
    SAME -->|"no"| NEW

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class HAND later
```

Read it from the top; the command is `ambagai exp exp3`. "This very run" means the same config hash and seed, so every
setting has to be the same, and the run is looked at like any other: whole files, and the prepared data that is there now.
The yellow box is not in the original plan ([15](15-assumptions-and-open-questions.md), entry of 2026-12-30).

### From the runs to the verdict

`ambagai exp exp3` ends with the report, and `ambagai results report --experiment exp3` makes it again from the runs.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    RUNS["Finished runs: runs/exp3/<br/>and, for K = 10, runs/exp1/"]
    PAIR{"Same scenario and seed:<br/>was everything else equal?<br/>reporting/run_pairs.py"}
    STOP(["Stop and name<br/>what differs"])
    TAU["Time to tau of every run<br/>reporting/tau_times.py"]
    OPEN["No results/tau.json yet:<br/>left open, with the reason"]
    FULL{"Every scenario<br/>and seed there?"}
    WAIT["The comparison says<br/>which runs it waits for"]
    TEST["All tests in one call<br/>stats/compare.py"]
    JUDGE["Outperform rule<br/>stats/outperform.py"]
    OUT["T-exp3<br/>reporting/exp3_tables.py"]
    VERDICT["T-exp3-verdict"]
    FIGURES["F-1, F-2, F-3, F-5, F-6"]
    MORE["T-exp3-measures, T-exp3-tiers"]

    RUNS --> PAIR
    PAIR -->|"no"| STOP
    PAIR -->|"yes"| TAU
    TAU -.->|"without tau"| OPEN
    TAU --> FIGURES
    TAU --> MORE
    TAU --> FULL
    FULL -->|"no"| WAIT
    FULL -->|"yes"| TEST --> JUDGE --> OUT
    JUDGE --> VERDICT

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class VERDICT,MORE later
```

The yellow tables were added after the original plan, which had T-exp3 alone. Everything between the runs and the tables is one
function, `reporting/exp3_compared.py`, so that the sensitivity runs are compared in exactly this way.

- **Equal** means: every setting outside `selection.` (K is one of them), who was online in every round, every station's
  speed, bandwidth and round time, the deadline, and the first model. It is read from what the two runs wrote, not from
  the plan.
- **Difference** is always the adapted mechanism minus the baseline.
- **Tested** are the measures in `stats.tested.exp3`. The others have their difference and interval and say "not tested".
- **Verdict**: yes, no, or "cannot decide" when the seeds could not have shown a difference, however clear it was.
- **Where it goes**: `results/exp3/`, or `results/exp3/trial/<mechanism>_K<K>_rho<rho>/` for a trial, so trials of several
  methods stand beside each other.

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
and the server does not wait. Report how often selected stations were late (`timeouts` in `rounds.parquet`): the table T-late.

### How a variant is run

Each variant is an experiment of its own, for example `ambagai exp sensitivity_surge13`, with its own folder in `runs/` and
`results/`. The code is Experiment 3's. Only what the picture shows is different.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    SETUP["Mechanism, K and floor, as in<br/>Experiment 3<br/>experiments/adapted_setup.py"]
    CHANGE["One thing changed<br/>sensitivity.variants"]
    LABELS{"Are the labels others?<br/>surge13, surge20"}
    MAIN(["Main build<br/>data/processed/"])
    OTHER["Label the data again, beside it<br/>experiments/data_variants.py"]
    PLAN["8 scenarios, 2 approaches, 10 seeds,<br/>all new: experiments/sensitivity.py"]
    TAU(["Main tau<br/>results/tau.json"])
    OWN["Own tau, from the baseline<br/>under S0 with K = 10"]
    PAIRS["The comparison of Experiment 3<br/>reporting/exp3_compared.py"]
    TABLES(["Its four tables<br/>reporting/sensitivity.py"])
    LATE(["T-late, for the noise variants<br/>reporting/late_table.py"])
    ALL["With the other results<br/>study/remake.py, study/verify.py"]

    SETUP --> CHANGE
    CHANGE --> LABELS
    LABELS -->|"no"| MAIN
    LABELS -->|"yes"| OTHER
    MAIN --> PLAN
    OTHER --> PLAN
    PLAN --> PAIRS
    TAU -->|"same labels"| PAIRS
    PLAN -->|"other labels"| OWN
    OWN --> PAIRS
    PAIRS --> TABLES
    PAIRS --> LATE
    TABLES --> ALL

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class LATE later
```

Read it from the top. The yellow table came with the noise variants, which are not in the original plan.

- **Seven variants, 1,120 runs.** No run of Experiment 1 or 3 counts again, because each has another setting. With
  `K` other than 10 the two surge variants have 10 more each, 1,140 in all: their own tau needs the baseline under S0 with
  K = 10, as the main tau does. Those runs are in no table.
- **Both approaches still meet the same conditions** inside a variant: the same online rounds, tiers, speeds, slow rounds and
  first model for every seed. The check of the pairs looks at each, the changing round times included.
- **The labels** are made again in `data/variants/<hash>/` with new features and class weights. The main build, and every
  name and result of Experiments 1 to 3, stay as they are (`tests/test_experiments_sensitivity.py`).
- **The tiers** of `random_tiers` are drawn again for every seed, in the sizes 16, 15 and 16. So a station has no fixed tier there, and the
  number of stations that lack a level is a mean over the seeds.
- **No figures.** Ch3 3.5.5 asks whether the direction stays the same, and the tables answer that.
- **T-late** says for both approaches and every scenario which share of the places went to a station that was too late, to one that was
  offline, and to one whose update counted. Beside it stands how often all stations were late, selected or not.

### When a finding holds

A finding is robust when the sign of the adapted-minus-baseline difference matches the main run in every
variant; also report whether the outperform verdict per scenario stays the same. Output one robustness table: rows = metric x scenario, columns = main and each variant, cells =
sign and significance.

### The robustness table

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    MAIN(["Runs of Experiment 3"])
    VARIANTS(["Runs of the seven variants"])
    COMPARE["The same comparison for each:<br/>mechanism minus baseline<br/>reporting/exp3_compared.py"]
    ONE{"Is the variant the main<br/>run with its one change?<br/>reporting/one_change.py"}
    EMPTY["Its column says why it has no<br/>numbers; nothing is robust yet"]
    SAME["Note where it has the main<br/>run's numbers: it cannot disagree<br/>reporting/same_numbers.py"]
    RULE["Same sign, same verdict?<br/>stats/robustness.py"]
    SENS(["T-sens: every measure in<br/>every scenario"])
    VERDICT(["T-sens-verdict"])
    FLIPS(["T-sens-flips: what goes another<br/>way, for the discussion"])

    MAIN --> COMPARE
    VARIANTS --> COMPARE
    COMPARE --> ONE
    COMPARE -->|"runs are missing"| EMPTY
    ONE -->|"no"| EMPTY
    ONE -->|"yes"| SAME
    SAME --> RULE
    EMPTY --> RULE
    RULE --> SENS
    RULE --> VERDICT
    RULE --> FLIPS

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class ONE,SAME,EMPTY,VERDICT,FLIPS later
```

Read it from the top. `ambagai results all` makes the three tables as its last step and puts them into `results/sensitivity/tables/`. Nothing is
trained and nothing is tested again. The yellow boxes are not in the original plan, which had T-sens alone.

| File | One row | What it shows |
|---|---|---|
| T-sens | scenario and measure | whether the finding is robust and why not, then a cell for the main run and for each variant: the difference with its sign, its 95% interval and, for the two tested measures, what the test found; last, whether the scenario's verdict stays the same |
| T-sens-verdict | scenario | does the mechanism outperform the baseline in the main run and in each variant, and is that the same everywhere |
| T-sens-flips | finding and variant | every finding that flips or becomes zero, with both differences and whether both intervals leave out zero |

- **The rule** and what it says about a zero, a tiny difference and a missing variant is in
  [chapter 10](10-evaluation-metrics-statistics.md#when-a-finding-holds-in-the-sensitivity-runs).
- **No significance that was not tested.** Only the lowest participation rate and the overall balanced accuracy have a p value. The cells of
  the other three measures have a sign and an interval, and the CSV says "not tested".
- **One change only.** The settings that the runs wrote down are compared with those of the main run. A variant with any other difference, or with
  other prepared data although its labels are the same, is not compared, and its column says "cannot be used".
- **Agreement that comes by itself is named.** Where a variant has the values of the main run in every seed, the column "Same numbers in" says so, and
  a note below the table lists them ([next section](#which-variant-can-disagree)).
- **It never looks complete when it is not.** While a column has no numbers, the title says so, the column and the list below the table say why, no
  finding counts as robust, and every file is a trial. A flip that is there already is listed all the same.

### Which variant can disagree

Not every change reaches every measure. In the main setup the server waits for each station that it can reach, also for one that is slower than the deadline. So the
deadline only caps how long a round counts, when a selected station is offline or slower ([Eq 3.20](06-availability-and-timing.md)). Who is picked, who answers and what the models learn stay the same. And no mechanism looks at
the labels, so other labels change neither who is picked nor how long a round takes.

| Variant | Participation, lowest u | Balanced accuracy, all and low tier | Round duration | Time to tau |
|---|---|---|---|---|
| surge13, surge20 | **same by itself** | can change | **same by itself** | can change |
| random_tiers | can change, but not in S0 | can change; in S0 only that of the low tier | can change, but not in S0 | can change, but not in S0 |
| deadline_short, deadline_long | **same by itself** | **same by itself** | can change; the longer one in S0 only when a station is slower than the main deadline | as the round duration |
| round_noise_low, round_noise_high | can change | can change | can change | can change |

Where a variant has the same numbers it cannot disagree, so its agreement says nothing about robustness. Three variants are left that can turn the lowest
participation rate, and five that can turn the test balanced accuracy. The outperform verdict needs both measures, so the two deadline variants cannot change
it. With ten seeds the two deadline variants train 320 models that Experiment 3 already has. They stay, because Ch3 3.5.5 asks for the experiment to be repeated.

T-sens does not take this from the table above. It compares the values of every seed (`reporting/same_numbers.py`), so it stays right with other settings
too. In the small version of January 2, 2027, the runs agree with the table. This was found in the check of the sensitivity runs and is not in the original plan. The rule
of Ch3 3.5.5 stays as it is: all seven variants count, and the note says which of them could have disagreed.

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
| T-exp1-paired | Every other scenario against S0, baseline only: difference with interval, Wilcoxon p, Holm corrected p and result |
| T-exp2 | 39 configurations, 13 for each mechanism, with feasibility (participation target 0.10, every seed as an `ASSUMPTION`) and choice |
| T-exp2-best | The best configuration of each mechanism, the chosen one first, with how far it is ahead |
| T-exp3-verdict | Per scenario: both halves of the outperform rule and the verdict |
| T-exp3 | Per scenario and measure: both means, the difference with interval, Wilcoxon p, Holm corrected p, result and verdict |
| T-exp3-measures | The columns of T-exp1 for both approaches, with the time to tau and what the floor did |
| T-exp3-tiers | The columns of T-exp1-tiers for both approaches |
| T-late | Noise variants only: how often a selected station was late, offline or in time, per scenario and approach |
| T-sens | Every measure and scenario of Experiment 3 in the main run and in the seven variants: sign, interval, what the test found, and whether the finding is robust |
| T-sens-verdict | The outperform verdict of every scenario in the main run and in each variant |
| T-sens-flips | Every finding whose direction flips or is lost in a variant, for the discussion |
| F-1 | Validation BA curves per round, both approaches, per scenario (mean with CI band) |
| F-2 | Participation per station (sorted bars, coloured by tier), both approaches |
| F-3 | Station-level BA distributions per tier (box or strip plots) |
| F-4 | Exp 2 heat maps over (K, rho), for each mechanism |
| F-5 | S4 sweep: metric against low-tier availability, both approaches |
| F-6 | Time to threshold and round duration per scenario |
