# 09. Federated Engine, Seeds and Determinism (module `engine`)

Source: Ch3 3.4.1, 3.4.8, 3.5, 3.5.5.

## Software options (Ch3 3.4.8)

Ch3 lists six options: Flower, Fed-BioMed, SubstraFL, OpenFL, NVIDIA FLARE, and a custom Python plus
PyTorch implementation. Criteria: open source, works with Python ML libraries, custom client selection and
aggregation, 47 simulated clients on one machine with availability and round times set by the simulator.

Plan (`ASSUMPTION`, keeps the choice open):

1. `engine/native.py`: the reference engine, plain PyTorch, sequential client training in one process.
   It is the custom option and the easiest to make deterministic and fast.
2. `engine/flower_adapter.py`: the Flower engine, the default (Yash, Dec 25 and 26). A custom Flower `Strategy`
   uses the same selector, availability matrix and timing: `configure_train` selects, and offline or timed-out
   stations are dropped before training; `aggregate_train` applies the mechanism's aggregation. For one seed it
   gives the same selected, returned and aggregated stations and the same final parameters as the native engine,
   bit for bit.
3. The other frameworks are evaluated on paper and, if time allows, with a smoke test; findings go into the
   Objective 3 record. No code is required for them in the initial results.

## Seeds and random streams (`engine/seeds.py`)

Each seed determines initial weights, availability, processing times and bandwidths (Ch3 3.5.5), and both
approaches use identical seeds. Use `numpy.random.SeedSequence(seed).spawn(...)` with fixed names:

| Stream | Used for | Shared by both approaches |
|---|---|---|
| `model_init` | initial global weights (`torch.Generator` seeded from it) | yes |
| `availability` | `avail[T, 47]`, random tier assignment | yes |
| `timing` | u(s), b(s) | yes |
| `local(s, t)` | batch shuffling for station s in round t, derived from (seed, s, t) | yes (same station, same round, same data order) |
| `baseline_select` | uniform draws of the baseline | baseline only |
| `mechanism_select` | floor tie breaks, E3CS sampling, any mechanism randomness | adapted only |
| `round_noise` | u(s, t), b(s, t) in the noise sensitivity runs; added after the others, so it moves none of them | yes |

Deriving `local(s, t)` from (seed, s, t) instead of drawing from one running stream means a station's
local training randomness does not depend on which other stations were selected.

Determinism settings (`engine/determinism.py`): `torch.use_deterministic_algorithms(True)`,
`torch.set_num_threads(1)` per worker, CPU by default. Library versions are recorded in `provenance.json`. A repeat
is exact on the same machine and library versions; another processor or torch version can round differently.

## The rounds, shared by both engines

### Two engines, one result

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    BEFORE["Same start for both: data, outages,<br/>speeds, first model<br/>engine/simulation.py"]
    OPEN["Pick the stations of the round<br/>open_round"]
    NATIVE["native: trains them one after<br/>another, in one program<br/>engine/native.py"]
    FLOWER["flower: trains them side by side,<br/>in worker programs<br/>engine/flower/"]
    CLOSE["Average in the order they were<br/>picked, score, log: close_round"]
    AFTER["Test score once, run folder<br/>engine/run.py"]

    BEFORE --> OPEN
    OPEN -->|"engine.name: native"| NATIVE
    OPEN -->|"engine.name: flower"| FLOWER
    NATIVE --> CLOSE
    FLOWER --> CLOSE
    CLOSE -->|"next round"| OPEN
    CLOSE -->|"after round T"| AFTER
```

The two engines differ only in the middle row. They end at the same model because everything around that row is one
piece of code, a station trains with the same function (`training/local.py`) and the same random numbers for its seed,
station and round, and the models are averaged in the order of the selection and not in the order in which they come
in. Flower is the default for all experiments (Yash, Dec 27).

### Which module does what

| Module | Job |
|---|---|
| `engine/launch.py` | picks the engine named in `engine.name` and the run folder |
| `training/prepared.py` | checks that one finished `data build` with these settings wrote every file the run reads |
| `training/stations.py` | reads each station's training rows and the pooled validation and test rows, in the model's view |
| `engine/simulation.py` | fixes everything before round 1: data, conditions, first model, mechanism |
| `engine/conditions.py` | draws what both approaches share before round 1 (availability, tiers, times, D) and writes it |
| `engine/round_steps.py` | one round, before the training (select, who answers) and after it (average, score, record) |
| `engine/rounds.py` | candidates, the check on a selection, who answers, how long the round lasts |
| `engine/updates.py` | trains the stations that answered (native) and separates broken updates (both) |
| `engine/evaluate.py` | validation scores every round, test scores once after the last round |
| `engine/run.py` | the run folder and the summary around the T rounds |
| `engine/native.py` | trains the stations of a round one after another, in this process |
| `engine/flower_adapter.py`, `engine/flower/` | trains them as Flower clients, in worker processes |

Three groups of stations stay apart in every round and in the log:

- **selected**, S(t): chosen by the mechanism;
- **returned**: selected and answered. They are what `selector.observe` gets;
- **aggregated**, A(t): returned with a usable model. Only these are averaged (Eq 3.6) and count in the
  participation rate (Eq 3.17).

`ASSUMPTION` (neither the chapters nor this plan cover it): a returned model with a NaN or infinite value is
rejected. It is never averaged, because one such value would spread to every station. The run writes a warning,
lists the station in the round's `rejected` column and goes on. When every update of a round is rejected, the
global model carries over as in an empty round.

### When a station fails

Yash, Dec 26: retry once, then skip, then log. An error at a station never stops a run, on either engine
(`engine/attempts.py`). A station fails when its training raises an error, its worker process dies, it does
not finish in time, or it reports another number of training rows than the server counted.

1. **Second try.** The station trains once more in the same round, from the same global model, rows, seed and
   round number. A passing problem therefore leaves every result as if nothing had happened.
2. **Skip.** After two failed tries the round goes on without the station. To the server and the mechanism it
   looks like a station that did not answer: not in `returned`, no averaging weight, not counted as taking part
   (Eq 3.17). When every station fails, the global model carries over as in an empty round.
3. **Log.** Every failed try is in `training_failures.parquet` and in the event log, a skipped station is in the
   round's `failed` list, and `summary.json` has the counts (chapter 12). A run that skipped a station says so
   at the end, so that it can be repeated before its numbers are used: if the error hit one approach and not the
   other, the two runs of a pair no longer faced the same conditions.

`ASSUMPTION`, because Chapter 3 says only that a mechanism must account for clients that fail to return an
update (3.2): a skipped station makes the round last until D, like one that is offline, and a station that
recovers on its second try changes nothing about the simulated time.

The time limit is part of the Flower engine. The native engine trains in its own process and cannot cut a
station off: a station that never finishes keeps the run waiting until someone stops it, and when that one
process dies the run is over and leaves no finished folder.

What is not a station's failure still stops the run with a message: a wrong config, prepared data that is
missing or stale before round 1, a mechanism's wrong choice, a full disk, Ctrl+C, and workers that cannot start
at all.

The loop also stops when a mechanism returns a wrong selection: a station twice, one that is not a candidate, or
another number than K (or than all candidates when there are fewer than K).

## The Flower engine (`engine/flower_adapter.py`)

| Module | Job |
|---|---|
| `engine/flower/__init__.py` | switches off the usage reports of Flower and Ray before either loads |
| `engine/flower/messages.py` | what the server and a station send each other: the model and the round, and the trained model, n(s) and the losses back |
| `engine/flower/station.py` | the station's side: reads its own rows and trains with `training/local.py` |
| `engine/flower/strategy.py` | the server's side: a Flower `Strategy` around the shared round steps |
| `engine/flower/attempt_files.py` | keeps note of a station's tries in files, so that they are still known after a worker process died |
| `engine/flower/grid.py` | waits for the replies of a round, and has the busy workers killed when none comes |
| `engine/flower/runtime.py` | starts Flower's simulation with `engine.workers` processes |
| `engine/flower/ending.py` | makes sure that it always ends and leaves no process behind, also after an error or an interrupt |

- **Same results as native.** Stations train in parallel and answer in any order. The updates are averaged in
  the order the stations were selected, and each station's shuffling comes from `local(s, t)`, so neither the
  order nor the number of workers changes a result. A run folder differs from the native one only in
  `config.resolved.yaml` (the engine's name), `summary.json` (config hash and condition id), `provenance.json`
  and the times and first event of the log.
- **Nothing of Flower's own choosing.** Its sampling of clients, its minimum number of clients, its scoring of
  the first model as round 0 and its scoring at the stations are not used.
- **Data stays at the station.** Messages hold model parameters, the round number, n(s) and the losses, never rows.
- **Failures.** A worker process that dies is started again and its station gets its second try. When no reply
  comes for 10 minutes, the workers that are still busy are killed, which ends that try in the same way. See
  "When a station fails" above.
- **Stopping a run.** After Ctrl+C or the system's stop signal the stations that are training finish first,
  Flower ends in its usual order, and the program leaves with the usual status (130 and 143). A worker that is
  still busy 30 seconds later is killed. No process, scratch folder or finished run folder is left, and the run's
  log says what stopped it. A stop signal that is repeated changes nothing. Ray's own handler for that signal is
  switched off, because it ends the program at once. A second Ctrl+C cuts this clean-up short and can leave a
  scratch folder (`ray-...` or `attempts-...`) in the temporary folder.
- **Speed.** Starting and stopping the workers takes about 15 seconds per run and a round at least 0.1 seconds,
  because Flower looks for new messages ten times a second. A 150-round MLP baseline under S2 with K = 10 took
  about 35 seconds with 3 workers and 15 seconds on the native engine (4 cores, Dec 26).

## Run unit

`engine.run(cfg, seed, out_dir)` runs one condition for one seed and writes one run folder. The command is
`ambagai run --config configs/experiments/exp1.yaml --seed 0`. It uses `flower`, the default engine;
`--set engine.name=native` switches to the native one. `ambagai exp <name>` runs a whole
experiment: see "Running an experiment" in chapter 11.

## Size of the job list (default settings)

| Block | Conditions | Seeds | Runs |
|---|---|---|---|
| Tuning (baseline, S0) | 3 E x 3 lr x 3 hidden x 2 windows = 54 for each of 2 models | 3 | 324 |
| T pilot (baseline, S0, K = 10) | 1 | 10 | 10 |
| Exp 2 pilot (adapted, S2, K = 10, rho = 0.10; reused as that Exp 2 cell) | 1 | 10 | 10 (counted again in Exp 2) |
| Validation checks 1 to 4 | about 6 | 10 | about 60 |
| Experiment 1 (baseline, S0, S1, S2, S3, S4 x 4) | 8 | 10 | 80 |
| Experiment 2 (13 configs under S2) | 13 | 10 | 130 |
| Experiment 3 (adapted, 8 scenarios; baseline reused from Exp 1 only if K = 10) | 8 | 10 | 80 |
| Experiment 3 baseline rerun (only if Exp 2 picks K other than 10) | 8 | 10 | 0 or 80 |
| Sensitivity (7 variants x Exp 3 with both approaches) | 7 x 16 | 10 | 1,120 |
| Total | | | about 1,800, or about 1,880 with the baseline rerun |

One MLP run is 150 rounds with up to 15 local trainings of about 200 rows for 2 epochs, plus a pooled
validation pass per round, which is seconds to a minute on a laptop CPU. The whole plan fits in hours with
a process pool. LSTM runs cost more; time a pilot before scheduling.

## Tests

- Same seed, same config: identical `rounds.parquet` and final parameters (hash compare).
- Baseline and adapted runs with the same seed: identical `availability.npy`, `tiers.json`, `timing.json` (d and D),
  `round_times.npy` with noise on, and initial parameters. The test runs over the mechanism registry, so each mechanism is
  compared from the day it is built.
- K = 47 under S0 with the baseline selects everyone every round.
- Native and Flower engines write the same files for 10 rounds: with one worker, with three of which one is killed,
  with the LSTM, dropout, noise and late stations, a round without answers, K = 47, and every mechanism in the
  registry.
