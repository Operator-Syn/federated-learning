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
| `mechanism_select` | E3CS sampling, any other draw of a mechanism | adapted only |
| `round_noise` | u(s, t), b(s, t) in the noise sensitivity runs; added after the others, so it moves none of them | yes |
| `floor_ties` | order of stations equally far behind the participation floor; added last, so it moves none of the others | adapted only |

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

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class FLOWER later
```

The two engines differ only in the middle row. They end at the same model because everything around that row is one
piece of code, a station trains with the same function (`training/local.py`) and the same random numbers for its seed,
station and round, and the models are averaged in the order of the selection and not in the order in which they come
in. Flower is the default for all experiments (Yash, Dec 27). It is yellow because the original plan had it as an option
for later.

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

1. **Second try.** The station trains once more in the same round, with the same global model, rows, seed and
   round number. It goes on after the last epoch that was saved, or starts again when nothing usable was saved
   ("Saved points of a station" below). A passing problem therefore leaves every result as if nothing had happened.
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

### Saved points of a station

Yash, Dec 27: "Don't forget to implement check pointing so stations can seamlessly continue from whatever failing
point that they have". A station saves a point after every epoch, and the second try goes on from the last one. With
E = 5 and a failure in epoch 4, the second try trains epochs 4 and 5 only.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    EPOCH["Trains one epoch<br/>training/local.py"]
    SAVE["Saves a point after it<br/>engine/training_points.py"]
    LAST{"Was it the<br/>last epoch?"}
    SENT(["Model sent back,<br/>point deleted"])
    FAILS["The first try fails"]
    USABLE{"Is there a whole point<br/>of this same training?"}
    GOON["Second try goes on after<br/>the last saved epoch"]
    ANEW["Second try starts from<br/>the beginning"]
    NOTED(["epochs_kept in<br/>training_failures.parquet"])

    EPOCH --> SAVE
    SAVE --> LAST
    LAST -->|"no, next epoch"| EPOCH
    LAST -->|"yes"| SENT
    EPOCH -->|"error, or the worker died"| FAILS
    FAILS --> USABLE
    USABLE -->|"yes"| GOON
    USABLE -->|"no"| ANEW
    GOON --> NOTED
    ANEW --> NOTED

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class SAVE,FAILS,USABLE,GOON,ANEW,NOTED later
```

Start at the top: that loop is a normal training, and the right side happens only when the first try fails. All of the
yellow part was added after the original plan. Both ways of the second try end at the same model; going on only saves
time. When the second try fails too, the station is skipped, as described above.

| Module | Job |
|---|---|
| `checkpoints/point_file.py` | the file format of a saved point: whole and exact, or refused |
| `training/saved_state.py` | what a training needs to go on: weights, the optimizer's memory, the two random states, the losses so far |
| `engine/training_points.py` | where the point is kept: in memory (native) or in a file (Flower, whose worker processes can die) |
| `engine/attempts.py` | the two tries, and the note of what the second one took over |

- **Exact.** A training that goes on ends with the same bits as one that was never broken off, with dropout and
  momentum too. A point is taken between two epochs, never inside one, because each epoch draws a new order of the
  rows (`ASSUMPTION`: an epoch takes some milliseconds, so half of one is not worth a second kind of state).
- **Safe.** A point has a checksum and a key. The key is a hash of the layers of the model with their settings, such
  as dropout, the global model, the station's rows, the `train` settings and the station's random stream, which stands
  for the seed, the station and the round. A point that is damaged or has another key is not used: the try starts from
  the beginning and the log says why. A disk that takes no point does not stop the training either.
- **Logged.** `training_failures.parquet` has `epochs_kept`, and the event log says "continued after epoch 1" or why the
  saved point was not used.
- **Gone afterwards.** The point is deleted when the station's answer goes out.
- **Cost.** About 0.5 ms per training in memory and 1.5 to 2 ms in a file (39 kB for the chosen model), beside about 16 ms of training on 200
  rows (Dec 27, 4 cores). Whole runs took as long as before within the usual variation on both engines.
- **CPU only.** With `train.device: cuda` nothing is saved, because dropout draws from the GPU's own generator, and no GPU
  was there to test it. The second try then starts from the beginning.
- **Real stations (M10, T-DEP-06).** The same file can serve after a power cut. Here the file is not flushed to the
  disk, because the simulation only has to survive a process that dies. So M10 has to write it with `durable=True`,
  as the points of a run are, choose where it is kept, and delete it only when the server has the update.

### Saved points of a run

A run saves a point after every 10 rounds (`log.save_every`), after the last one, and when it is stopped in good order
(Ctrl+C, the system's stop signal, a closed terminal, an error). Starting the same run again goes on from there: after a
stop in good order with the round that was going on, and after a power cut or a kill with the round after the last point.
On Windows a closed window counts as a kill, and so does stopping a plan for its runs, because Windows has no stop signal
that a program could answer. This holds for `ambagai run` and for `ambagai exp`, on both engines, and on Windows with the
native one.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    START(["Start one run:<br/>ambagai run"])
    AGAIN["Prepare data, outages, times and<br/>first model from the seed<br/>engine/simulation.py"]
    LOOK{"Is there a whole<br/>saved point of this<br/>same run?"}
    ONE["Start with round 1"]
    GOON["Go on after the saved round<br/>engine/saved_run.py"]
    ROUND["Play one round<br/>engine/round_steps.py"]
    DUE{"Is it a 10th round<br/>or the last one?"}
    SAVE["Save a point, keep the newest two<br/>engine/run_points.py"]
    LEFT{"Rounds left?"}
    DONE(["Score, write the files, delete<br/>the points, name it seed_0"])
    HALT["Save the last whole round"]
    STOPPED(["Stopped: give the same<br/>command again"])

    START --> AGAIN
    AGAIN --> LOOK
    LOOK -->|"no"| ONE
    LOOK -->|"yes"| GOON
    ONE --> ROUND
    GOON --> ROUND
    ROUND --> DUE
    DUE -->|"yes"| SAVE
    DUE -->|"no"| LEFT
    SAVE --> LEFT
    LEFT -->|"yes"| ROUND
    LEFT -->|"no"| DONE
    ROUND -->|"stopped, or an error"| HALT
    HALT --> STOPPED
    ROUND -->|"power cut or kill"| STOPPED

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class LOOK,GOON,DUE,SAVE,HALT,STOPPED later
```

Start at the top; `ambagai exp` starts its runs in the same way. The loop is a normal run. When it is stopped (Ctrl+C,
the system's stop signal or a closed terminal) or loses its power, the same command begins at the top again and takes
the yellow way. The same run means the same settings, seed, data, code, package versions and processor; a point of
anything else, or a damaged one, is not used, and the log says why. Then the point before it is tried. All of the
yellow part was added after the original plan.

To trace a step, from the picture to the code, the log and the test:

| Step | Code | In the log | Test |
|---|---|---|---|
| save a point | `RunPoints._after_round` | `point_saved`, or `point_not_saved` when the disk refuses | `test_the_log_tells_the_whole_story` |
| save when stopped | `RunPoints.saved_when_stopped` | `point_saved` with the reason, then `stopped` | `test_a_run_stopped_in_any_round_plays_only_the_rounds_that_are_left` |
| choose a point | `RunPoints.open_book`, `check_identity` | `point_refused` with the reason | `test_a_damaged_point_is_refused_and_the_one_before_it_is_used` |
| go on | `go_to` in `engine/saved_run.py` | `run_continued`, and `continued` in `provenance.json` | `test_a_run_whose_power_is_cut_goes_on_from_the_last_point` |
| play only what is left | `RoundBook.rounds_left` | `round_finished`, each round once in the tables | `test_a_run_stopped_after_its_last_round_plays_none_again` |
| finish | `RunFolder.finish` | `command_finished` | `test_saved_points_outlast_a_stop_and_go_when_the_run_is_finished` |

The tests are in `tests/test_engine_run_points.py`, the last one in `tests/test_logging_run_folder.py`.

| Module | Job |
|---|---|
| `engine/run_points.py` | when a point is saved, which file is used and which one is refused |
| `engine/saved_run.py` | what a run needs to go on: the global model, the random streams, what the mechanism learned, and the rows of all rounds so far |
| `engine/run_identity.py` | what a point belongs to |
| `engine/point_events.py` | what the log says about it |

- **Exact.** The tables, the summary and the final model of a run that went on are the same bytes as without a stop.
  Everything that is fixed before round 1 is not in the point: it is prepared again from the config and the seed, and has
  to give the same fingerprint. Flower always counts its rounds from 1, so the strategy adds the rounds that were
  finished before.
- **Safe.** A file takes its name only when it is whole and on the disk, and it has a checksum. It names the config hash,
  the seed, the data manifests, the package versions, the processor and its instructions, a hash of the source files of
  `src/ambagai`, and the start of round 1. When one of them differs, or the file is damaged, the point is refused and
  deleted and the log says why. Half a run with old code and half with new code could never be repeated. The two newest
  points are kept, so after a damaged one the run goes on from the one before it. With none left it starts from round 1.
- **Never mixed.** The points are in the run's own `unfinished_seed_<k>/saved_points/`, which one process holds under a
  lock. Four Flower runs side by side that are stopped and started again together each end like the native engine's run
  of the same seed.
- **On record.** `provenance.json` lists in `continued` after which rounds the run went on. The log has `point_saved`,
  `run_continued`, `point_refused` and `point_not_saved` (chapter 12).
- **Gone afterwards.** The points are deleted just before the run gets its final name.
- **Cost.** 15 points in a run of 150 rounds took 0.18 seconds together, beside 24 seconds of the whole run on native and
  39 on Flower. The last one is the largest: 21 ms and 164 kB (the baseline under S2 on the real data, Dec 27, 4 cores).
  A point after every round would cost about 2 seconds in every run to save about 2 seconds in one that lost its power.
  So 10 stays (`ASSUMPTION`). A disk that takes no point is a warning, and the run goes on.
- **Not saved.** The part of a round that was finished when the run stopped. A round takes 0.15 to 0.25 seconds.

## The Flower engine (`engine/flower_adapter.py`)

| Module | Job |
|---|---|
| `engine/flower/__init__.py` | switches off the usage reports of Flower and Ray before either loads |
| `engine/flower/messages.py` | what the server and a station send each other: the model and the round, and the trained model, n(s) and the losses back |
| `engine/flower/station.py` | the station's side: reads its own rows and trains with `training/local.py` |
| `engine/flower/strategy.py` | the server's side: a Flower `Strategy` around the shared round steps |
| `engine/flower/attempt_files.py` | keeps note of a station's tries, and its saved point, in files, so that they are still there after a worker process died |
| `engine/flower/grid.py` | waits for the replies of a round, and has the busy workers killed when none comes |
| `engine/flower/runtime.py` | starts Flower's simulation with `engine.workers` processes |
| `engine/flower/own_group.py` | keeps a signal that is meant for the run away from Ray's processes |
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
  comes for 10 minutes, the workers that are still busy are killed, which ends that try in the same way. The new
  process finds the saved point in a file and goes on from there. See
  "When a station fails" above.
- **Stopping a run.** After Ctrl+C, the system's stop signal or a closed terminal the stations that are training finish first,
  Flower ends in its usual order, and the program leaves with the usual status (130, 143 and 129). A worker that is
  still busy 30 seconds later is killed. No process, scratch folder or finished run folder is left, and the run's
  log says what stopped it. A stop signal that is repeated changes nothing. Ray's own handler for that signal is
  switched off, because it ends the program at once. A second Ctrl+C changes nothing either.
  A run that was started with `nohup` goes on when its terminal is closed, as it should.
- **A signal to the whole group.** A terminal and `timeout` send their signal to the run and to everything it started. When
  that ended Ray's processes first, Flower could wait for ever for an answer, and after 60 seconds Ray ended the program with
  no reason in the log and two scratch folders left (in about 1 of 12 tries with the stop signal, never with one Ctrl+C). So Ray's
  processes have a group of their own on Linux, as Ray itself does on Windows, and the signal reaches the run alone. The
  run has to end them itself then, also when the terminal is closed: before it did, two helpers of Ray stayed in memory for
  every run, about 220 MB together (Dec 28). When
  Ray's main process dies by itself, for example for lack of memory, the run still ends after 60 seconds without a reason
  in its log. A plan then starts it again, and it goes on from its last saved point.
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
| Exp 2 pilot (3 mechanisms, S2, K = 10, rho = 0.10; reused as those Exp 2 cells) | 3 | 10 | 30 (counted again in Exp 2) |
| Validation checks 1 to 4 | about 6 | 10 | about 60 |
| Experiment 1 (baseline, S0, S1, S2, S3, S4 x 4) | 8 | 10 | 80 |
| Experiment 2 (13 configs for each of 3 mechanisms under S2) | 39 | 10 | 390, and up to 70 more when the choice is on the edge of the grid |
| Experiment 3 (adapted, 8 scenarios; baseline reused from Exp 1 only if K = 10) | 8 | 10 | 80 |
| Experiment 3 baseline rerun (only if Exp 2 picks K other than 10) | 8 | 10 | 0 or 80 |
| Sensitivity (7 variants x Exp 3 with both approaches) | 7 x 16 | 10 | 1,120 |
| Own tau of the two surge variants (only if Exp 2 picks K other than 10) | 2 x 1 | 10 | 0 or 20 |
| Total | | | about 2,060, or about 2,160 when Exp 2 picks K other than 10 |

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
