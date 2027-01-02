# 12. Logging, Reproducibility and Reporting (modules `logging`, `reporting`)

Source: Ch3 3.4.1 (logger records selected, available and aggregated stations, round duration and
validation results every round), 3.5.5 (completeness check before analysis, presentation formats).

## Run folder

```
runs/<experiment>/<condition_id>/seed_<k>/
  config.resolved.yaml     # full config after overrides
  provenance.json          # git commit, dirty flag, library versions, start/end time, host, config hash, data manifest hashes (details below)
  availability.npy         # bool [T, 47]
  timing.json              # u, b, d (47 each), D, model size B, n_stations_d_gt_D
  tiers.json               # tier per station, assigned probabilities
  round_times.npy          # noise sensitivity runs only: float [T, 47], d(s, t); row t - 1 is round t
  round_noise.json         # noise sensitivity runs only: level, T, D, late_share, n_stations_ever_late, late_rounds per station
  rounds.parquet           # one row per round (schema below)
  station_rounds.parquet   # one row per (round, selected station), schema below
  mechanism_state.parquet  # one row per (round, station), schema below
  training_failures.parquet # one row per failed try of a station, schema below; no rows in a normal run
  summary.json             # run-level metrics (10-evaluation-metrics-statistics.md) and final_model_hash
  final_model.pt           # the final global model's state dict; only with `log.save_final_model`
  log.txt                  # the event log to read, from the first step to the end or what stopped the run ("Event log" below)
  events.jsonl             # the same events to analyse, with the numbers behind each
  earlier_tries/<n>/       # only after a stopped run was started again: the two logs of each stopped try
  saved_points/            # only while the run is unfinished: the points from which it goes on (chapter 09)
```

### When each file is written

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    FIRST["The run starts in a folder named<br/>unfinished_seed_0"]
    LOGS(["log.txt and events.jsonl<br/>one line per event, at once"])
    SETTINGS(["config.resolved.yaml<br/>provenance.json"])
    FIXED(["availability.npy, tiers.json<br/>timing.json"])
    ROUNDS["Rounds 1 to T<br/>round_finished in the log"]
    TABLES(["rounds.parquet<br/>station_rounds.parquet<br/>mechanism_state.parquet"])
    FAILS(["training_failures.parquet"])
    END(["final_model.pt, summary.json"])
    WHOLE{"Is every<br/>file there?"}
    DONE(["Renamed to seed_0:<br/>a finished run"])
    STOPPED(["Not finished: the name stays, and<br/>the same command goes on"])
    POINTS(["saved_points/<br/>every 10 rounds"])

    FIRST --> LOGS
    LOGS --> SETTINGS
    SETTINGS --> FIXED
    FIXED --> ROUNDS
    ROUNDS --> TABLES
    TABLES --> FAILS
    FAILS --> END
    END --> WHOLE
    WHOLE -->|"yes"| DONE
    WHOLE -->|"no"| STOPPED
    ROUNDS --> POINTS
    ROUNDS -->|"stopped"| STOPPED

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class LOGS,FAILS,POINTS later
```

Read it from the top, in the order of time. A folder without the word unfinished is therefore always a complete run.
The yellow files were added after the original plan: the event log in two forms (the plan had a plain `log.txt`), the
table of failed trainings, and the saved points, which are deleted when the run is finished
([09](09-fl-engine.md#saved-points-of-a-run)). Two files more, `round_times.npy` and `round_noise.json`, exist only
in the runs with noise. The code is `logging/run_folder.py`.

`condition_id` is a short readable name plus a hash of the resolved config, for example
`f3ast_S2_K10_rho0.1_3f9a1c42`. The hash leaves out these keys. `timing.model_size` follows from the model and
the features, which are hashed, so a run has the same id before and after its model is built. The size
itself is `B` in `timing.json` and `timing.model_size` in `config.resolved.yaml`. `engine.workers` changes
the speed of a run and none of its results, so a condition has one id on every computer. `log.level` decides how
much the log holds and nothing else, and `log.save_every` how many rounds a stopped run does again. The keys that only say which runs there are (`exp.seeds`, `exp.tuning_grid`,
`exp.pilot_rule`) count with fixed values, so a longer list adds runs and repeats none (chapter 15). The same holds for the grid of
Experiment 2 and the rule that chooses from it (`exp2.K_grid`, `exp2.rho_grid`, `exp2.feasible_if`,
`exp2.participation_target_fallback`); `exp2.mechanisms` and `exp2.max_extensions` are left out.

**A folder named `seed_<k>` is a complete run.** A run works in `unfinished_seed_<k>` beside it and gets
the final name in one step, after every expected file is there and on the disk. A run that was stopped
leaves only the `unfinished_` folder. Starting it again clears that folder, but keeps the logs of the stopped tries in
`earlier_tries/` and goes on from the newest point in `saved_points/`. A finished run has no saved points. The folder and its log are opened before the data is read, so a run that
cannot even start leaves a log that says why. A finished folder is
never overwritten, whatever the settings, and two processes cannot work in the same one: the running one
holds `unfinished_seed_<k>.lock` beside it. A killed run can leave that file behind; it blocks nobody. All of
this works on Linux, macOS and Windows.

With `log.round_level: summary` a run writes `rounds.parquet` and `training_failures.parquet` and leaves out
the other two tables.

`provenance.json` names no person, folder or computer: `host` holds a short code made from the computer's
name, the system, the processor type and the number of cores. `dirty` says whether a file that a run could use was changed or
new, so that the commit alone is not the code that ran. The folders `docs`, `notebooks`, `presentation`, `results` and `thesis` don't
count: no run reads them, and every experiment leaves its results there before the next one starts. `arithmetic` says what decides the last digits of a
result on that computer: the processor's name, the instructions and threads that PyTorch and NumPy use, and the
environment variables that change them. Two computers can end with slightly different models for the same config,
seed and data, because their processors add numbers up in another order; compare this part first. `commit` and `dirty` are null when the code
is not in a git checkout. `continued` has one entry for every time the run was stopped and went on: `after_round`, the last round it did not have
to do again, `saved_by_try` and `saved_at`. It is empty for a run without a break. `data_manifests` has the SHA-256 of the workbook list, of the clients manifest
and of the manifest with the hash of every client file.

`summary.json` has `condition_id`, `config_hash`, `seed`, `T`, `D`, `n_stations_d_gt_D` and
`final_model_hash` (SHA-256 of the final global model's parameters), then the failure counts, then every
metric field of chapter 10. The failure counts are `n_failed_attempts` (tries that failed),
`n_recovered_trainings` (a second try worked), `n_skipped_trainings` (both tries failed) and
`has_skipped_trainings`. A run with `has_skipped_trainings: true` should be repeated before its numbers are used.
A field without a value is null, and the log event `run_measured` gives the reason for each one.

## Event log: the rules for every module and command

Decided on December 26, 2026 (Yash: "the logging is the most important aspect of this thesis since we need to
understand it"). The tables below say *what* a run decided. The event log says *how* it got there, and it is
the only record of a run that did not finish. These rules hold for M4 and every later milestone too.

**Two files, one story.** A command writes both beside the output they explain, with the same events in the
same order:

- `log.txt`: one line per event, for a reader. An error adds its traceback below the line.
- `events.jsonl`: one JSON object per line, for an analysis: `ambagai.logging.read_events.read_events(path)`, or
  `pandas.read_json(path, lines=True)`.

| Field | Meaning |
|---|---|
| `time` | UTC, to the millisecond |
| `level` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `source` | the module that logged it |
| `event` | what happened, in `snake_case`; the name to filter on |
| `message` | the line in `log.txt` |
| `data` | the values behind it |
| `clock` | only when an event has something of this computer or moment: seconds, memory, the computer itself |
| `error` | only with an error: `type`, `message`, `traceback` |

**Where the files are.** A run has them in its run folder (`unfinished_seed_<k>` while it runs). A data command is used again and again on the same
output, so each use gets a folder of its own and none is overwritten:

| Command | Its logs |
|---|---|
| `data build`, `data correct`, `data accept` | `data/processed/logs/<command>_<time in UTC>/` |
| `data report` | `results/tables/logs/<command>_<time in UTC>/` |
| `exp <name>` | `runs/<name>/logs/exp-<name>_<time in UTC>/`; every run has its own log in its run folder too |
| `validate check1`, `validate check2`, `validate check3`, `validate check4` | `results/validation/logs/<command>_<time in UTC>/`; every training of checks 1 and 3 has its own log beside its result in `runs/validation_check1/` and `runs/validation_check3/` too |
| `results check`, `results collect`, `results report` | `results/<experiment>/logs/<command>_<time in UTC>/` |
| `results all`, `results verify`, `results archive`, `results trace`, `results export` | `results/logs/<command>_<time in UTC>/` |

Every log starts with `command_started` (the options, every setting that differs from `configs/base.yaml`, the code and
package versions) and ends with `command_finished` or `stopped`. One `data build` writes about 25 kB. Old folders
can be deleted; nothing reads them.

**How to log.** One logger per module, one function, no set-up in the module:

```python
_LOG = logging.getLogger(__name__)
log_event(_LOG, "deadline_set", f"deadline {deadline:.1f}", deadline=deadline)
```

The command line or the engine opens the files once with `ambagai.logging.log_files.LogFiles`. Nothing else
adds an output, and nothing in the package uses `print`.

**What to log.** Someone who sees a strange number has to find its cause in the log. So each part logs:

1. what went in: which files, their hashes and their row counts;
2. what was left out, how many and why;
3. the settings it used, where they decide the outcome;
4. each random draw: which stream, and the fingerprint of the result (`ambagai.logging.fingerprint`);
5. each decision about a station: selected, online, answered, rejected, failed, and why;
6. what came out: counts, weights, losses, scores;
7. how long it took, under `clock`;
8. anything odd, as a `WARNING`, even when the work goes on.

**Levels.** `DEBUG` is detail for finding a mistake in the code. `INFO` is what happened. `WARNING` is
something that can affect a result or needs a look. `ERROR` is what stopped the command. `log.level` sets the
lowest level both files keep (default `INFO`). The screen shows warnings and errors; `--verbose` shows `INFO` too.
At `WARNING`, a run in which nothing went wrong has two empty log files and is still complete.

**Rules that keep the results safe.**

- Logging never changes a result. It draws no random number, and it changes no array.
- Everything that differs between two equal runs stands in `time` or `clock`, never in `message` or `data`.
  `ambagai.logging.read_events.without_clock` leaves the two out, and what remains is equal for equal runs. It
  also leaves out the warnings of Python and its libraries (`python_warning`), whose text names a file's place.
- The files with results are compared byte for byte, so times and facts about the computer never go in them.
- A line is written at once. A log whose last event is neither the command's own end nor `stopped` is from a
  process that was killed or a computer that went off.
- A command does not start when its log files cannot be opened, because nobody could explain its results. Once
  it runs, a line that cannot be written is reported on the screen and never stops it, also on a full disk.
- A log that was cut off by a power cut stays readable: the reader passes over the damaged line and names it.

**Rules that keep people's data safe.**

- Git ignores `log.txt` and `events.jsonl` in every folder, wherever an output folder was chosen.
- A run names stations by position (0 to 46), never by id or name. A log of a data command may name a station's
  id where the event is about that station. No log holds a station's name, with two exceptions, both in
  data commands: the text of an error about a workbook cell, and `data correct` or `data accept` on a cell that
  holds the name. The log keeps those values, because it is the only place where a decision that was replaced
  later survives.
- The home folder is written as `~`, because its name is often a person's name.

**What the log says before round 1.** Each part logs one event, in this order. Two runs of one seed that should
face the same conditions must show the same fingerprints here:

| Event | Answers |
|---|---|
| `prepared_data_checked` | which finished data build the run reads |
| `model_built` | which model, how many parameters, and the hash of the first weights |
| `run_data_loaded` | rows and demand levels of every station, which stations lack a level, and the fingerprint of each set |
| `class_weights_set` | how much each demand level counts in the loss of every station |
| `mechanism_built` | which mechanism selects, how many stations, whether it sees who is online, and its random stream |
| `availability_drawn` | per tier the assigned chance beside the share that was drawn, per station the rounds online and the longest outage, and the settings of the scenario, such as how sticky an outage is in S3 |
| `speeds_drawn` | the speeds of every station, the medians they were drawn around, and which stations were moved onto a bound |
| `deadline_set` | the deadline and its settings, what every station needs for training and for the upload, and who is usually too slow |
| `bandwidth_is_a_placeholder` | a warning until M4 sets `timing.median_bandwidth`: uploads still take nearly all the time, so the round times mean nothing yet |
| `round_times_fixed` | whether the times change every round, and then how often each station is late |

Warnings: `rounds_with_nobody_online`, `stations_never_online`, `stations_without_training_rows`. The pooled
reference of validation check 1 logs `pooled_training_started`, `pooled_epoch_finished` for every epoch and
`pooled_training_finished`. Every epoch has the loss, and the balanced accuracy on the training and on the validation
records.

**What the log says from round 1 on.**

| Event | Answers |
|---|---|
| `round_opened` | who trains, before anyone does; only with `log.level: DEBUG`, for a round that never ends |
| `round_finished` | who was selected, offline, late, failed, rejected and averaged; the loss of every local epoch and the size of the update of each station; the weights and the state of the mechanism; how far the global model moved; the validation scores |
| `training_failed` | one failed try of a station, with its traceback in `details` and what followed |
| `updates_rejected` | which updates held NaN or infinite values |
| `rounds_finished` | per station how often each outcome followed its selection, and who was never part of the average |
| `stations_were_skipped` | a warning that the run went on without a station, so it should be repeated |
| `final_model_scored` | the test and validation scores, overall and per station, with the counts of right and wrong predictions behind them |
| `run_measured` | the measures of `summary.json`: which stations took part least, are below the target and have the lowest scores, the quartiles of the round durations, and why a field is empty |
| `nobody_ever_took_part` | a warning that no update was averaged in any round, so the final model is the first one |
| `flower_message` | an error that Flower reported by itself |
| `point_saved` | after which round a point was saved and why; its size and the seconds it took are in `clock` |
| `run_continued` | after which round the run goes on, and which try saved the point |
| `point_refused` | a warning that a saved point was not used, and why: it is damaged, or it comes from other settings, another seed, other data, other code, other package versions or another processor |
| `point_not_saved` | a warning that the disk took no point; the run goes on |

A round's line in `log.txt` names the stations by position, for example `round 6: averaged 5, 6, 14; offline 12,
19; validation balanced accuracy 0.412`. `round_finished` also lists everyone who was online in that round, also
those who were not selected. Right after the settings are written, `arithmetic_noted` holds the `arithmetic` part of
`provenance.json` in its `clock`, because it differs between computers.

The tables are written when a run ends. Until then `round_finished` is the only record of its rounds, so a run
that was stopped can still be read up to its last round. In a run that was stopped and went on, the events of the
rounds before are in `earlier_tries/<n>/events.jsonl`. After a power cut the same round can be in two of the logs, because
the rounds after the last saved point were done again, with the same result. The tables hold every round once.

**What a validation check says.** `validation_started` has the limits it judges by, and `validation_finished`
every rule with its limit, what was found and the verdict. In between, check 1 logs `exact_case_checked`,
`pooled_trainings_found`, `pooled_training_ended` for every pooled training, the events of an experiment for the
federated runs, `trainings_compared` with both gaps, the scores of every seed and how long each side trained, and
`overfitting_looked_for` with the pooled model's scores in training and in validation after every pass. Check 2 logs
`availability_checked` for every scenario, with the result under the original rule and the spread of the number
of stations online beside it, and `wrong_generator_checked` for every
generator that is wrong on purpose. Check 3 logs the events of an experiment for its runs, `floor_audited` for every
seed, with the rounds and stations of every broken rule, the rounds with more than K behind and the floor's share of the
places, and `wrong_floor_checked` for every mistake that is put in on purpose. Check 4 logs `mechanism_checked` for each
of the three mechanisms, with every rule, the settings and expected numbers of each case and a code of all its
selections, and `wrong_mechanism_checked` for every planted mistake, with the rules that noticed it. A failed check is a
`WARNING`, its report is written all the same, and the
command ends with exit status 4. Exit status 5 means that a training is missing: the same command keeps the finished
ones and goes on.

**What stops a command.** The last event is `stopped` when an error, Ctrl+C, the computer's own stop signal (a
shutdown, a job scheduler, `kill`) or a closed terminal ended the command, with the reason. The exit status is then 130
for Ctrl+C, 143 for the stop signal and 129 for a closed terminal, and a stopped run keeps its `unfinished_` folder. Only a
program that is killed outright, a power cut, or a closed window on Windows leaves a log without a last word.

**Following one station.** Stations are positions 0 to 46, in the order of `tiers.json` in the run folder, which
has their ids and tiers. This prints what happened to one of them in every round. Change the first two lines:

```python
RUN = "runs/exp1/CONDITION/seed_0"
STATION = 12

from pathlib import Path

from ambagai.logging.read_events import read_events

OUTCOMES = ("averaged", "failed", "rejected", "late", "offline")
for event in read_events(Path(RUN) / "events.jsonl"):
    if event["event"] == "round_finished":
        now, key = event["data"], str(STATION)
        outcome = next((name for name in OUTCOMES if STATION in now[name]), "not selected")
        online = "online" if STATION in now["online"] else "offline"
        losses, moved = now["epoch_losses"].get(key), now["update_sizes"].get(key)
        print(now["round"], online, outcome, "losses", losses, "moved the model by", moved)
```

The losses are the mean training loss of each local epoch. A large last number says that the station's own data
pulls the model away from the others. For a run that was stopped, `RUN` is its `unfinished_seed_0` folder.

**Size.** One event per thing that happened, not per station or per row: a round is one event with lists in it.
A run of 150 rounds with K = 10 writes about 240 kB: 20 kB of `log.txt` and 219 kB of `events.jsonl`.

## `rounds.parquet` schema

Stations are positions 0 to 46 in the order of `tiers.json`, and every list is in ascending order. A
selected station can end in one of five ways, and the lists keep them apart:

- offline: in `unreachable`;
- online but too late, where late updates are dropped: in `timeouts`, not in `returned`;
- online, but both of its tries to train failed: in `failed`, not in `returned`;
- it answered, but its model holds NaN or infinite values: in `returned` and `rejected`;
- it answered and its model was averaged: in `returned` and `aggregated`.

The participation rate (Eq 3.17) is computed from `aggregated`.

| Column | Type | Meaning |
|---|---|---|
| `round` | int | t = 1..T |
| `n_checked_in` | int | size of V(t) |
| `checked_in` | list[int] | V(t) as the mechanism saw it, so empty for availability-blind selectors |
| `available_all` | list[int] | V(t), for every selector |
| `selected` | list[int] | S(t) |
| `floor_set_size` | int | size of F(t). Above K some stations of F(t) have to wait, and the event `floor_over_full` says how many |
| `floor_picks` | list[int] | stations taken through the floor |
| `returned` | list[int] | selected stations that answered with a model |
| `rejected` | list[int] | returned stations whose model holds NaN or infinite values; left out of the average. Empty in a normal round |
| `aggregated` | list[int] | A(t), returned minus rejected: the stations whose update was averaged |
| `timeouts` | list[int] | selected, available, d(s, t) > D (they still return unless `timing.timeout_reachable = true`); d(s, t) = d(s) without noise |
| `unreachable` | list[int] | selected, not available |
| `failed` | list[int] | selected stations that should have answered but failed twice; the round then lasts until D. Empty in a normal round |
| `duration` | float | simulated round duration |
| `cum_time` | float | running total |
| `val_ba` | float | pooled validation BA after aggregation |
| `val_recall_below`, `val_recall_usual`, `val_recall_surge` | float | per-class recall |
| `val_loss`, `val_loss_weighted` | float | pooled validation loss, unweighted and class-weighted |
| `h_r` | float | F3AST selection variance (null for others) |
| `floor_deficit` | float | how many selections the station furthest behind the floor is short of rho x t before the round, over all 47 stations, online or not; 0 when none is behind, null without a floor |
| `weight_sum` | float | sum of aggregation weights used; 1 for FedAvg, 0 when nothing was averaged |
| `model_change` | float | distance between the global model before and after the round (below) |

A validation column is null in a round where that score was not computed. Missing numbers are always null,
never NaN, so two runs of one seed give the same bytes.

## `station_rounds.parquet` schema

| Column | Type | Meaning |
|---|---|---|
| `round`, `station` | int | t and a selected station |
| `returned` | bool | the station answered with a model |
| `reason` | string | `ok` (averaged), `unavailable`, `timeout` (only when `timing.timeout_reachable = true`), `failed` (both tries) or `rejected` |
| `round_time` | float | d(s, t); d(s) without noise |
| `train_loss` | float | mean training loss; null when the station did not train or has no training rows |
| `epoch_losses` | list[float] | the same for each local epoch, in order; empty when the station did not train |
| `update_size` | float | distance between the model the station sent back and the one it received; null when it sent none or a broken one |
| `weight` | float | aggregation weight used, 0 when the update was not averaged |

The distance between two models is one number over all their parameters:

```
distance = sqrt( (a1 - b1)^2 + (a2 - b2)^2 + ... )
```

Take the difference of every pair of parameters, square it, add the squares up and take the root. With only two
parameters that moved by 3 and by 4, the distance is the root of 9 + 16 = 25, which is 5. A large `update_size`
at one station says that its own data pulls the model away from the others, which is expected with uneven data.

## `training_failures.parquet` schema

One row per failed try, in the order of round, station and try. The file is always there, so no rows means that
nothing failed. The traceback is only in the event log, because it differs between the engines and the table does
not.

| Column | Type | Meaning |
|---|---|---|
| `round`, `station` | int | t and the station |
| `attempt` | int | which try failed, 1 or 2 |
| `kind` | string | `error` (the training raised one), `worker_died` (its process ended) or `no_answer` (it did not finish in time) |
| `error` | string | the error's class, for example `MemoryError`; empty for the other kinds |
| `message` | string | the error's own text without folder names, or a fixed sentence for the other kinds |
| `outcome` | string | `recovered` (the second try worked) or `skipped` (both failed), the same on every row of that station and round |
| `epochs_kept` | int | how many finished epochs the next try took over from a saved point instead of repeating them; 0 when it started from the beginning or no try followed |

## `mechanism_state.parquet` schema

| Column | Type | Meaning |
|---|---|---|
| `round`, `station` | int | t and one of the 47 stations |
| `rate` | float | r(s, t) as used in round t (F3AST) |
| `queue` | float | length of the virtual queue that round t was selected with (RBCS-F) |
| `probability` | float | selection probability in round t; 1 for a floor pick (E3CS) |
| `score` | float | selection score of the stations that were scored; for E3CS the natural logarithm of its weight, 0 at the start |
| `time_expected` | float | exchange time the mechanism expects of the station, in the paper's seconds: 4.6 is the median station (RBCS-F) |
| `time_lowest` | float | lowest exchange time it still thinks possible, in the same seconds, the value its choice uses (RBCS-F) |
| `weight_sum` | float | the round's `weight_sum` again, beside the state that produced it |

A column the mechanism does not have is null. The baseline fills only `weight_sum`.

## Completeness check (Ch3 3.5.5)

`ambagai results check <experiment>` verifies every expected (condition, seed) folder exists, has a
`summary.json`, T rows in `rounds.parquet`, and matching config hashes, and that paired runs share
availability and timing hashes. Analysis refuses to run until this passes.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    PLAN["The plan: every condition and seed,<br/>settings as in the runs<br/>experiments/completeness.py"]
    LOOK{"Is every run there,<br/>whole, on today's data,<br/>with every station?"}
    MORE{"Do more runs follow?<br/>Experiment 2, past the edge"}
    NAMED["Each one is named<br/>with what to do"]
    PAIRS["Did compared runs meet the same<br/>outages, times and first model?<br/>experiments/pairing.py"]
    VERDICT{"Anything<br/>wrong?"}
    FULL(["Passed: the full set<br/>The report writes results"])
    SMALL(["Passed as a small version<br/>The report is a trial"])
    TRIAL(["Not passed: the report is<br/>a trial and says why"])
    STOP(["Not passed:<br/>the report stops"])

    PLAN --> LOOK
    LOOK -->|"all finished"| MORE
    MORE -->|"yes"| LOOK
    MORE -->|"no"| PAIRS
    LOOK -->|"some are not"| NAMED
    NAMED --> PAIRS
    PAIRS --> VERDICT
    VERDICT -->|"no, own settings"| FULL
    VERDICT -->|"no, other settings"| SMALL
    VERDICT -->|"missing, incomplete, outdated"| TRIAL
    VERDICT -->|"damaged, not comparable"| STOP

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class MORE,SMALL,TRIAL later
```

Read it from the top; the command is `ambagai results check`. Yellow is what the original plan did not have: it only knew
passed, or not passed and stopped.

How it works (`experiments/completeness.py`, with the pairs in `experiments/pairing.py`):

- **One list of runs.** The runs come from the plan that `ambagai exp` follows, and each folder is judged by the function that
  decides there whether a run is done again. The check, the plan and the reports can therefore not disagree about what is
  finished. All files of a run are read and compared with each other, not only the two named above.
- **States.** *missing* (also when it was stopped half way), *damaged* (also when its summary has no value for a measure that the
  experiment's tables or choice need, as in a run from an older version), *incomplete* (it went on without a station that failed
  twice) and *outdated* (it read another build of the prepared data).
- **Pairs.** Under one seed, runs that differ only in the selection and in K must have had the same stations online in every
  round. Runs that may also differ in the availability scenario must have the same station times, deadline and first model. That
  covers every comparison: the scenarios of Experiment 1 with S0, the configurations of Experiment 2, and both approaches in
  Experiment 3. The tiers come from the stations' records, so they must be the same under every seed too, unless `tiers.assignment`
  is `random`. `ambagai exp` makes the same comparison before it concludes anything, tau and the choice of Experiment 2 among it.
- **Runs of another experiment.** Experiment 3 counts the baseline runs of Experiment 1 as its plan does, and they are checked in the same way.
- **Extra runs.** Finished runs with other settings or seeds are named and change nothing. A folder that would stop every report, such as
  a run that was copied into the place of another seed, keeps the check from passing.
- **A small version** is a set with other settings than the experiment's own. It can pass, and the screen, the log
  (`full_set: false`) and the table of `results collect` say that it is not the full set.
- **Without the prepared data** on the computer, for example where only the run folders were sent, the runs are compared with each other:
  all have to have read the same build. The screen says so.
- The exit status is 0 when it passed, also as a small version, and 4 when it did not.

**What "refuses" means.** `ambagai results report` makes the check first. Damaged runs and pairs that met different conditions stop it. With
anything else that is open it writes a trial, as before, with the reason in every file, and no comparison is tested while a run is
missing. So no result exists without a check that passed, and a look at the runs so far stays possible. Two more cases stop a report
before it writes its first file: some of its runs read another build of the prepared data than the others, or the stations' tiers were
drawn anew for each seed, so that a figure has no one colour for a station.

## Aggregation and reporting

- `ambagai results collect <experiment>` builds `results/<experiment>/runs.parquet` (one row per run). It takes the runs from the
  completeness check and names those it lacks, on the screen, in the log and in `runs.meta.json` beside it. While runs are
  missing, or with other settings than the experiment's own, the table goes to `results/<experiment>/trial/` (Experiment 3: into the folder of
  the setup). Git ignores it, because the same command makes it again from the run folders. The reports don't read it. Its columns:

  | Columns | Meaning |
  |---|---|
  | `is_trial` | whether these numbers are no results |
  | `experiment`, `condition`, `state` | in whose folder the run is, its short name, and the state from the check; a damaged run has no row |
  | `selection.mechanism`, `fl.K`, `selection.floor.rho`, `availability.scenario`, `engine.name` and every setting that the experiment varies | the run's settings under their config keys; the floor is 0 for the baseline, which has none |
  | every field of `summary.json` | a value per tier has a column for each, such as `tier_mean_ba.low`; `u` and the other values per station are lists by position; `station_ba_flags` is JSON text; the validation curve stays in the run folder |
  | `tau`, `time_to_tau`, `reached_tau` | worked out with `results/tau.json` where the experiment has the baseline; empty until Experiment 1 is complete |
  | `availability_code`, `timing_code`, `first_model_hash`, `data_hash` | equal in two rows when the runs met the same conditions |
  | `git_commit`, `git_dirty` | the code of the run |
- `ambagai results report --experiment <experiment>` writes tables as CSV and Markdown
  (`results/<experiment>/tables/`) and figures as PNG and PDF (`results/<experiment>/figures/`), using
  `reporting/style.mplstyle` (serif font, 300 dpi, colour-blind safe palette). The colour and the marker of each tier
  are in `reporting/looks.py`, for every figure of the project. Every figure is drawn and saved inside `thesis_style()`,
  also those of the validation checks and the notebooks, so none sets a font or a resolution of its own.
- A report uses only runs with exactly the settings it was asked for: the experiment's own, changed by `--config` and
  `--set` as they were for the runs. Runs with other settings or seeds are left out and named in the log
  (`runs_grouped`), and runs on another build of the prepared data stop it.
- The numbers are results only when the settings are fixed and the experiment's own, every planned run is there, and
  no run went on without a station. Until then everything goes into `results/<experiment>/trial/`, which git ignores.
- An experiment whose later runs depend on the earlier ones, as Experiment 2 past the edge of its grid, says in its report
  which conditions follow (`Report.further`). The report looks for those runs as well, and it is a trial until they are there.
- Runs from more than one kind of processor, set of package versions or version of the code may stand in one table,
  but the table and the log (`runs_from_different_sources`) warn of it, because the last digits can differ.
- A table that a new report does not have, such as T-exp2-best without a winner, is removed when an earlier report left it, and
  the log says so (`table_removed`). Nothing in a folder then contradicts the newest tables.
- The same runs give the same bytes: figures hold no time and no version, and their fonts come with matplotlib.
- Number formatting: BA and rates to 3 decimals in tables, p values to 3 decimals with "< 0.001".
- Every table file gets a sidecar `.meta.json` naming the runs and config hashes it came from, so a number
  in the thesis can be traced back to its runs. It has `title`, `trial`, `why_trial`, `code` (git commit and
  whether files differed from it) and, for each run, its condition, seed, engine, config hash and model hash.
  The three data tables come from the prepared data and not from runs, so their file names the build instead: its
  name, its manifests and the settings behind it (`reporting/data_tables.py`).
- The CSV keeps every digit; the three decimals are for the Markdown file.
- A table or figure whose numbers are not results is marked `TRIAL, NOT A RESULT` in its title, in the first
  column of its CSV and in its `.meta.json`, with the reasons.
- Everything that comes after the runs reads them with `ambagai.logging.finished_run`: `open_run(folder)` for one
  run, `find_runs("runs/exp1")` for all of an experiment. Runs that are not finished are left out and named in the
  log. Opening a run compares its three main files, also when only a score is read afterwards: the settings must
  have the config hash of the summary, and `rounds.parquet` its number of rounds. A run that is damaged or changed,
  has an unknown field, or lies in the folder of another seed or condition stops the reading, because it would give
  a number like any other. The hash is worked out from the settings file alone, so runs from before the newest
  config keys stay readable. A metric that did not exist yet when a run was made reads as null, and the log names
  it. A table or figure calls `require_fields(runs, names)` first, which stops and names the runs that lack a value.

- A trial, which is an experiment run with `--set` for a setting of the study, has its files in
  `results/<experiment>/trial/`, so it never replaces a result. Another list of seeds than the experiment's own is a
  trial too, also a longer one. `ambagai exp` and `ambagai results report` decide with the same function.

### All results again from one command

`ambagai results all` makes every table and figure of Experiments 1 to 3 again from the run folders, for checkpoint CP7. It
trains nothing.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    ONE(["Runs of Experiment 1<br/>runs/exp1/"])
    TWO(["Runs of Experiment 2<br/>runs/exp2/"])
    THREE(["Runs of Experiment 3<br/>runs/exp3/"])
    CHECK{"One after the other:<br/>is every run there?<br/>experiments/completeness.py"}
    LACKS["Named, with what it leaves open.<br/>The others go on<br/>study/remake.py"]
    TAU(["results/tau.json"])
    CHOICE(["results/exp2_choice.json"])
    FIRST["Report of Experiment 1"]
    SECOND["Report of Experiment 2"]
    THIRD["Report of Experiment 3"]
    SENS(["Runs of the sensitivity variants,<br/>once one of them is begun"])
    EACH["Report of each variant"]
    HOLDS["Robustness tables, T-sens<br/>study/robustness.py"]

    ONE --> CHECK
    TWO --> CHECK
    THREE --> CHECK
    SENS --> CHECK
    CHECK -->|"no"| LACKS
    CHECK -->|"Experiment 1"| TAU
    CHECK -->|"Experiment 2"| CHOICE
    CHECK -->|"Experiment 3"| THIRD
    TAU --> FIRST
    CHOICE --> SECOND
    TAU --> THIRD
    CHOICE --> THIRD
    CHECK -->|"variants"| EACH
    THIRD --> HOLDS
    EACH --> HOLDS

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class LACKS later
```

Read it from the top. Experiment 3 comes last because it reads what the first two have just written: the
threshold tau for its time to tau, and the mechanism, K and floor that it compares. The yellow box is not in the original plan.

- **One way to a number.** tau and the choice are written by the code that ends `ambagai exp`, and the tables by the code of
  `ambagai results report`. A test compares the bytes.
- **Runs that are missing** never stop the other experiments. The screen and the log (`experiment_remade`) say which
  experiment lacks what, which question that leaves open, and the command that goes on. Files of that experiment
  from before stay as they are.
- **A small version** takes the same `--set` values for all three, for example `--set "exp.seeds=[0,1]"` with the three values of
  `exp3.adapted`. Everything then goes into the folders `trial`.
- **The sensitivity runs** (M8) come after Experiment 3. While no variant has a run, nothing is asked about them, so Experiments 1 to 3 can be
  closed first, and a line says that they are not started. From the first run of any variant on, all seven are
  asked for, because the question whether the answer holds needs them all ([11](11-experiments.md#how-a-variant-is-run)).
- **The robustness tables** are the last step, from the same runs as the reports before them. A variant that lacks runs, cannot be used, or is not the
  main run with one change keeps its column, which says so, and the tables are then marked as not complete
  ([11](11-experiments.md#the-robustness-table)). The lines under `robustness:` on the screen name each of them.
- The exit status is 0 when all of them were made from every run that was asked for, 5 when runs are missing, and 3 when the runs of an
  experiment are damaged or cannot be compared. The log is in `results/logs/`.

### Do the results match their runs

`ambagai results verify` answers that for checkpoint CP7. It trains nothing and changes no result.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    STORED(["The files in results/"])
    RUNS(["The run folders"])
    AGAIN["Make every file again,<br/>in a folder that is thrown away<br/>study/remake.py"]
    MEAN["Average the main numbers once<br/>more, straight from summary.json<br/>study/second_count.py"]
    RECORD["What each run wrote down about<br/>its code: provenance.json<br/>study/origin_check.py"]
    FROZEN(["Settings that tuning and pilot<br/>fixed: docs/decisions.md"])
    SAME{"Is every value<br/>the same?<br/>study/compare.py"}
    CLEAN{"One clean checkout,<br/>frozen settings?"}
    PASS(["Passed, exit status 0"])
    DIFFER(["Each difference is named,<br/>exit status 6"])
    DOUBT(["Each doubt is named,<br/>exit status 4"])

    RUNS --> AGAIN
    RUNS --> MEAN
    RUNS --> RECORD
    STORED --> SAME
    AGAIN --> SAME
    MEAN --> SAME
    RECORD --> CLEAN
    FROZEN --> CLEAN
    SAME -->|"no"| DIFFER
    SAME -->|"yes"| CLEAN
    CLEAN -->|"no"| DOUBT
    CLEAN -->|"yes"| PASS

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class MEAN,RECORD,CLEAN,DOUBT later
```

Read it from the top. Yellow is not in the original plan: it asks for a rerun from a clean checkout with frozen settings, but not
for a command that looks whether it was one, nor for a second count.

- **Every file** of the three experiments, and of the sensitivity runs once they are begun, is compared, `tau.json` and `exp2_choice.json` too. Tables are compared cell by cell, JSON field
  by field, a PNG by its points and a PDF by its drawing. Numbers count as the same when they differ by less than a billionth of
  themselves, or by no more than 1e-15, which is what rounding leaves of a zero, because another processor can add up in another order. The code version in a `.meta.json` is left out:
  storing the results makes a commit of its own. A table or figure that the runs do not give is named as well.
- **The second count** is there because a table made again has the same mistake as the code that makes it. It reads only
  `summary.json` and averages the main columns of T-exp1, T-exp2 and T-exp3-measures, the two differences of T-exp3-verdict, and tau.
  Of T-sens it works out every difference in every column, its sign, and from the signs whether the finding is robust (`study/robustness_count.py`). The time to tau is not among
  them, because it is not in `summary.json`.
  Intervals and p values are tested against SciPy and statsmodels instead (chapter 10).
- **A clean checkout** means that every run has a commit and no uncommitted change, that no file that can change a run
  differs between the commits of the runs, and that today's settings are in a commit too. **Frozen settings** means that `configs/` has the values that `docs/decisions.md` records for the tuning and the
  pilot. That the runs have the settings of `configs/` needs no extra look, because a run is found by the hash of all its settings.
- **Several versions of the code** fail the check with exit status 4, also when every number matches its runs: that is not one
  checkout. The versions are named with their experiments, and so are the files. Files that can change a run are `src/ambagai/`, `configs/`,
  `pyproject.toml` and `uv.lock`. Several commits with the same code, for example because results were committed in between, are
  only said. So are several processors or sets of packages, as in the tables. [What to do](../run-experiments.md#when-the-runs-come-from-different-versions).
- **An experiment whose runs are not all here** is named as not checked, and the exit status is 5 when nothing worse was found.
  The others are checked, with its stored tau or choice.
- **A small version** is checked with the same `--set` values as its runs. It can pass, as a small version only.
  Files of full sets that are stored beside it are named as not looked at.
- The log is in `results/logs/`, with every difference.

### The archive of the run summaries

`ambagai results archive` keeps what is needed to follow a result when the run folders are gone (M9, T-M9-01). It trains nothing and changes
no result.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    META(["Every .meta.json in results/<br/>names its runs"])
    FIND["Find each named run<br/>trace/run_index.py"]
    HERE{"Is its folder on<br/>this computer?"}
    PACK["Pack three small files per run<br/>trace/archive.py"]
    OLD{"In the list<br/>from before?"}
    KEEP(["The archive from before stays,<br/>so that it loses no run"])
    LOST(["The run is named as lost,<br/>exit status 5"])
    ZIP(["results/run-summaries/<br/>one .zip for each experiment,<br/>kept off GitHub"])
    LIST(["results/run-summaries/<br/>the list of runs, .csv and<br/>.meta.json, for the repository"])

    META --> FIND
    FIND --> HERE
    HERE -->|"yes"| PACK
    HERE -->|"no"| OLD
    OLD -->|"yes"| KEEP
    OLD -->|"no"| LOST
    PACK --> ZIP
    PACK --> LIST

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class OLD,KEEP,LIST later
```

Read it from the top. Yellow was not in the original plan, which asks for an archive of the summaries and no more.

- **Which runs:** those that the tables, figures, `tau.json` and `exp2_choice.json` name, and no others.
- **What is kept of a run:** `summary.json` with its measures, `config.resolved.yaml` with its settings and `provenance.json` with its code,
  packages and data. The raw data, the single rounds, the logs and the models stay out, and so does `tiers.json`, which has the station ids.
- **One measure is not in it:** the time to threshold. It needs tau, which is only known after Experiment 1, and the scores of every round. Both stay
  in the run folders, so keep those too: the packed runs in the Drive folder are what T-exp3 and F-6 can be made from again.
- **A run that two experiments have** is in the archive and the list of both, such as the chosen configuration of Experiment 2 under S2, which Experiment 3 has too.
- **The list** has one row per run: `condition_id`, `seed`, `config_hash`, `final_model_hash`, `commit` and the SHA-256 of its `summary.json`. The
  `.meta.json` beside it has the SHA-256 of the archive. So anyone with a clone can see which run a number came from, and whether an archive is the
  right one. No station is named in either (`tests/test_trace_archive.py` looks for every station id).
- **Off GitHub:** the archives, because a summary has one value for each station. Put them beside the dataset, as the full runs.
- **The same runs give the same archive**, byte for byte on one computer, because no time and no owner goes in. Another version of zlib can pack the same
  files differently, so a new archive always comes with a new list.
- **A small version** is archived with `--trial`, into `results/run-summaries/trial/`, which Git leaves out.

### From a result back to its runs

`ambagai results trace` is the check of checkpoint CP9. It changes nothing. `ambagai results verify` asks whether the numbers are right; this asks
where they come from.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    OUT(["Every table, figure and<br/>handed-on file in results/"])
    TEXT(["A text, such as the results<br/>chapter, with --chapter"])
    META{"Does a .meta.json name its runs,<br/>and are its files unchanged?<br/>trace/outputs.py"}
    GUIDE{"Does results/README.md<br/>say what it is for?<br/>trace/guide.py"}
    RUNS{"Is every run known, with the<br/>same settings and model?<br/>trace/run_index.py"}
    NUMBERS["Every number of the text that<br/>can be a result<br/>trace/quoted.py"]
    PLACE{"Does a table have it?<br/>trace/places.py"}
    ALL{"Is everything there<br/>that the guide names?"}
    PASS(["Passed, exit status 0"])
    MISSING(["Not complete: what is missing,<br/>with its command, exit status 5"])
    BROKEN(["Did not pass: every gap is<br/>named, exit status 4"])

    OUT --> META
    META -->|"yes"| GUIDE
    GUIDE -->|"yes"| RUNS
    RUNS -->|"yes"| ALL
    TEXT --> NUMBERS
    NUMBERS --> PLACE
    PLACE -->|"yes"| ALL
    META -->|"no"| BROKEN
    GUIDE -->|"no"| BROKEN
    RUNS -->|"no"| BROKEN
    PLACE -->|"no"| BROKEN
    ALL -->|"yes"| PASS
    ALL -->|"no"| MISSING

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class TEXT,NUMBERS,PLACE later
```

Read it from the top. Yellow was not in the original plan: CP9 asks that every number traces back, and does not say that a command looks for them.

- **A run is known** when its folder is here or a list of archived runs has it, with the same `config_hash` and `final_model_hash` as in the
  table. Another run under the same name does not count.
- **A changed number is noticed in every table, figure and report**, because the `.meta.json` has the SHA-256 of each file as it was written. Line ends
  of Windows don't count. That covers T-tune, T-pilot, the data tables and the four checks too, which `ambagai results verify` doesn't compare with
  their runs. It is a guard against mistakes: somebody who changes the file and its hash together is not noticed. `tau.json` and
  `exp2_choice.json` have no `.meta.json`, and there `ambagai results verify` notices a change.
- **Files from before January 2, 2027** have no hash and do not pass. One line counts them and names the commands that make them again.
- **The summary of a run that is here** has to be the one that was listed. When the folder holds another run with the same name, and a list has the right
  one, the run counts as listed and the folder is named.
- **The data tables and checks 2 and 4** have no runs. Their `.meta.json` names the build of the data, or the seed and the settings of the draw.
- **An archive that is here** has to be the one its list was made with.
- **With `--chapter FILE`** every number of a plain text file is looked for in the tables and in `configs/base.yaml`. Google Docs saves one under File,
  Download, Plain text. The screen shows each number with the first two places that have it, and the log has all of them.
- **With `--table exp3/tables/T-exp3`** the text is held against that table only, and against the settings. Then far fewer numbers are found by chance: in a
  small version about a fifth of the 1,000 below, and not nearly all. So save the text of one section and name the tables it is about. The option can
  be given several times. A name without its folder stands for every table that has it: `T-exp3` alone is also the one of each of the seven sensitivity runs, and
  then more than half are found by chance.
- **How a number matches:** a table's value is rounded to as many decimals as the text has. The sign is left out, because a text says "0.014 lower"
  where a table has -0.014. A percentage is compared with its fraction.
- **What is left out and counted:** years, dates, and the numbers of headings, tables, figures, equations and sections. A whole number that no result has is listed
  for a person to look at, and does not fail the check, because it can count anything.
- **What it cannot tell:** whether a number is the right one. Finding a number proves little: the results have so many that nearly every number with
  up to three decimals is somewhere in them. In a small version it was 978 of the 1,000 numbers from 0.000 to 0.999, and the command prints the
  share for the results it looked at. So it rarely notices a typing mistake, and a person has to compare every place it names with the sentence.
  Only the other answer is certain: a number that is in no result is wrong, or not from these results.
- **A small version** is checked with `--trial` too. It can pass, as a small version only, and is not asked for tau, which needs all ten seeds.

### One page for the thesis

`ambagai results export` puts every table and figure on one page, `results/thesis-tables.html`. It calculates nothing: a table comes from its `.md`
file, with the same rounding, and a figure from its `.png`. The pictures are part of the page, so it can be moved or sent as one file.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    FILES(["Tables and figures in results/"])
    GUIDE(["results/README.md:<br/>questions and measures"])
    SOUND{"Does it say where it<br/>comes from?<br/>trace/outputs.py"}
    READ["Read each table as it is shown<br/>export/shown_table.py"]
    LOOK["Give it the look of the thesis<br/>export/page.py"]
    PAGE(["One page, by research question<br/>export/thesis_page.py"])
    OUT(["Left out and named,<br/>exit status 5"])
    DOC(["Copied into the<br/>thesis document by hand"])

    FILES --> SOUND
    SOUND -->|"no"| OUT
    SOUND -->|"yes"| READ
    READ --> LOOK
    GUIDE --> PAGE
    LOOK --> PAGE
    PAGE --> DOC
```

Read it from the top.

- **The look** is that of the thesis document on January 2, 2027: Times New Roman, 12 points, 10 in a table with more than 6 columns and 9 with more
  than 9, black lines of one point all round, bold headings, and the caption above a table and below a figure. Figures have had their style since M4
  (`reporting/style.mplstyle`).
- **Only for copying:** the grey lines say which file it is, which measure of Chapter 3 it shows, and whether a table is too wide for a page in portrait.
- **Off GitHub**, because T-data-3 has one row for each station. Everybody with a clone can make the page again.
- **Trials** get a page of their own with `--trial`, and every caption on it begins with "TRIAL, NOT A RESULT". The first row of each table says it too,
  across its whole width, because only the table itself comes along when it is copied. A figure has the mark in the picture.

### What the log of a report says about significance

Everything that a table says about significance can be worked out again from the report's log.

| Event | Says |
|---|---|
| `pairs_compared` | one comparison: the value of every seed on both sides, the differences, the seeds left out, the number of equal pairs, the rank sums, the mean difference with its interval, p, corrected p, the family and the outcome, which is `cannot decide` when so few pairs and so many tests could not have been significant. A warning when a pair was left out |
| `family_corrected` | how many tests were corrected together, how many are significant, and the smallest corrected p that was possible. A warning when that is above `stats.alpha`, because then no test could succeed |
| `outperform_judged` | both halves of the rule for RQ5 in one scenario, and whether the seeds could decide it |
| `scenarios_not_compared` | a warning that Experiment 1 was not compared with S0, and which runs are missing |
| `pairs_checked` | Experiment 3: how many pairs met the same conditions, with their seeds; a warning when a scenario has no pair |
| `approaches_not_compared` | a warning that Experiment 3 has no paired comparison yet, and what it waits for |
| `tau_times` | tau, where it comes from (the main one, or a surge variant's own), the first round in which each run reached it, and the runs that never did |
| `tau_not_used` | a warning that the time to tau stays open, and why |
| `runs_expected`, `runs_not_usable`, `paired_runs_compared`, `extra_runs`, `completeness_checked` | the completeness check, which `results check` and `results collect` log in the same way: the planned runs; those that do not count, by state and with the reason; what paired runs should share and do not; what else is in the folder; the verdict with what to do |
| `run_table_written`, `run_table_left_out` | `results collect`: how many of the planned runs are in the table |
| `experiment_remade` | `results all`: what became of each experiment, how many runs are behind it, the files, and what it leaves open |
| `results_compared`, `numbers_counted_again` | `results verify`: how many values of every file were compared with the runs, and how many numbers were worked out once more from the summaries |
| `results_differ` | a warning for each file that does not say what the runs say, with every place |
| `runs_origin_checked` | the commits with the runs of each experiment, the files that differ between them, the frozen settings, every doubt and every remark |
| `results_verified` | the verdict, and which experiments could not be checked |
| `finding_judged` | T-sens: one measure in one scenario, with its mean difference in the main run and in every variant, whether it is robust, and the variants in which it flips, is zero or has no number. Of the flips, those where both intervals leave out zero are named once more. A flip is a warning |
| `verdict_held_against_variants` | T-sens: whether the outperform verdict of a scenario is the same in every variant, and where it changes or is open. A change is a warning |
| `robustness_judged` | T-sens: how many findings are robust and how many verdicts stay the same |
| `same_numbers_as_main_run` | for each variant, the findings in which it has the main run's value in every seed, so that it agrees by itself |
| `variant_not_comparable` | an error: a variant that is not the main run with its one change, with every difference |
| `robustness_made`, `robustness_left_out` | which columns of T-sens have numbers, why the others have none, and the files written; or why there is no table at all |
| `runs_archived`, `archive_left`, `runs_not_found` | `results archive`: the files of each experiment with the number of their runs; an archive from before that stays, and why; a warning with every run that nobody has |
| `output_traced` | `results trace`: one table, figure or file with the number of its runs, its question in the guide, and every problem. A problem is a warning |
| `results_traced` | the verdict, how many runs were found where, and what the guide names and is not there |
| `thesis_page_written` | `results export`: what is on the page; a warning with everything that was left out, and why |
| `number_traced`, `chapter_traced` | one number of a text with its line and every place that has it, a warning when none has; then how many were found |
| `figure_left_out` | a figure that these runs have nothing for, such as F-5 without S4 |

### What the log of an experiment holds

| Event | Says |
|---|---|
| `checkout_not_clean` | a warning before the first run that files a run uses are in no commit, so nobody could repeat the runs from GitHub |
| `plan_made` | the conditions with their settings, the seeds, the engine and how many runs that makes |
| `adapted_setup` | Experiment 3 only: the mechanism, K and floor that the baseline is compared with, and which of them were given by hand; a warning when K of 47 stations cannot keep that floor |
| `runs_at_once` | how many runs go side by side, with the cores and the free memory behind the number |
| `runs_found` | how many of the runs are finished, missing, damaged or skipped a station, before each try |
| `run_set_aside` | a run that is done again: the damaged file, or how many trainings were skipped, and where the old folder is |
| `same_validation_rows` | that the data for both input windows has the same validation rows, and how many |
| `run_finished`, `run_failed` | each run with its validation score, or its error in one line; the traceback is in the run's own log |
| `runs_left` | the runs that failed twice, when the experiment cannot be concluded |
| `paired_runs_compared` | that runs which are compared met the same conditions; a difference is a warning and stops the experiment before it concludes |
| `runs_come_from` | the code versions and computers behind the runs, with a warning when there is more than one |
| `setting_scored` | every combination of the tuning grid: rank, mean, spread, the score of each seed, size |
| `setting_chosen` | the rule, the first combination, how far it is ahead, and the best of each model |
| `bandwidth_set` | the four numbers behind the median bandwidth |
| `rise_measured` | both means of the pilot's rule for each T, the rise, and that of every seed |
| `tau_written` | tau with the ten scores it comes from |
| `tau_skipped` | that a trial gives no tau, and what made it a trial |
| `pilot_measured` | Experiment 2: the numbers of each mechanism's pilot, and how many configurations follow |
| `floor_broken` | Experiment 2, `ERROR`: a configuration whose floor broke its own rule, which stops everything |
| `grid_extended` | Experiment 2: the best configuration so far lies on the edge, and the settings that are added |
| `configuration_ranked` | Experiment 2: every configuration with its rank, whether it is feasible, and its score and lowest participation in every seed |
| `configuration_chosen`, `nothing_chosen` | Experiment 2: the rule, the target, the winner, how far it is ahead, what only the order of a tie decided, and the best of each mechanism |
| `choice_written` | that `exp2_choice.json` was written, and whether it is only a trial |
| `settings_frozen` | what was written to `configs/base.yaml` |
| `experiment_concluded` | the result in a few lines and the files written |

## Decision and change logs

- `docs/decisions.md`: dated entries for every choice Yash makes (label series, mechanism, model, software,
  tuned values, T), with the run IDs that support it. Ch3 says the choices and reasons are reported with
  the results; this file is their source.
- `docs/mechanism_review.md`: Objective 1 record, one table per mechanism against the five criteria
  (Ch3 3.2), with page references, extended during implementation (Ch3 3.4: every check is added).
