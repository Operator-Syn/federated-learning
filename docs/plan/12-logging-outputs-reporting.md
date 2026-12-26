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
  log.txt                  # start, hash of the first model, warnings, every failed try with its traceback (no folder names), end or the reason the run stopped, times in UTC
```

`condition_id` is a short readable name plus a hash of the resolved config, for example
`f3ast_S2_K10_rho0.1_3f9a1c42`. The hash leaves out two keys. `timing.model_size` follows from the model and
the features, which are hashed, so a run has the same id before and after its model is built. The size
itself is `B` in `timing.json` and `timing.model_size` in `config.resolved.yaml`. `engine.workers` changes
the speed of a run and none of its results, so a condition has one id on every computer.

**A folder named `seed_<k>` is a complete run.** A run works in `unfinished_seed_<k>` beside it and gets
the final name in one step, after every expected file is there and on the disk. A run that was stopped
leaves only the `unfinished_` folder, and starting it again begins from an empty one. A finished folder is
never overwritten, whatever the settings, and two processes cannot work in the same one: the running one
holds `unfinished_seed_<k>.lock` beside it. A killed run can leave that file behind; it blocks nobody. All of
this works on Linux, macOS and Windows.

With `log.round_level: summary` a run writes `rounds.parquet` and `training_failures.parquet` and leaves out
the other two tables.

`provenance.json` names no person, folder or computer: `host` holds a short code made from the computer's
name, the system, the processor type and the number of cores. `commit` and `dirty` are null when the code
is not in a git checkout. `data_manifests` has the SHA-256 of the workbook list, of the clients manifest
and of the manifest with the hash of every client file.

`summary.json` has `condition_id`, `config_hash`, `seed`, `T`, `D`, `n_stations_d_gt_D` and
`final_model_hash` (SHA-256 of the final global model's parameters), then the failure counts, then every
metric field of chapter 10. The failure counts are `n_failed_attempts` (tries that failed),
`n_recovered_trainings` (a second try worked), `n_skipped_trainings` (both tries failed) and
`has_skipped_trainings`. A run with `has_skipped_trainings: true` should be repeated before its numbers are used.
A field that was not computed is null.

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
| `floor_set_size` | int | size of F(t) |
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
| `weight_sum` | float | sum of aggregation weights used; 1 for FedAvg, 0 when nothing was averaged |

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
| `weight` | float | aggregation weight used, 0 when the update was not averaged |

## `training_failures.parquet` schema

One row per failed try, in the order of round, station and try. The file is always there, so no rows means that
nothing failed. The traceback is only in `log.txt`, because it differs between the engines and the table does not.

| Column | Type | Meaning |
|---|---|---|
| `round`, `station` | int | t and the station |
| `attempt` | int | which try failed, 1 or 2 |
| `kind` | string | `error` (the training raised one), `worker_died` (its process ended) or `no_answer` (it did not finish in time) |
| `error` | string | the error's class, for example `MemoryError`; empty for the other kinds |
| `message` | string | the error's own text without folder names, or a fixed sentence for the other kinds |
| `outcome` | string | `recovered` (the second try worked) or `skipped` (both failed), the same on every row of that station and round |

## `mechanism_state.parquet` schema

| Column | Type | Meaning |
|---|---|---|
| `round`, `station` | int | t and one of the 47 stations |
| `rate` | float | r(s, t) as used in round t (F3AST) |
| `queue` | float | virtual queue (RBCS-F) |
| `probability` | float | selection probability (E3CS) |
| `score` | float | selection score of the stations that were scored |
| `weight_sum` | float | the round's `weight_sum` again, beside the state that produced it |

A column the mechanism does not have is null. The baseline fills only `weight_sum`.

## Completeness check (Ch3 3.5.5)

`ambagai results check <experiment>` verifies every expected (condition, seed) folder exists, has a
`summary.json`, T rows in `rounds.parquet`, and matching config hashes, and that paired runs share
availability and timing hashes. Analysis refuses to run until this passes.

## Aggregation and reporting

- `ambagai results collect <experiment>` builds `results/<experiment>/runs.parquet` (one row per run).
- `ambagai results report <experiment>` writes tables as CSV and Markdown (`results/<experiment>/tables/`)
  and figures as PNG and PDF (`results/<experiment>/figures/`), using `reporting/style.mplstyle`
  (serif font, 300 dpi, colour-blind safe palette, tiers in a fixed colour order).
- Number formatting: BA and rates to 3 decimals in tables, p values to 3 decimals with "< 0.001".
- Every table file gets a sidecar `.meta.json` naming the runs and config hashes it came from, so a number
  in the thesis can be traced back to its runs.

## Decision and change logs

- `docs/decisions.md`: dated entries for every choice Yash makes (label series, mechanism, model, software,
  tuned values, T), with the run IDs that support it. Ch3 says the choices and reasons are reported with
  the results; this file is their source.
- `docs/mechanism_review.md`: Objective 1 record, one table per mechanism against the five criteria
  (Ch3 3.2), with page references, extended during implementation (Ch3 3.4: every check is added).
