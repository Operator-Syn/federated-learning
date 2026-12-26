# 12. Logging, Reproducibility and Reporting (modules `logging`, `reporting`)

Source: Ch3 3.4.1 (logger records selected, available and aggregated stations, round duration and
validation results every round), 3.5.5 (completeness check before analysis, presentation formats).

## Run folder

```
runs/<experiment>/<condition_id>/seed_<k>/
  config.resolved.yaml     # full config after overrides
  provenance.json          # git commit, dirty flag, library versions, start/end time, host, config hash, data manifest hashes
  availability.npy         # bool [T, 47]
  timing.json              # u, b, d (47 each), D, model size B, n_stations_d_gt_D
  tiers.json               # tier per station, assigned probabilities
  round_times.npy          # noise sensitivity runs only: float [T, 47], d(s, t); row t - 1 is round t
  round_noise.json         # noise sensitivity runs only: level, T, D, late_share, n_stations_ever_late, late_rounds per station
  rounds.parquet           # one row per round (schema below)
  station_rounds.parquet   # one row per (round, selected station): returned?, reason (ok, unavailable, timeout; timeout only when `timing.timeout_reachable = true`), d(s), train loss, weight used
  mechanism_state.parquet  # per round per station: r(s,t), queue, probability, as the mechanism has
  summary.json             # run-level metrics (10-evaluation-metrics-statistics.md)
  final_model.pt           # optional
  log.txt
```

`condition_id` is a short readable name plus a hash of the resolved config, for example
`exp2_f3ast_K10_rho0.10_S2_3f9a1c`.

## `rounds.parquet` schema

| Column | Type | Meaning |
|---|---|---|
| `round` | int | t = 1..T |
| `n_checked_in` | int | size of V(t) |
| `checked_in` | list[int] | V(t) (or empty for availability-blind selectors, with `available_all` kept anyway) |
| `selected` | list[int] | S(t) |
| `floor_set_size` | int | size of F(t) |
| `floor_picks` | list[int] | stations taken through the floor |
| `returned` | list[int] | A(t) |
| `timeouts` | list[int] | selected, available, d(s, t) > D (they still return unless `timing.timeout_reachable = true`); d(s, t) = d(s) without noise |
| `unreachable` | list[int] | selected, not available |
| `duration` | float | simulated round duration |
| `cum_time` | float | running total |
| `val_ba` | float | pooled validation BA after aggregation |
| `val_recall_below`, `val_recall_usual`, `val_recall_surge` | float | per-class recall |
| `val_loss` | float | pooled validation loss (unweighted and class-weighted) |
| `h_r` | float | F3AST selection variance (null for others) |
| `weight_sum` | float | sum of aggregation weights used |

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
