# 04. Configuration Reference

Every setting the chapters name, plus the settings the code needs that the chapters leave open.
"Source" points to the thesis section. `ASSUMPTION` means the chapters do not fix the value; `OPEN`
means the chapters disagree with each other or with the data checks (see `15-assumptions-and-open-questions.md`).

Configs are layered: `configs/base.yaml` holds the defaults below; an experiment YAML overrides a few keys;
the CLI can override any key (`--set fl.K=5`). The resolved config is saved with every run.

## How a setting finds its code

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    BASE(["configs/base.yaml<br/>every default"])
    EXP(["configs/experiments/exp1.yaml<br/>what the experiment changes"])
    SET(["--config and --set<br/>what you change by hand"])
    LOAD["Put the layers on top of each other<br/>config/loader.py"]
    CHECK["Refuse unknown keys and bad values<br/>config/schema.py"]
    REG["Look up the module of each option<br/>config/registry.py"]
    CODE["For example S2 in<br/>availability/scenarios.py"]
    HASH(["Name of the condition with a hash<br/>of its settings: condition_id"])

    BASE --> LOAD
    EXP --> LOAD
    SET --> LOAD
    LOAD --> CHECK
    CHECK --> REG
    CHECK --> HASH
    REG --> CODE
```

Read it from the top. A later layer wins over an earlier one, so `--set` beats the experiment file and the experiment
file beats `configs/base.yaml`. The registry is why an option is switched with one word in the config. Modules are
named from inside `src/ambagai/`, here and in every other diagram of the plan.

## data

| Key | Default | Allowed | Source |
|---|---|---|---|
| `data.raw_dir` | `data/raw` | path | n/a |
| `data.window` | `[2024-01, 2025-12]` | year-month pair | Ch3 3.3, App A |
| `data.year_relabel` | `{"Captorpil 25mg": {2: 2025}, "Gliclazide 80mg": {2: 2025}}` (file -> band -> year) | map | App A Completeness |
| `data.amlodipine10_band2_year` | `2026` (as written, so outside the window) | `2026`, `2024` | App A; Yash Dec 17 "Leave Amlodipine out" |
| `data.month_misspellings` | `{"Janaury": "January", "Otober": "October"}` | map | App A |
| `data.month_from_block_position` | `true` | bool | App A, EDA prompt |
| `data.medicine_name_from` | `filename` | `filename`, `block_label` | EDA prompt |
| `data.out_of_stock_match` | case-insensitive `"out of stock"` in distributed cell | string | Ch3 Table 3.1 |
| `data.refused_values` | `["Refused", "Refuse"]` | list | App A |
| `data.keep_blank_and_zero_apart` | `true` | bool | Ch3 3.3 |
| `data.flag_metformin_2025_05_distributed` | `true` | bool | App A |
| `data.medicine_groups_file` | `data/reference/medicine_groups.csv` | path | Ch3 3.3.3 (five groups; mapping confirmed by Yash Dec 26, see 05) |
| `data.quality.corrections_file_name` | `corrections.yaml` | file name, found anywhere under `data.raw_dir` | Yash Dec 26 (typo handling, M1); the file holds station cells and is never committed |
| `data.quality.count_fields` | `[registered, allocation]` | subset of `registered`, `allocation` | ASSUMPTION (typo handling) |
| `data.quality.count_ratio` | `5` | number > 1 | ASSUMPTION: a count over 5 times the station's usual level for that medicine is listed for information (see 15) |
| `data.quality.count_min_value` | `20` | number >= 0 | ASSUMPTION: smaller counts are never listed, so a usual level of 1 does not list 11 |
| `data.quality.count_min_history` | `6` | int >= 1 | ASSUMPTION: same as `labels.min_positive_history`; with fewer other positive months a count is not judged |
| `data.quality.station_min_block_share` | `0.5` | 0 to 1 | ASSUMPTION: a station name is known when it appears in at least half of the blocks |
| `data.quality.suggestion_cutoff` | `0.6` | 0 to 1 | ASSUMPTION: how close a spelling must be to be offered as "did you mean" |

## labels (Ch3 3.3.2, Eq 3.3 and 3.4)

| Key | Default | Allowed | Source |
|---|---|---|---|
| `labels.series` | `registered` | `registered`, `allocation` | Ch3 3.3.2 and Table 3.3 "Label series" row (Dec 25): registered patient count is the default label series, allocation can be switched in; both counts always stay model inputs (Yash Dec 20) |
| `labels.lookback_months` | `12` | int | Eq 3.3 |
| `labels.upper_ratio` | `1.5` | float; sensitivity `1.3`, `2.0` | Eq 3.4, Ch3 3.5.5 |
| `labels.lower_ratio` | `0.7` | float | Eq 3.4 |
| `labels.min_positive_history` | `6` | int >= 1 | Ch3 Eq 3.4: no label if N_P(s, m, t) < 6 (Yash Dec 20) |
| `labels.zero_current` | `exclude` (a month with 0 in the label series gets no label and is not a target) | `exclude`, `label` | Ch3 Eq 3.4 (no label if P = 0) and 3.3.3 (not-supplied flag as input); Yash Dec 20 |
| `labels.missing_current` | `exclude` | `exclude` | `ASSUMPTION` (blank P cannot be compared) |
| `labels.classes` | `[below_usual, usual, surge]` -> `[0, 1, 2]` | fixed | Eq 3.4 |

## features (Ch3 3.3.3, Table 3.3)

| Key | Default | Allowed | Source |
|---|---|---|---|
| `features.input_window` | `6`, chosen by the tuning (starting value 3) | `3`, `6` | Table 3.3 (compared on validation) |
| `features.lag1_registered` | `true` | bool | Ch3 3.3.3 |
| `features.mean_registered_windows` | `[3, 6]` | list of int | Ch3 3.3.3 |
| `features.median12_positive_registered` | `true` | bool | Ch3 3.3.3 |
| `features.std12_registered` | `true` | bool | Ch3 3.3.3 |
| `features.lag1_allocation` | `true` | bool | Ch3 3.3.3 |
| `features.lag1_gap` | `true` | bool | Ch3 3.3.3, Eq 3.2 |
| `features.zero_allocation_flags_months` | `3` | int | Ch3 3.3.3 |
| `features.out_of_stock_flags_months` | `3` | int | Ch3 3.3.3 |
| `features.not_supplied_flags_months` | `3` (1 if the label series was 0 in t - 1, t - 2, t - 3) | int | Yash Dec 20 (Q3) |
| `features.both_series` | `true` (registered and allocation features are always both included, whichever series sets the label) | must be true | Yash Dec 20 (Q1) |
| `features.historical_levels_months` | `= input_window` | int | Ch3 3.3.3 (`ASSUMPTION` on how many lags) |
| `features.unlabelled_level_code` | `no_level` (4th category in the one-hot) | fixed | `ASSUMPTION` |
| `features.calendar_month` | `one_hot` | `one_hot`, `cyclical` | Ch3 3.3.3 (`ASSUMPTION` on encoding) |
| `features.medicine` | `one_hot` | `one_hot` | Ch3 3.3.3 |
| `features.therapeutic_group` | `one_hot` | `one_hot` | Ch3 3.3.3 |
| `features.scaling` | `log1p` (no fitted statistics) | `log1p`, `client_zscore`, `global_zscore` | `ASSUMPTION` (fitted global statistics would pool client data) |
| `features.missing_fill` | `0` plus a missing indicator per lagged field | fixed | `ASSUMPTION` |
| `features.exclude_current_month` | `true` (always) | must be true | Ch3 3.3.3 (leakage) |

## splits (Ch3 3.3.3)

| Key | Default | Allowed | Source |
|---|---|---|---|
| `splits.history_only` | `[2024-01, 2024-12]` (no targets) | range | Ch3 3.3.3 |
| `splits.train` | `[2025-01, 2025-08]` | range | Ch3 3.3.3 |
| `splits.val` | `[2025-09, 2025-10]` | range | Ch3 3.3.3 |
| `splits.test` | `[2025-11, 2025-12]` | range | Ch3 3.3.3 |
| `splits.by` | `target_month` | fixed | Ch3 3.3.3 |

## tiers and availability (Ch3 3.3.4, 3.3.5, Table 3.2)

| Key | Default | Allowed | Source |
|---|---|---|---|
| `tiers.proxy` | `zero_allocation_share` (share of a station's station-medicine-months in the window with allocation exactly 0) | fixed | Ch3 3.3.4 |
| `tiers.sizes` | `[16, 15, 16]` (high, medium, low) | ints summing to 47 | Ch3 3.3.4 |
| `tiers.assignment` | `records` | `records`, `random` (sensitivity) | Ch3 3.5.5 |
| `tiers.probabilities` | `[0.878, 0.791, 0.469]` (pooled supplied share per tier) | floats | Table 3.2 S2 |
| `availability.scenario` | `S2` | `S0`..`S4` | Table 3.2 |
| `availability.S1_p` | `0.7` | float | Table 3.2 |
| `availability.S3_stickiness` | `0.9` | float in [0, 1) | Ch3 3.3.5 (Rodio et al., 2023) |
| `availability.S3_initial` | `bernoulli_tier_p` | fixed | Ch3 3.3.5 |
| `availability.S4_low_tier_values` | `[0.1, 0.3, 0.5, 0.7]` | floats | Table 3.2 (0.1 to 0.7 in steps of 0.2) |
| `availability.S4_low_tier_p` | `null` | one of `S4_low_tier_values`; needed by an S4 run | ASSUMPTION: names the one sweep value a run uses (see 15) |
| `availability.independent_draws` | `true` for S1, S2, S4 | fixed | Ch3 3.3.4 |
| `availability.shared_across_approaches` | `true` | must be true | Ch3 3.3.4, 3.5 |

## timing (Ch3 3.4.9, Eq 3.15, 3.16)

| Key | Default | Allowed | Source |
|---|---|---|---|
| `timing.option` | `lognormal` | `lognormal`, `trace` | Ch3 3.4.9 |
| `timing.sigma` | `0.75` | float | Ch3 3.4.9 (Shin et al., 2022) |
| `timing.clip_percentiles` | `[5, 95]` | pair | Ch3 3.4.9 |
| `timing.median_time_per_sample` | `1.0` (arbitrary unit) | float | `ASSUMPTION` ("[values to be set]" in Ch3) |
| `timing.median_bandwidth` | `87.2` (arbitrary unit), set from the chosen model and E so that training and upload are equal for a typical station (T-EXP-02b) | float | Yash Dec 26 (Q7; "[values to be set]" in Ch3) |
| `timing.model_size` | `n_parameters * 4` bytes, in the bandwidth's unit | derived | `ASSUMPTION` |
| `timing.independent_of_tiers` | `true` | fixed | Ch3 3.4.9 |
| `timing.deadline_rule` | `fixed_p90` | `fixed_p90`, `predicted` | Ch3 3.4.9 |
| `timing.deadline_multiplier` | `1.5` | float | Eq 3.16 |
| `timing.deadline_percentile` | `90` | float | Eq 3.16 |
| `timing.deadline_scale` | `1.0` | `1.0`; sensitivity `0.5`, `1.5` | Ch3 3.4.9, 3.5.5 |
| `timing.per_round_jitter` | `0.0` (speeds fixed for the run) | `0.0` in every main run; above 0 and up to 1 gives each station new speeds every round, `0.2` and `0.5` in the sensitivity runs | Yash Dec 20 (Q4) for the main runs, Yash Dec 26 for the extra sensitivity run; the levels are an `ASSUMPTION` |
| `timing.timeout_reachable` | `false` (every reachable selected station returns; round time capped at D by Eq 3.20) | `false`; `true` only in the noise sensitivity runs (a late update is dropped) | Ch3 3.4.1, 3.4.4; Yash Dec 26 (Q18: stations with d(s) > D still return) |
| `timing.empty_round_duration` | `deadline` | `deadline`, `zero` | `ASSUMPTION` |
| `timing.trace_file` | `null` | path of a CSV with the columns `time_per_sample` and `bandwidth`, one device per row, at least as many rows as stations; required by `timing.option: trace` | Ch3 3.4.9 trace option (file format `ASSUMPTION`) |

## model and local training (Ch3 3.4.7, Table 3.3)

| Key | Default | Allowed | Source |
|---|---|---|---|
| `model.name` | `mlp` | `mlp`, `lstm` | Ch3 3.4.7 |
| `model.mlp.hidden` | `[64, 32]` | list; tuning `ASSUMPTION` `[[32,16],[64,32],[128,64]]` | Table 3.3 |
| `model.mlp.activation` | `relu` | `relu` | `ASSUMPTION` |
| `model.lstm.hidden_size` | `32` | int; tuning `ASSUMPTION` `[16, 32, 64]` | Table 3.3 (hidden layers) |
| `model.lstm.num_layers` | `1` | int | `ASSUMPTION` |
| `model.dropout` | `0.0` | float | `ASSUMPTION` |
| `model.n_classes` | `3` | fixed | Ch3 3.4.7 |
| `train.optimizer` | `sgd` | `sgd` | Ch3 3.4.7 |
| `train.lr` | `0.01` | tuning `[0.1, 0.01, 0.001]` | Table 3.3 |
| `train.momentum` | `0.0` | float | `ASSUMPTION` (plain SGD as in FedAvg) |
| `train.weight_decay` | `0.0` | float | `ASSUMPTION` |
| `train.local_epochs` (E) | `2` | tuning `[1, 2, 5]` | Table 3.3 |
| `train.batch_size` | `16` | fixed | Table 3.3 |
| `train.loss` | `class_weighted_ce` | fixed | Ch3 3.4.7 |
| `train.loss_reduction` | `rows` (a batch's summed weighted loss is divided by its number of rows) | `rows`, `weights` (divided by the sum of its rows' class weights) | Yash Dec 26 (Ch3 3.4.7 names the loss, not the division; comparison in 08) |
| `train.class_weights` | `per_station_balanced` | `per_station_balanced`, `none` (ablation only) | Ch3 3.4.7 |
| `train.device` | `cpu` | `cpu`, `cuda` | n/a |

## federated rounds and selection (Ch3 3.4, Table 3.3)

| Key | Default | Allowed | Source |
|---|---|---|---|
| `fl.n_clients` | `47` | fixed | Appendix A |
| `fl.K` | `10` | grid `[5, 10, 15]` | Ch3 3.4.10 |
| `fl.T` | `150` | int; raised if validation BA still rising at round 150 | Ch3 3.4.10 |
| `fl.empty_round_policy` | `carry_over` | fixed | Ch3 3.4.1 |
| `selection.mechanism` | `f3ast` for the adapted runs; `baseline_fedavg` for the baseline | `baseline_fedavg`, `f3ast`, `rbcs_f`, `e3cs` | Ch3 3.2, 3.4.3 (none locked in; F3AST default here only because Ch3 writes its equations) |
| `selection.floor.rho` | `0.10` | grid `[0, 0.05, 0.10, 0.15, 0.20]` | Ch3 3.4.5, 3.4.10 |
| `selection.floor.counts` | `selections` (rounds selected, not rounds aggregated) | fixed | Eq 3.12 |
| `selection.floor.order` | `furthest_behind_first` (lowest count first) | fixed | Ch3 3.4.5 |
| `selection.floor.tie_break` | `random` (its own stream, `floor_ties`) | `random`, `station_index` | `ASSUMPTION` |
| `selection.floor.candidates` | `checked_in` for every mechanism, E3CS included (floor stations are drawn only from V(t)) | `checked_in`; `all` kept only as an alternative for Q5 | Eq 3.12, Ch3 3.4.5 ("every available station ... is selected first"; the floor "does not depend on the mechanism") |
| `selection.f3ast.beta` | `1/T` | float | Eq 3.14 |
| `selection.f3ast.r0` | `K/47` | float | Eq 3.13 |
| `selection.f3ast.data_share` | `n_train(s) / sum n_train` | fixed | Eq 3.7 |
| `selection.rbcs_f.target_rate` | null = 0.75 x K / 47 | above 0, at most 1 | beta; T. Huang et al. (2021), Table 2, p. 9: 0.15 at 8 of 40 (`ASSUMPTION`) |
| `selection.rbcs_f.tradeoff` | `5.0` | 0 or more | V; the paper tries 5, 10, 20 and 50 (`ASSUMPTION`) |
| `selection.rbcs_f.bandit.ridge` | `1.0` | above 0 | lambda; Table 2, p. 9 |
| `selection.rbcs_f.bandit.exploration` | `0.1` | 0 or more | alpha; Table 2, p. 9 |
| `selection.rbcs_f.bandit.seconds_per_median` | `4.6` | above 0 | how many of the paper's seconds the median station time counts as; from the setup on p. 9 (`ASSUMPTION`) |
| `selection.e3cs.min_prob` | null = 0.5 x K / 47 | 0 to K / 47 | sigma; T. Huang et al. (2022), E3CS-0.5, p. 11 (`ASSUMPTION`) |
| `selection.e3cs.lr` | `0.5` | above 0, below 1 | eta; Table I, p. 11 |
| `selection.e3cs.sees_availability` | `false` | fixed | Ch3 3.4.5: E3CS draws from all 47 stations |

The settings of RBCS-F and E3CS count in the config hash only of runs that use that mechanism, so runs of the
baseline and of F3AST keep their ids. The section `exp3` says which runs there are and counts in no run's hash, like
`exp.seeds`: runs of Experiment 3 with two scenarios or a hand-given mechanism are used again by the full set where they
belong to it.

## experiments, metrics and statistics (Ch3 3.5)

| Key | Default | Allowed | Source |
|---|---|---|---|
| `exp.seeds` | `[0..9]` (another list, longer ones too, makes a trial; it adds runs and repeats none, chapter 15) | ints | Ch3 3.4.10, 3.5.5 |
| `exp.tuning_seeds` | `[0, 1, 2]` | ints | `ASSUMPTION` |
| `exp.tuning_scenario` | `S0` with the baseline | fixed | Ch3 3.4.10 |
| `exp.tuning_grid.*` | the lists named "tuning" above: `local_epochs`, `lr`, `mlp_hidden`, `lstm_hidden`, `input_window` | lists | Table 3.3; the sizes of the hidden layers are an `ASSUMPTION` |
| `exp.pilot_rule.averaged_rounds` | `10` | int | `ASSUMPTION` |
| `exp.pilot_rule.rounds_apart` | `15` (at T = 150: rounds 141 to 150 against 126 to 135) | int | `ASSUMPTION` |
| `exp.pilot_rule.min_rise` | `0.005` (a larger difference counts as rising) | float | `ASSUMPTION` |
| `exp.pilot_rule.rounds_to_try` | `[150, 200, 300]` (the values of T, in this order; above the last one Yash decides) | ints that go up | Ch3 3.4.10 for 150, the others `ASSUMPTION` |
| `exp2.scenario` | `S2` | fixed | Ch3 3.5 |
| `exp2.exclude_if_rho_gt_K_over_47` | `true` | fixed | Ch3 3.5 |
| `exp2.participation_target` | `0.10` (every station's successful participation rate; called the "participation target", not the floor) | float | Ch1 RQ4 and SO4(b), Ch3 3.5 Exp 2 |
| `exp2.feasible_if` | `all_seeds` (the target holds for every station in every one of the 10 seeds) | `all_seeds`, `mean_over_seeds` | `ASSUMPTION` not yet in Ch3 3.5 (Ch3 says only "throughout the communication rounds"); from Yash Dec 20 ("Every seed") |
| `exp2.participation_target_fallback` | `0.05` | float | Ch3 3.5 ("the participation target will be reduced to 0.05") |
| `exp2.grid_extension` | `K +- 5`, `rho +- 0.05` when the choice is on the grid edge | fixed | Ch3 3.5 |
| `exp2.select_by` | highest mean overall validation BA among feasible configs | fixed | Ch3 3.5 |
| `exp2.K_grid`, `exp2.rho_grid` | `[5, 10, 15]`, `[0, 0.05, 0.10, 0.15, 0.20]` | lists without a repeat | Ch3 3.4.10 |
| `exp2.mechanisms` | `[f3ast, rbcs_f, e3cs]` (each one gets the whole grid) | any of the three | Yash, Dec 29 |
| `exp2.max_extensions` | `1` (steps past the edge of the grid, for the winner's mechanism) | int, 0 for none | `ASSUMPTION`; Ch3 3.5 says "may be extended" |
| `exp3.scenarios` | `[S0, S1, S2, S3, S4@0.1, S4@0.3, S4@0.5, S4@0.7]` | list | Ch3 3.5 |
| `exp3.adapted.mechanism` | null = what Experiment 2 chose (`results/exp2_choice.json`) | `f3ast`, `rbcs_f`, `e3cs` | Ch3 3.5; a value given by hand wins and makes a trial (Yash, Dec 29) |
| `exp3.adapted.K` | null = as above; the baseline selects as many | 1 to 47 | as above |
| `exp3.adapted.rho` | null = as above | 0 to 1 | as above |
| `metrics.threshold_fraction` | `0.9` | float | Eq 3.19 |
| `metrics.round_duration` | `RD(t) = min(D, max over selected of d(s, t))`, run value = mean over T | fixed | Ch3 3.5.4, Eq 3.20 |
| `metrics.min_participation_reference` | `participation_target` (stations below 0.10 are counted, Table 3.4); stations below rho are logged for the floor audit only | fixed | Ch3 Table 3.4, 3.5.1 |
| `metrics.eval_every` | `1` round (validation) | int | Ch3 3.4.1 logger |
| `metrics.final_model` | `last_round` (no early stopping) | `last_round` | `ASSUMPTION` |
| `metrics.station_ba_missing_classes` | `present_only`, and flag the station | fixed | Ch3 3.5.2 |
| `metrics.lowest_station_share` | `0.10` | float | Ch3 3.5.2 |
| `stats.alpha` | `0.05` | float | Ch3 3.5.5 |
| `stats.ci` | `t_interval_95` over seeds | `t_interval_95`, `bootstrap_95` | Ch3 3.5.5 (method `ASSUMPTION`); another value gives no run another id |
| `stats.test` | `wilcoxon_signed_rank`, two-sided, exact for n = 10 | fixed | Ch3 3.5.5 |
| `stats.correction` | `holm` within each experiment | fixed | Ch3 3.5.5 |
| `stats.holm_family` | `per_experiment`: every test of an experiment is corrected together | `per_experiment`, `per_metric` (departs from Ch3 3.5.5, for a look only) | Ch3 3.5.5; not part of the config hash |
| `stats.tested` | `exp1`: overall test BA, min u, low-tier mean BA; `exp2`: none; `exp3`: overall test BA, min u | lists of `overall_test_ba`, `overall_val_ba`, `min_u`, `low_tier_mean_ba`, `time_to_tau`, `mean_round_duration` | `exp3`: the two of the outperform rule, Ch3 3.5 (Yash, Dec 31); `exp1`: `ASSUMPTION`; both in chapter 10; not part of the config hash |
| `stats.outperform_rule` | adapted outperforms the baseline in a scenario when its minimum participation rate is significantly higher AND its overall balanced accuracy is not significantly lower (Wilcoxon, Holm) | fixed | Ch3 3.5 Exp 3 (Dec 25) |
| `sensitivity.variants` | `upper_ratio 1.3`, `upper_ratio 2.0`, `tiers random`, `deadline_scale 0.5`, `deadline_scale 1.5`, `per_round_jitter 0.2` and `0.5` (each with `timeout_reachable true`) | list | Ch3 3.5.5; the two noise variants from Yash Dec 26 |

## validation (limits of checks 1, 2 and 4, Ch3 3.5.5)

They decide how a check judges finished numbers and change no run, so they are not part of the config hash.
The log of each check records the values it used. A check with other settings than those in `configs/` is a trial:
its report says so and its files are named `check2_trial.*`, so it never replaces the real one.

| Key | Default | Allowed | Source |
|---|---|---|---|
| `validation.check1_ba_tolerance` | `0.05` | 0 to 1 | Yash Dec 27 ("Keep 0.05"); Chapter 3 names no limit |
| `validation.check1_judged` | `equal_steps` | `equal_steps`, `equal_passes` | Yash Dec 27 (see 15) |
| `validation.check2_rounds` | `10000` (S3 draws 19 times as many) | int >= 1000 | `ASSUMPTION` (see 15) |
| `validation.check2_station_limit` | `3.9` standard errors | number > 0 | `ASSUMPTION` (see 15) |
| `validation.check2_tier_limit` | `0.01` | 0 to 1 | `ASSUMPTION` (chapter 11) |
| `validation.check2_outage_tolerance` | `0.10` of L | 0 to 1 | `ASSUMPTION` (chapter 11) |
| `validation.check2_spread_tolerance` | `0.05` of the spread of independent stations | 0 to 1 | `ASSUMPTION` (see 15) |
| `validation.check4_toy_tolerance` | `0.02`, F3AST's example against its paper | 0 to 1 | `ASSUMPTION` (see 15) |
| `validation.check4_rate_tolerance` | `0.01`, F3AST's rate against the real share | 0 to 1 | `ASSUMPTION` (see 15) |
| `validation.check4_share_tolerance` | `0.01` below the share RBCS-F promises | 0 to 1 | `ASSUMPTION` (see 15) |
| `validation.check4_queue_growth` | `0.05`, RBCS-F's queues in the last quarter | 0 to 1 | `ASSUMPTION` (see 15) |
| `validation.check4_standard_errors` | `3.9` below E3CS's minimum chance, as in check 2 | number > 0 | `ASSUMPTION` (see 15) |
| `validation.check4_success_tolerance` | `0.02`, E3CS's successes against Fig 4 of its paper | 0 to 1 | `ASSUMPTION` (see 15) |

## engine, logging, reproducibility

| Key | Default | Allowed | Source |
|---|---|---|---|
| `engine.name` | `flower` | `flower`, `native`, `nvflare` | Ch3 3.4.8; default decided by Yash (2026-12-25, `docs/decisions.md`) |
| `engine.workers` | `cpu_count - 1`, at most K | int; worker processes that train the stations of one Flower run. Changes the speed only, so it is not part of the config hash | n/a |
| `engine.deterministic` | `true` (`torch.use_deterministic_algorithms(True)`) | bool | n/a |
| `log.dir` | `runs/` | path | n/a |
| `log.round_level` | `full` | `full`, `summary` | Ch3 3.4.1 |
| `log.save_final_model` | `true` | bool | n/a |
| `log.level` | `INFO` | `DEBUG`, `INFO`, `WARNING`: the lowest level kept in `log.txt` and `events.jsonl` (chapter 12). Changes no result, so it is not part of the config hash | Yash Dec 26 |
| `log.save_every` | `10` | 0 or more: after how many rounds a run saves a point from which it goes on when it is stopped; 0 saves none (chapter 09, "Saved points of a run"). Changes no result, so it is not part of the config hash | `ASSUMPTION` (see 15) |

## Example `configs/base.yaml` (abridged)

```yaml
data:
  window: ["2024-01", "2025-12"]
  year_relabel: {"Captorpil 25mg": {2: 2025}, "Gliclazide 80mg": {2: 2025}}
  amlodipine10_band2_year: 2026
labels: {series: registered, lookback_months: 12, upper_ratio: 1.5, lower_ratio: 0.7,
         min_positive_history: 6, zero_current: exclude}
features: {input_window: 6, scaling: log1p, calendar_month: one_hot, not_supplied_flags_months: 3, both_series: true}
splits: {train: ["2025-01", "2025-08"], val: ["2025-09", "2025-10"], test: ["2025-11", "2025-12"]}
tiers: {sizes: [16, 15, 16], assignment: records, probabilities: [0.878, 0.791, 0.469]}
availability: {scenario: S2, S1_p: 0.7, S3_stickiness: 0.9, S4_low_tier_values: [0.1, 0.3, 0.5, 0.7]}
timing: {option: lognormal, sigma: 0.75, clip_percentiles: [5, 95], deadline_rule: fixed_p90,
         deadline_multiplier: 1.5, deadline_percentile: 90, deadline_scale: 1.0}
model: {name: mlp, mlp: {hidden: [64, 32]}}
train: {optimizer: sgd, lr: 0.01, local_epochs: 2, batch_size: 16, class_weights: per_station_balanced}
fl: {n_clients: 47, K: 10, T: 150}
selection: {mechanism: f3ast, floor: {rho: 0.10}}
exp: {seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]}
exp2: {participation_target: 0.10, participation_target_fallback: 0.05, feasible_if: all_seeds}
engine: {name: flower}
```
