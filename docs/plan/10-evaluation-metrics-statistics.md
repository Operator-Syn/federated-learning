# 10. Metrics and Statistics (modules `metrics`, `stats`)

Source: Ch3 3.5, Table 3.4, 3.5.1 to 3.5.5, Eq 3.17 to 3.20.

## Participation rate (Eq 3.17)

```
u(s) = (1 / T) * sum over t = 1..T of 1[s in A(t)]
```

Count the rounds in which station s's model update was actually aggregated and divide by T. A station
aggregated in 18 of 150 rounds has u = 18 / 150 = 0.12. Successful aggregation counts, not selection,
because selected stations can be unreachable or miss the deadline.

Report per run: u(s) for all 47; minimum u; number of stations with u below the participation target of
0.10 (Table 3.4; rho is the floor, a different quantity, and stations below rho are logged only for the floor audit);
mean u per tier; spread of u (standard deviation and Jain's index, `ASSUMPTION` since Ch3 says "more
evenly distributed" without naming a measure). Also log the selection rate (selected rounds / T) separately.

Jain's index (`ASSUMPTION`, for evenness):

```
J = ( sum of u(s) )^2 / ( 47 * sum of u(s)^2 )
```

Square the total participation and divide by 47 times the sum of the squared rates. J is 1 when every
station has the same rate and gets smaller as rates spread apart.

## Balanced accuracy (Eq 3.18)

```
BA = (1 / 3) * sum over classes c of TP(c) / ( TP(c) + FN(c) )
```

For each demand level, divide the correctly classified months of that level by all months that truly
belong to it (the recall), then average the three recalls. If surge recall is 0.40, usual 0.90 and below
usual 0.50, BA = (0.40 + 0.90 + 0.50) / 3 = 0.60.

- Overall BA: pooled test records of all stations, final global model (`metrics.final_model: last_round`).
- Validation BA: pooled validation records, every round (curves, threshold, tuning, Exp 2 choice).
- Station-level BA: per station on its own test records; when a station's test records lack a class,
  average over the classes present and flag the station (Ch3 3.5.2).
- Summaries: distribution of station BA, mean of the lowest 10% of stations, mean per tier, gap between
  the high and low tier means.
- Also report per-class recall and the confusion matrix for the pooled test set (supports the discussion
  of missed surges).

## Time to threshold (Eq 3.19)

```
tau = 0.9 * BA_base
```

BA_base is the mean, over the 10 seeds, of the baseline's final overall validation BA under S0. If that
mean is 0.70, tau = 0.9 x 0.70 = 0.63. The same tau is used for both approaches and every scenario.

Time to threshold for a run: add up the simulated round durations from round 1 until the first round whose
validation BA is at or above tau. Runs that never reach tau are reported separately, with the share of
runs that reached it. `ASSUMPTION`: these runs are left out of the paired test for this metric (pairs kept
only when both approaches reached tau), and the count of dropped pairs is reported.

Order dependency: tau needs Experiment 1's S0 baseline runs over the 10 seeds (Eq 3.19), so compute it once and store
it in `results/tau.json`; later analyses read it from there. The file also has the seeds, their scores and the
config hash of the condition, so a tau made with other settings can be recognised.
It is made only when every seed in `exp.seeds` has a finished run; a tau that was asked for as a trial names the
missing seeds, and no later analysis reads it as the real one. The runs themselves cannot
know tau, so `time_to_tau` and `reached_tau` stay null in `summary.json`, and the analysis works them out
from `rounds.parquet` and `tau.json` (`ASSUMPTION`; a finished run folder is never changed).

## Round duration (Ch3 3.5.4, Eq 3.20)

```
RD(t) = min{ D, max over s in S(t) of d(s, t) }
round duration of a run = [ RD(1) + RD(2) + ... + RD(T) ] / T
```

In each round, take the largest round time among the selected stations, where a station that cannot be
reached counts as D, and keep it only if it is smaller than D; otherwise the round lasts D. The run's
round duration is the average of RD over all T rounds. With D = 12 and selected stations taking 4, 7 and 9,
RD = min(12, 9) = 9; if one of them could not be reached, RD = min(12, 12) = 12.

Also log total simulated training time (the sum of RD) and the distribution of RD over rounds.

## Run-level summary fields (`summary.json`)

`overall_test_ba`, `overall_val_ba_final`, `val_ba_curve` (path), `per_class_recall`, `station_test_ba`
(47 values), `station_ba_flags`, `tier_mean_ba`, `lowest10_mean_ba`, `u` (47), `min_u`,
`n_below_target` (below 0.10), `n_below_rho` (floor audit only), `tier_mean_u`, `jain_u`, `selection_rate` (47), `floor_slot_share`,
`floor_violations`, `time_to_tau`, `reached_tau`, `mean_round_duration`, `total_time`,
`n_stations_d_gt_D`, `D`.

## Statistics (Ch3 3.5.5)

Mean and 95% confidence interval over seeds (`ASSUMPTION`: Student t interval):

```
CI = mean +- t(0.975, n - 1) * sd / sqrt(n)
```

Take the mean over the n = 10 seeds, the standard deviation sd, and add or subtract the t value for 9
degrees of freedom (about 2.262) times sd divided by the square root of 10.

Paired test: Wilcoxon signed-rank on the per-seed differences (adapted minus baseline) within each
scenario, two-sided, alpha = 0.05, exact distribution for n = 10 (`scipy.stats.wilcoxon(..., method="exact")`).
Note: with 10 pairs the smallest possible two-sided p value is 2 / 1024, about 0.002, which still clears
Holm-adjusted thresholds for a handful of tests; report this in the methods notes.

Holm correction within each experiment:

```
sort the m p-values p(1) <= p(2) <= ... <= p(m)
adjusted p(i) = max over j <= i of min( 1, (m - j + 1) * p(j) )
```

Sort the p values from smallest to largest; multiply the smallest by m, the next by m - 1, and so on, never
letting an adjusted value fall below the one before it or rise above 1. A test is significant when its
adjusted p is at most 0.05.

Families (`ASSUMPTION`, configurable `stats.holm_family`): one family per experiment, covering every
scenario and every metric tested in that experiment (the literal reading of Ch3). Option `per_metric`
splits by metric.

Tests per experiment (`ASSUMPTION` on the exact list, to confirm):

| Experiment | Paired comparison | Metrics tested |
|---|---|---|
| Exp 1 | each of S1, S2, S3, S4@x against S0, baseline only | overall test BA, min u, low-tier mean BA |
| Exp 2 | descriptive (feasibility and choice); optional: each feasible config against rho = 0 at the same K | overall val BA, min u |
| Exp 3 | adapted against baseline within each of the 8 scenarios | overall test BA, min u, low-tier mean BA, time to tau, mean round duration |
| Sensitivity | same as Exp 3 per variant | same; robustness = same sign of the mean difference as the main run |

Outperform rule for RQ5 (Ch3 3.5, Experiment 3, Dec 25): in a given scenario, the adapted mechanism
outperforms the baseline when its minimum participation rate is significantly higher and its overall
balanced accuracy is not significantly lower, both judged by the Wilcoxon signed-rank test with Holm
correction. Implement as `stats.outperform(scenario) -> {min_u_higher: bool, ba_not_lower: bool, outperforms: bool}`
and report it as its own column in T-exp3 and T-sens.

Robustness rule (Ch3 3.5.5): a comparative finding is robust when the direction of the difference between
the two approaches stays the same across all sensitivity configurations.

## Tests

- BA equals `sklearn.metrics.balanced_accuracy_score` on random fixtures; present-classes rule on a station
  missing a class.
- u(s) on a hand-made round log; Jain's index edge cases.
- Time to threshold on a hand curve (first crossing, never crossing).
- Holm against `statsmodels.stats.multitest.multipletests(method="holm")`.
- Wilcoxon wrapper handles all-zero differences (returns p = 1 and a note).
