# 10. Metrics and Statistics (modules `metrics`, `stats`)

Source: Ch3 3.5, Table 3.4, 3.5.1 to 3.5.5, Eq 3.17 to 3.20.

## From the rounds to the measures

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    ROUNDS(["Rounds of a run"])
    TEST(["Predictions for<br/>the test months"])
    PART["Participation, Eq 3.17<br/>metrics/participation.py"]
    TIME["Round duration, Eq 3.20<br/>metrics/duration.py"]
    BA["Balanced accuracy, Eq 3.18<br/>metrics/balanced_accuracy.py"]
    STATION["Per station and per tier<br/>metrics/station_scores.py"]
    EXTRA["How many stations of a tier<br/>lack a level: tier_n_flagged"]
    AUDIT["Did the floor keep its rule?<br/>metrics/floor_audit.py"]
    SUMMARY(["summary.json<br/>one per run"])
    TAU(["Threshold tau, Eq 3.19<br/>results/tau.json"])

    ROUNDS --> PART
    ROUNDS --> TIME
    ROUNDS --> AUDIT
    TEST --> BA
    BA --> STATION
    STATION --> EXTRA
    PART --> SUMMARY
    TIME --> SUMMARY
    BA --> SUMMARY
    STATION --> SUMMARY
    EXTRA --> SUMMARY
    AUDIT --> SUMMARY
    SUMMARY -->|"S0 runs, all seeds"| TAU

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class EXTRA later
```

Read it from the top. `engine/measures.py` puts the fields of one run together. Only tau needs more than one run, so
it comes from Experiment 1 as a whole and not from a run. The yellow box was added after the original plan ([tier
scores](../thesis-additions/tier-scores.md)).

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
- The lowest 10% of 47 stations are 5 stations: 4.7, rounded up (`ASSUMPTION`).

**A gap between tiers needs its two companions.** Station BA averages over the levels a station has, and more
than half of the stations have no month of some level in the two test months, November and December 2025. A station without below-usual months, the
level that is hardest to find, is scored on the easier levels only. The low tier has the largest share of such
stations (13 of 16, against 7 of 16 in the high tier), so its mean can be higher although its months are not predicted better. The definition stays Ch3's.
Beside every tier mean, report `tier_n_flagged`, the number of stations of the tier that lack a level, and
`tier_recall`, the recall per level over all test months of the tier together, which no missing level can
raise (`ASSUMPTION`: both are additions to Ch3's list; explained with draft text in
`docs/thesis-additions/tier-scores.md`).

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

Lists of 47 are in station order. Demand levels are in the order below usual, usual, surge.

| Field | Value |
|---|---|
| `overall_test_ba`, `overall_val_ba_final` | BA of the final model over the pooled test and validation months |
| `val_ba_curve` | the file with the validation BA of every round, `rounds.parquet` |
| `per_class_recall` | recall of each level, pooled test months |
| `test_confusion` | 3 x 3 counts of the pooled test months: one row per true level, one column per predicted level |
| `station_test_ba` | 47 values, null for a station without test months |
| `station_ba_flags` | the levels that a station lacks, only for stations that lack one |
| `tier_mean_ba`, `tier_gap_ba` | mean station BA per tier, and high minus low; negative when the low tier is ahead |
| `tier_n_flagged`, `tier_recall` | per tier: stations that lack a level, and the recall of each level over its pooled months (null when no month has it) |
| `lowest10_mean_ba` | mean of the 5 lowest station BAs |
| `u`, `min_u`, `n_below_target`, `tier_mean_u` | participation rates (47), the lowest, how many are below 0.10, the mean per tier |
| `sd_u`, `jain_u` | spread of u: the standard deviation over the 47 stations (divided by 47, `ASSUMPTION`), and Jain's index, null when nobody ever took part |
| `selection_rate` | 47 values |
| `n_below_rho`, `floor_slot_share` | floor audit only: null when no floor is in force |
| `floor_violations` | rounds in which the floor broke its rule, worked out again from who was online and who was selected (`metrics/floor_audit.py`). A floor that works gives 0; null when no floor is in force |
| `time_to_tau`, `reached_tau` | stay null, see above |
| `mean_round_duration`, `total_time` | round duration of the run (Eq 3.20) and the sum of RD |
| `n_stations_d_gt_D`, `D` | stations whose usual round time is past the deadline, and the deadline |

A field of this list that has no value, and is not one of those that may be null here, stops the run with
its name: an empty value must never hide a measure that was forgotten. The quartiles of RD over the rounds
are in the run's log (`run_measured`).

## Statistics (Ch3 3.5.5)

Mean and 95% confidence interval over seeds (`ASSUMPTION`: Student t interval):

```
CI = mean +- t(0.975, n - 1) * sd / sqrt(n)
```

Take the mean over the n = 10 seeds, the standard deviation sd, and add or subtract the t value for 9
degrees of freedom (about 2.262) times sd divided by the square root of 10.

The option `stats.ci: bootstrap_95` draws the seeds 10,000 times with replacement and takes the middle 95% of the
means. It is too narrow for few seeds, so it is not the default.

### From two sets of runs to a verdict

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    FIRST(["Adapted mechanism<br/>one value per seed"])
    SECOND(["Baseline<br/>one value per seed"])
    PAIR["Pair by seed and subtract<br/>stats/pairs.py"]
    STOP(["Stop: a seed is missing<br/>or too many"])
    INTERVAL["Mean difference with<br/>its 95% interval<br/>stats/ci.py"]
    ASKED{"Is the measure in<br/>stats.tested?"}
    TEST["Exact Wilcoxon signed-rank<br/>test: p<br/>stats/wilcoxon.py"]
    FAMILY["Put all tests of the<br/>experiment together<br/>stats/families.py"]
    HOLM["Holm correction:<br/>corrected p<br/>stats/holm.py"]
    REACH["Could so many seeds and<br/>tests ever get to 0.05?"]
    OUTCOME["Higher, lower, no significant<br/>difference or cannot decide<br/>stats/compare.py"]
    RULE["Lowest participation higher and<br/>accuracy not lower?<br/>stats/outperform.py"]
    TABLE(["Table and log<br/>reporting/paired_table.py<br/>stats/events.py"])

    FIRST --> PAIR
    SECOND --> PAIR
    PAIR -->|"other seeds"| STOP
    PAIR --> INTERVAL
    PAIR --> ASKED
    ASKED -->|"yes"| TEST
    ASKED -->|"no: interval only"| TABLE
    TEST --> FAMILY
    FAMILY --> HOLM
    FAMILY --> REACH
    HOLM --> OUTCOME
    OUTCOME --> RULE
    OUTCOME --> TABLE
    RULE --> TABLE
    REACH -->|"no: cannot decide"| OUTCOME
    INTERVAL --> TABLE

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class REACH later
```

Read it from the top. The way in is `ambagai.stats.compare.compare_pairs`, with every comparison of an experiment in one
call, then `ambagai.stats.outperform.outperform` for each scenario. In Experiment 1 the first side is a scenario and the second
is S0. The yellow box is not in the original plan.

### Paired test

Wilcoxon signed-rank on the per-seed differences (adapted minus baseline) within each scenario, two-sided, alpha = 0.05,
exact. Rank the differences by size without their signs, and add up the ranks of the positive ones (W+) and of the
negative ones (W-).

```
p = 2 x (number of sign patterns with a rank sum of at most min(W+, W-)) / 2^n
```

If the approach made no difference, each of the n differences could as well have the other sign. So count in how many of
the 2^n patterns the smaller rank sum is at most the one that was seen, double it for both directions, and divide by all
patterns. With differences 1, 2, 3 and -4, W- = 4. Of the 16 patterns, 7 have a sum of 4 or less, so
p = 2 x 7 / 16 = 0.875.

- **Zero differences** are left out before ranking (`ASSUMPTION`: Wilcoxon's own rule and SciPy's default). When all are
  zero, p = 1. The table and the log give the number of equal pairs.
- **Ties** share the mean of their ranks, and the patterns are counted with those ranks. SciPy's `method="exact"` ignores
  ties and is then not exact, so the count is our own. It equals SciPy's exact test without ties, and SciPy's
  permutation test over all patterns with them.
- **Equal differences are really equal.** 0.12 - 0.04 and 0.10 - 0.02 are both 0.08, and a computer gets two numbers that
  differ in the 17th digit. Differences are compared to 12 digits.
- **The same seeds on both sides**, all of `exp.seeds`, or the comparison stops with the scenario, the measure and
  the seeds. Only the time to tau may be missing, and that pair is left out and counted.
- **Which side is higher** comes from the rank sums, because those are what was tested.

### Holm correction within each experiment

```
sort the m p-values p(1) <= p(2) <= ... <= p(m)
adjusted p(i) = max over j <= i of min( 1, (m - j + 1) * p(j) )
```

Sort the p values from smallest to largest; multiply the smallest by m, the next by m - 1, and so on, never
letting an adjusted value fall below the one before it or rise above 1. A test is significant when its
adjusted p is at most 0.05.

Families (`stats.holm_family`): one family per experiment, covering every scenario and every metric tested in that experiment.
This is Ch3 3.5.5: "The Holm correction will be applied to account for multiple statistical comparisons within each
experiment." The option `per_metric` splits by metric and **departs from 3.5.5**. It is there to look at only, and a report
made with it is marked as a trial.

### How many tests ten seeds can carry

The smallest p of ten pairs is reached when all ten differences point the same way.

```
smallest p = 2 / 2^10 = 2 / 1024 = 0.00195
largest family = 0.05 / 0.00195 = 25.6, so 25 tests
```

One of the 1,024 patterns is that clear in each direction. Holm multiplies the smallest p by the number of tests, so with
26 tests even a perfect result ends at 26 x 0.00195 = 0.051, and nothing in the family can be significant.

| Experiment | Tests | Smallest corrected p | Can it be significant? |
|---|---|---|---|
| 1: 7 scenarios x 3 metrics | 21 | 21 x 0.00195 = 0.041 | yes |
| 3: 8 scenarios x 5 metrics, the first plan, not used | 40 | 40 x 0.00195 = 0.078 | **never** |
| 3: 8 scenarios x 3 metrics, not chosen | 24 | 24 x 0.00195 = 0.047 | yes, but hardly |
| 3: 8 scenarios x 2 metrics, **chosen** (Yash, Dec 31) | 16 | 16 x 0.00195 = 0.031 | yes |
| 3: 5 metrics, one family for each (`per_metric`) | 8 | 8 x 0.00195 = 0.016 | yes, but it departs from Ch3 3.5.5 |

In the families of 16 to 24 the first test to pass needs all ten seeds on the same side: with one small difference the other
way p is already 4 / 1024 = 0.0039, and 16 x 0.0039 = 0.063. After it, the factor falls test by test, and from the factor 12 on 0.0039 is enough (12 x 0.0039 = 0.047). A
difference of exactly 0 leaves nine pairs, whose smallest p is also 0.0039.

**Why Experiment 3 does not test all five measures** (Yash, Dec 31, before its full runs):

- **Five measures can show nothing.** They are 40 tests in one family. Even when all ten seeds agree in every test, the
  corrected p is 0.078, above 0.05.
- **The family cannot be split.** Five families of 8 tests would pass, but Ch3 3.5.5 corrects "within each experiment".
- **Ch3 3.5 names two measures** for the outperform rule: minimum participation rate and overall balanced accuracy. They
  decide "outperforms". RQ5 also asks about station-level balanced accuracy, time to the threshold and round duration. The other three measures
  answer that part, with their differences and intervals.
- **A third measure leaves almost no room.** A test with one small difference the other way passes only at the factor 12 or below.
  With 24 tests, 12 others have to be perfect first. With 16 tests, 4 have to be.

```
perfect tests needed first = number of tests - 12
24 - 12 = 12
16 - 12 = 4
```

Holm multiplies the smallest p by the number of tests, the next by one less, and so on. The factor is 12 after 12 tests of 24, or
after 4 of 16.

Low-tier mean BA, time to tau and mean round duration are still in the report, with their mean difference and its 95% interval. They get
no p value and no claim of significance. The choice only says what is worked out from finished runs, so it changes no training, no
model and no run id.

Two outcomes look alike and mean different things:

| What happened | Result | What it says |
|---|---|---|
| Too few seeds or too many tests, so no data could have been significant | cannot decide | nothing about the two sides |
| Enough seeds, and no significant p | no significant difference | these seeds show none |
| Enough seeds, but most pairs are equal | no significant difference, with the number of equal pairs | under most seeds the two are the same |

So "cannot decide" follows from the number of pairs and tests alone, before equal pairs are taken out (`ASSUMPTION`). With 10
seeds and 16 tests it never appears, whatever the runs show. For example, 7 equal pairs leave 3, whose p is at least
2 / 2^3 = 0.25: not significant, and still a finding. A pair without a value is different. A time to tau that was never reached is missing data, so it
lowers the number of pairs and can lead to "cannot decide".

Tests per experiment (`stats.tested`). The list of Experiment 3 is Yash's choice of Dec 31, 2026; that of Experiment 1 is an `ASSUMPTION`:

| Experiment | Paired comparison | Metrics tested | Shown with difference and interval only |
|---|---|---|---|
| Exp 1 | each of S1, S2, S3, S4@x against S0, baseline only | overall test BA, min u, low-tier mean BA | |
| Exp 2 | none: it chooses the feasible configuration with the highest mean | | |
| Exp 3 | adapted against baseline within each of the 8 scenarios | overall test BA, min u (the two of the outperform rule) | low-tier mean BA, time to tau, mean round duration |
| Sensitivity | same as Exp 3 per variant | same; robustness = same sign of the mean difference as the main run | same |

### Outperform and robustness

Outperform rule for RQ5 (Ch3 3.5, Experiment 3, Dec 25): in a given scenario, the adapted mechanism
outperforms the baseline when its minimum participation rate is significantly higher and its overall
balanced accuracy is not significantly lower, both judged by the Wilcoxon signed-rank test with Holm
correction. It is `stats.outperform.outperform(scenario, results)`, with `min_u_higher`, `ba_not_lower`, `outperforms`
and `decidable`, and a column of its own in T-exp3 and T-sens. `decidable` is false when the seeds could not have given a
significant result, so that "does not outperform" says nothing about the mechanism. When the lowest participation is the same under most seeds,
it stays true: the mechanism then does not outperform. "Not significantly lower" is no proof of equal accuracy:
the interval of the difference stands beside the verdict.

### When a finding holds in the sensitivity runs

Robustness rule (Ch3 3.5.5): a comparative finding is robust when the direction of the difference between
the two approaches stays the same across all sensitivity configurations. A finding is one measure in one scenario:

```
direction = sign of (mean of the adapted mechanism - mean of the baseline)
```

With +0.05 in the main run and +0.04, +0.06 and +0.01 in three variants, the sign is plus everywhere, so the finding is robust.
With -0.01 in one of them it is not, whatever the others say.

**"Robust" is about the direction only.** It does not say that a difference is large, significant or real. A difference that is only noise is
robust too when the noise has the same sign in all eight sets of runs. With nothing in common between them that would be rare:

```
chance of eight equal signs = 2 x (1/2)^8 = 2 / 256 = 0.008
```

Each set has one of two signs, so there are 256 patterns, and two of them have the same sign everywhere. That is about 1%. But the main run and
the variants share their seeds and stations, so their noise is alike. With a correlation of 0.8 between normally distributed results the
chance is about 50%, and with 0.9 about 64%. So a robust finding is read together with its intervals, which stand in every cell of T-sens.
And where a variant cannot change a measure at all, it has the main run's numbers and agrees by itself
([which variant reaches which measure](11-experiments.md#which-variant-can-disagree)).

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    FINDING(["One measure in one scenario:<br/>mechanism minus baseline"])
    ZERO{"Is the difference of<br/>the main run zero?"}
    NOTHING(["No direction:<br/>nothing that could hold"])
    OTHER{"Has any variant<br/>another sign?"}
    FLIP(["Not robust: it flips,<br/>named for the discussion"])
    LOST(["Not robust: the difference<br/>is zero in a variant"])
    MISSING{"Does a variant<br/>lack its numbers?"}
    OPEN(["Cannot tell yet"])
    ROBUST(["Robust"])

    FINDING --> ZERO
    ZERO -->|"yes"| NOTHING
    ZERO -->|"no"| OTHER
    OTHER -->|"the opposite sign"| FLIP
    OTHER -->|"zero"| LOST
    OTHER -->|"no"| MISSING
    MISSING -->|"yes"| OPEN
    MISSING -->|"no"| ROBUST

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class NOTHING,LOST,OPEN later
```

Read it from the top. The code is `stats/robustness.py`, and it gets the results of `stats/compare.py` and the verdicts of
`stats/outperform.py` for the main run and for every variant. Ch3 3.5.5 has only the two boxes "flips" and "Robust". The yellow ones are
cases that it does not mention. They were settled on January 2, 2027, before any sensitivity run was there
([15](15-assumptions-and-open-questions.md)):

| Case | What is said | Why |
|---|---|---|
| The main run has a difference of exactly zero | no direction | there is no direction that could stay the same |
| A variant has a difference of exactly zero | not robust, but no flip | the direction of the main run is gone, and no other one took its place |
| The difference is tiny | it counts like any other | Ch3 has no limit, and one chosen now would be a number without a source. So tiny differences can flip, and they can also agree, by luck |
| A variant lacks runs, or nobody reached tau | cannot tell | what is not there cannot agree. When another variant has flipped already, the answer is "no" all the same |
| Some seeds never reached tau | the sign of the seeds that did | as in Experiment 3, a seed without a time is left out of its pair. In the extreme the sign rests on one seed, so T-sens shows the number of pairs |

Beside a flip stands whether the 95% interval **leaves out zero** in the main run and in the variant. This only describes the two intervals. It is
no test: low-tier balanced accuracy, time to threshold and round duration have no p value, so a flip of theirs is never called significant.

**The verdict** of a scenario stays the same when the mechanism outperforms the baseline in the main run and in every variant, or in none
of them. A verdict that cannot be decided is no verdict: it repeats nothing and changes nothing, so the answer is then "cannot tell".

**Significance is not part of the rule.** Every set of runs has its own 16 tests, corrected together as in Experiment 3. Only the
two measures of the outperform rule have a p value there, and a finding can be robust without being significant.

## Tests

- BA equals `sklearn.metrics.balanced_accuracy_score` on random fixtures; present-classes rule on a station
  missing a class.
- u(s) on a hand-made round log; Jain's index edge cases.
- Time to threshold on a hand curve (first crossing, never crossing).
- Wilcoxon against `scipy.stats.wilcoxon`: exact without ties, and all sign patterns with ties.
- Holm against `statsmodels.stats.multitest.multipletests(method="holm")`.
- Wilcoxon wrapper handles all-zero differences (returns p = 1 and a note).
- Mostly equal pairs give "no significant difference" with ten seeds and "cannot decide" with two.
