# What stands beside a tier's mean score

**In short:** section 3.5.2 reports the mean balanced accuracy of each availability tier. Most low-tier stations
have no below-usual month in the test months, and such a station is scored on the easier levels only. The low tier
can then look better predicted than it is. The tables therefore show two more things beside each mean: how many of
the tier's stations lack a level, and the recall of each level over the whole tier.

**State:** built. Every run stores both, and the second table of Experiment 1 (T-exp1-tiers) shows them. There are no
results yet, because Experiment 1 has not run.

**Decided by:** recorded for Yash. The dated entries are in `docs/decisions.md` and
`docs/plan/15-assumptions-and-open-questions.md`.

## Why this needs a sentence in the thesis

Section 3.5.2 already says that a station without all three levels is scored on the levels it has, and that these
stations are identified separately. It does not say how many there are, or what that does to the mean of a tier. A
reader who compares the tier means alone could conclude that rarely available stations are predicted best.

The rule itself stays as section 3.5.2 has it. Only the two companions are added.

## How it works

### The score of a station

```
score(s) = ( sum of the recalls of the levels that station s has ) / ( number of those levels )
```

In plain arithmetic: for each level the station has, divide the months found by the months there are. Add these
shares and divide by how many levels there were.

Example with made-up numbers. Two stations are predicted equally well: 0.40 of the below-usual months are found, 0.90
of the usual ones and 0.80 of the surges. The first station has all three levels, the second has no below-usual month:

```
first:   (0.40 + 0.90 + 0.80) / 3 = 2.10 / 3 = 0.70
second:         (0.90 + 0.80) / 2 = 1.70 / 2 = 0.85
```

The second score is higher by 0.15, although nothing about its predictions is better.

### The first companion: stations that lack a level

This is a count for each tier. It depends on the records only, so it is the same in every run:

| Tier | Stations | Without below usual | Without surge | Without at least one level |
|---|---|---|---|---|
| High | 16 | 7 | 0 | 7 |
| Medium | 15 | 7 | 0 | 7 |
| Low | 16 | 13 | 5 | 14 |
| All | 47 | 27 | 5 | 28 |

### The second companion: the recall of each level over the tier

```
recall(tier, c) = ( months of level c that were found, all stations of the tier together )
                  / ( months of level c, all stations of the tier together )
```

In plain arithmetic: put the test months of all stations of the tier on one pile, and divide the months of a level that
were found by all months of that level. A station without the level adds nothing to either number, so it can neither
raise nor lower the result.

The pile is small for below usual. The test months hold this many records of each level:

| Tier | Below usual | Usual | Surge |
|---|---|---|---|
| High | 14 | 726 | 124 |
| Medium | 12 | 633 | 83 |
| Low | 5 | 403 | 66 |

## Limitations

- **Few below-usual months in the low tier.** With 5 records, one more or less found moves the recall by 1 / 5 = 0.20.
  The number is shown so that the mean is not misread. It is too coarse to rank the tiers by.
- **The two-month test window is the cause.** Over a longer window fewer stations would lack a level.
- **The companions correct nothing.** The means stay as section 3.5.2 defines them, and the paired comparison of the two
  approaches is not affected: both are scored on the same stations and months.

## Other points that section 3.5 leaves open

The code needs an exact rule for each of these. All of them are assumptions until Yash accepts them.

| Section | What it says | What the code does |
|---|---|---|
| 3.5.2 | "the lowest-performing 10% of stations" | 10% of 47 is 4.7, rounded up: the mean of the 5 stations with the lowest scores |
| Table 3.4 | participation is better when it is "more evenly distributed" | two numbers: the standard deviation of the 47 rates, and Jain's index (below) |
| 3.5.3 | tau is 90% of the baseline's mean score under S0 | tau is made only when all ten S0 runs are finished; time to tau is worked out after the runs, because a run cannot know tau |
| 3.5.5 | "mean ± 95% confidence interval" | Student's t interval over the ten seeds (below) |

Jain's index:

```
J = ( sum of the 47 rates )^2 / ( 47 x sum of the squared rates )
```

In plain arithmetic: add the rates and multiply the total by itself. Divide by 47 times the total of each rate multiplied
by itself. It is 1 when all stations have the same rate and 1 / 47 = 0.02 when a single station does all the work.
When no station ever took part it is 0 divided by 0, so it has no value.

The interval:

```
mean +- 2.262 x sd / square root of 10
```

In plain arithmetic: divide the spread of the ten values by 3.16 and multiply by 2.262. The result goes on both sides of
the mean.

## Draft text for the thesis

**DRAFT. For Yash to reword.**

### Section 3.5.2, after the sentence on stations without all three categories

> In the test months, 28 of the 47 stations have no record of at least one demand level, most often below usual. This
> affects 14 of the 16 stations in the low tier and 7 of the 16 in the high tier. Because a station without
> below-usual months is scored only on the levels that are easier to predict, the mean of a tier is reported together
> with the number of its stations that lack a level and with the recall of each level over all test records of the tier.

### Section 3.5.2, for the lowest 10%

> The lowest-performing 10% of the 47 stations are taken as the five stations with the lowest scores.

### Section 3.5.1, for the evenness of participation

> How evenly participation is spread is described by the standard deviation of the 47 participation rates and by Jain's
> index, which is 1 when all stations participate equally often.

## Sources

| Claim | Source the thesis already cites for it |
|---|---|
| A station is scored on the levels it has | **No source.** Section 3.5.2 states it as the study's own rule |
| The two companions of a tier's mean | **No source.** An addition by the researchers, supported by the counts above |
| Jain's index | **No source.** The thesis does not cite one, so a reviewed paper is needed before the index goes in |
| Student's t interval for a mean | **No source.** A standard method; section 3.5.5 names the interval without a method |

The draft text gives no citation for any of these.

## How to see it

The counts and recalls are in every run's `summary.json`, in the fields `tier_n_flagged` and `tier_recall`. After
the runs of Experiment 1, this writes them for every scenario:

```bash
uv run ambagai results report --experiment exp1
```

The two tables of counts above come from the prepared data (`ambagai data build`) and the tiers of a run.

## Where it is in the code

| Part | Place |
|---|---|
| Scores, missing levels, lowest stations, recall per tier | `src/ambagai/metrics/station_scores.py`, `src/ambagai/metrics/balanced_accuracy.py` |
| Means per tier and the gap | `src/ambagai/metrics/tier_means.py` |
| Evenness | `src/ambagai/metrics/participation.py` |
| tau | `src/ambagai/metrics/threshold.py`, `src/ambagai/metrics/tau_file.py` |
| Interval | `src/ambagai/stats/ci.py` |
| Tables | `src/ambagai/reporting/exp1_tables.py` |
| Tests | `tests/test_metrics_station_scores.py`, `tests/test_engine_measures.py`, `tests/test_reporting_exp1.py` |
| Plan | `docs/plan/10-evaluation-metrics-statistics.md` |
