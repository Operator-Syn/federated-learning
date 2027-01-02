# When a finding holds in the sensitivity runs

**In short:** section 3.5.5 calls a finding robust when its direction is the same in all sensitivity runs. It does not say what
happens with a difference of zero, a very small one, or a run that is missing. This page writes down what we use, and what "robust"
does not say.

**State:** built and tested. No results yet; they come with the full sets of Experiment 3 and the seven variants.

**Chapter 3 needs no change for it.** The rule is the one of 3.5.5. Only the cases that it leaves open are added.

## The rule

A finding is one measure in one scenario. Its direction is the sign of the difference between the two approaches:

```
direction = sign of (mean of the adapted mechanism - mean of the baseline)
```

In plain arithmetic: take the average of the ten seeds for the adapted mechanism, subtract the average of the same ten seeds for the
baseline, and look at whether the answer is plus or minus.

| Made-up example | Main run | Variant 1 | Variant 2 | Robust? |
|---|---|---|---|---|
| lowest participation rate | 0.30 - 0.25 = +0.05 | 0.29 - 0.25 = +0.04 | 0.26 - 0.25 = +0.01 | yes, plus everywhere |
| balanced accuracy | 0.72 - 0.71 = +0.01 | 0.70 - 0.71 = -0.01 | 0.73 - 0.71 = +0.02 | no, variant 1 is the other way |

The real table has seven variants, and the verdict "outperforms the baseline" of each scenario is compared in the same way.

## What we use where 3.5.5 is silent

| Case | What the table says | Why |
|---|---|---|
| The main run has a difference of exactly zero | no direction | there is nothing that could stay the same |
| A variant has a difference of exactly zero | not robust, but not a flip | the direction is gone, and no other one took its place |
| The difference is very small | it counts like any other | we have no source for a limit |
| A variant is not finished | cannot tell | a run that is missing cannot agree |
| Too few seeds to decide "outperforms" | cannot tell | such a verdict repeats nothing and changes nothing |

All five were written down before any sensitivity run was there, so the numbers could not influence them (`ASSUMPTION`).

## What "robust" does not say

It is about the direction only. It does not say that a difference is large, significant or real. If two approaches were equally good, their
differences would be pure luck, and luck can also have the same sign eight times:

```
chance = 2 x (1/2)^8 = 2 / 256 = 0.008
```

In plain arithmetic: each of the eight sets of runs, the main one and seven variants, can be plus or minus, which makes
2 x 2 x ... x 2 = 256 patterns. Two of them have the same sign everywhere. Two divided by 256 is about 1%.

That would be rare, but it holds only for sets of runs that have nothing in common. Ours share their seeds and stations, so their luck is
alike too. With a correlation of 0.8 between them the chance is about 50%. So the discussion should not rest a claim
on the word "robust" alone. Every cell of the table has the 95% interval beside the difference and says when zero is inside it.

## Some variants cannot disagree

The deadline and the labels do not reach every measure:

- **Shorter or longer deadline:** the server waits for every station that it can reach. The deadline only caps how long a round counts, when a
  selected station is offline or slower than the deadline. So participation and balanced accuracy are exactly those of the main run.
- **Other surge thresholds:** the labels change, but no mechanism looks at them when it picks stations. So participation and round
  duration are exactly those of the main run.

In the small version every one of these runs had the same values as the main run. Such a variant agrees by itself, which says nothing
about robustness. What is left for each measure:

| Measure | Variants that can disagree | Number |
|---|---|---|
| lowest participation rate | random tiers, both noise levels | 7 - 2 - 2 = 3 |
| balanced accuracy | both surge thresholds, random tiers, both noise levels | 7 - 2 = 5 |
| round duration | random tiers, both deadlines, both noise levels | 7 - 2 = 5 |

This makes luck more likely too. For the lowest participation rate only the main run and three variants have numbers of their own:

```
chance = 2 x (1/2)^4 = 2 / 16 = 0.125
```

In plain arithmetic: four sets of runs with plus or minus make 2 x 2 x 2 x 2 = 16 patterns, and two of them have the same sign
everywhere. Two divided by 16 is about 13%, and not 1%. The shared seeds come on top.

In S0 every station is always online, so the tiers do not matter there for participation and time, and the longer deadline changes
something only when a station is slower than the main one. T-sens names these variants for every
finding, in the column "Same numbers in". The seven variants of 3.5.5 all stay, and so does its rule.

## What the tables hold

- **T-sens:** the five measures of Table 3.4 in the eight scenarios, with the main run and the seven variants side by side.
- **T-sens-verdict:** whether the adapted mechanism outperforms the baseline, per scenario, in the main run and in each variant.
- **T-sens-flips:** every finding that goes the other way in a variant. The discussion has to mention each of them.

Only the lowest participation rate and the overall balanced accuracy have a p value ([why](paired-tests.md#why-not-all-five)). For the
other three measures the tables give the difference and its interval, and never the word significant.

## Limits

- "Robust" counts all seven variants, as 3.5.5 says, also those that cannot disagree. Read it together with "Same numbers in".
- A finding that flips is not wrong. It depends on the setting that was changed, and the table says which one that is.
- A flip between two intervals that both include zero can be luck. T-sens-flips says for each one whether both leave out zero.
- The time to the threshold uses only seeds in which both approaches reached it, so its direction can rest on a few seeds. The cell then
  gives their number.
- Each variant changes one thing. The tables cannot say what two changes together would do.

## Draft text, only if a sentence is wanted

> A finding was considered robust when the sign of the mean difference between the adapted mechanism and the baseline was the same in
> the main experiment and in all seven sensitivity configurations. This describes the direction of a difference and not its size or its
> statistical significance. The two deadline configurations affect only the round duration and the time to the threshold, and the two
> surge thresholds do not affect participation or round duration, so their agreement on the measures they cannot change was not taken
> as evidence. Findings that changed direction are listed and discussed together with the setting that was changed.

## Where it is

| What | Where |
|---|---|
| The picture of the rule | `docs/plan/10-evaluation-metrics-statistics.md`, "When a finding holds in the sensitivity runs" |
| The picture of the tables | `docs/plan/11-experiments.md`, "The robustness table" |
| Code | `src/ambagai/stats/robustness.py`, `src/ambagai/reporting/robustness.py` |
| Settings | `sensitivity.variants` in `configs/base.yaml` |
| Command | `ambagai results all`, as its last step |
| Tests | `tests/test_stats_robustness.py`, `tests/test_reporting_robustness.py`, `tests/test_study_robustness.py` |

## Sources

None is cited. The rule is that of 3.5.5, and the 1% follows from counting the patterns, as shown above. The 50% is worked out for
normally distributed results (`docs/plan/10-evaluation-metrics-statistics.md`).
