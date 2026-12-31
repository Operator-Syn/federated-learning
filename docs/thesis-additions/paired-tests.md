# How the paired tests are done

**In short:** section 3.5.5 compares the two approaches with the Wilcoxon signed-rank test and the Holm correction. It
does not say which measures are tested. That choice matters: with 10 seeds, more than 25 tests in one experiment can never give a
significant result.

**State:** built, with tests against SciPy and statsmodels. No results yet.

**Decided:** Experiment 3 tests two measures, the lowest participation rate and the overall balanced accuracy (Yash, Dec 31, 2026, before its
full runs). Chapter 3 needs no change for it.

## Why this matters

The Holm correction multiplies p values by the number of tests. The smallest p that 10 seeds can give is fixed, so
there is a number of tests from which on even a perfect result is not significant.

```
smallest p = 2 / 2^10 = 2 / 1024 = 0.00195
```

In plain arithmetic: each of the 10 differences can be up or down, which makes 2 x 2 x ... x 2 = 1,024 patterns. Two of them
have all seeds on one side, one up and one down. Two divided by 1,024 is about 0.002.

```
smallest corrected p = number of tests x 0.00195
```

| Measures tested in the 8 scenarios of Experiment 3 | Tests | Smallest corrected p | Below 0.05? |
|---|---|---|---|
| all five of Table 3.4 | 40 | 0.078 | no |
| lowest participation, overall balanced accuracy, low-tier balanced accuracy | 24 | 0.047 | yes |
| **lowest participation, overall balanced accuracy (chosen)** | **16** | **0.031** | **yes** |

## Why not all five

```mermaid
flowchart TB
    FIVE(["Five measures<br/>in eight scenarios"])
    RULE{"Does the measure decide<br/>'outperforms' in section 3.5?"}
    TWO["Lowest participation rate<br/>Overall balanced accuracy"]
    THREE["Low-tier balanced accuracy<br/>Time to threshold<br/>Mean round duration"]
    TEST(["Difference, 95% interval<br/>and corrected p<br/>16 tests"])
    SHOW(["Difference and 95% interval<br/>no p value"])

    FIVE --> RULE
    RULE -->|"yes"| TWO --> TEST
    RULE -->|"no"| THREE --> SHOW
```

1. **Nothing could be significant.** Five measures in eight scenarios are 40 tests.

   ```
   40 x 0.00195 = 0.078
   ```

   The limit is 0.05. So even if all ten seeds agreed in all 40 tests, no result would count.
2. **The correction cannot be split.** One correction for each measure would leave 8 tests in each, but 3.5.5 corrects "within each
   experiment".
3. **Two measures decide "outperforms".** Section 3.5 says when the adapted mechanism outperforms the baseline: the lowest participation
   rate is significantly higher, and the overall balanced accuracy is not significantly lower. Research question 5 also
   asks about station-level balanced accuracy, and about the cost in time to the threshold and in round duration. The other three
   measures answer that part, with their differences and intervals.
4. **Three measures would hardly work.** 24 tests end at 0.047, just under the limit. Then 12 tests need all ten seeds on
   the same side before one with a single small exception can count. With 16 tests, 4 are enough.

More seeds would also make room: with 11, the smallest p is 2 / 2,048 = 0.00098, and 40 times that is 0.039. But the chapter
plans 10 seeds, and its text stays as it is.

**What is not lost:** low-tier balanced accuracy, time to threshold and round duration are in the report with their mean difference and its
95% interval. The text may describe them, but may not call them significant.

**What the choice does not touch:** it says what is worked out after the runs. No model is trained differently, no setting is
picked with it, and no finished run has to be repeated. It was made before the full runs of Experiment 3. Trial runs with two seeds were there
already, but the reason does not rest on them: it is the number of tests and the rule in section 3.5.

## What fits Chapter 3 as it stands

- The test, the level of 0.05, the 10 seeds and one correction for all tests of an experiment are those of 3.5.5.
- 3.5.5 names no list of tested measures, and 3.5 names the two of the outperform rule. So testing these two contradicts nothing.
- Correcting each measure by itself does **not** fit. It would leave 8 tests for each correction, but 3.5.5 says: "The Holm
  correction will be applied to account for multiple statistical comparisons within each experiment." It also protects less,
  because five groups of tests each get their own 5% risk.

## Limits

- Even with 16 tests, at least one of them needs all ten seeds on the same side before anything counts as significant.
- "Not significantly lower" does not prove equal balanced accuracy. The interval shows how large a fall is still possible.
- A seed with the same value on both sides is left out of the test (`ASSUMPTION`). When most seeds are like that, the table says "no
  significant difference" and gives their number.

## Draft text, only if a sentence is wanted

> The Wilcoxon signed-rank test was applied to the two measures that decide whether the adapted mechanism outperforms the
> baseline, the minimum participation rate and the overall balanced accuracy, in each of the eight scenario conditions. The Holm
> correction covered these 16 tests together. With 10 seeds, the smallest possible p value is 0.002, and testing every
> measure in Table 3.4 would have left no test able to reach the 0.05 level. The other measures are therefore reported as
> mean differences with 95% confidence intervals.

## Where it is

| What | Where |
|---|---|
| The picture and every rule | `docs/plan/10-evaluation-metrics-statistics.md`, "Statistics" |
| Code | `src/ambagai/stats/` |
| Setting | `stats.tested` in `configs/base.yaml` |
| Tests | `tests/test_stats_wilcoxon.py`, `tests/test_stats_holm.py`, `tests/test_stats_compare.py` |

## Sources

None is cited for the limit of 25 tests: it follows from counting the patterns, as shown above.
