# Experiment 2 with three mechanisms

**In short:** Chapter 3 lets the review choose one mechanism and then runs Experiment 2 with 13 configurations of it. The study
runs those 13 configurations for each of the three reviewed mechanisms, 39 in all, and one written rule picks the best of
them for Experiment 3. The rule is the one of section 3.5. Only the number of candidates is larger.

**State:** decided by Yash on December 29, 2026. The rule in full was written down on December 30, before Experiment 2
started. No results yet. The text of the thesis stays as it is, so this file only records what differs, for the results
chapter and for questions in the defense.

## What the thesis says, and what is done

| Section | The thesis says | What is done | What stays the same |
|---|---|---|---|
| 3.2 | The review chooses the mechanism to adapt | The review finds that all three meet the criteria and has no clear winner. Experiment 2 chooses | The five criteria and the three mechanisms. The choice and its reasons are reported with the results |
| 3.4.10 | Experiment 2 has 13 configurations | 13 for each mechanism, 39 in all | K, the floors, and the exclusion of floors above K / 47 |
| 3.5, Experiment 2 | "the adapted inclusion-aware client selection mechanism" is evaluated | Each of the three is | Scenario S2, 10 seeds, the target of 0.10, the highest validation score, no test records |
| 3.5, Experiment 3 | The selected configuration is compared with the baseline | The same. The configuration now also says which mechanism | One adapted mechanism against one baseline |

## How the choice works

### Is a configuration feasible?

```
lowest rate = smallest u(s) of the 47 stations over the 10 seeds
feasible    when lowest rate >= 0.10
```

In plain arithmetic: count for each station the rounds in which its update arrived and divide by the 150 rounds. Take the
smallest of all these numbers, over every station and every seed. With 15 rounds it is 15 / 150 = 0.10, which is enough.
With 14 rounds it is 14 / 150 = 0.093, and the configuration is out.

### Which one wins?

```
score = ( sum of the 10 final validation scores ) / 10
```

In plain arithmetic: add the balanced accuracy that the ten final models reach on the validation months and divide by ten.
The feasible configuration with the highest score wins, whichever of the three mechanisms it uses.

Example with made-up numbers: F3AST with K = 10 and a floor of 0.10 has a score of 0.72 and a lowest rate of 0.10. RBCS-F with
K = 15 and no floor has 0.73 and 0.12. E3CS with K = 15 and a floor of 0.10 has 0.74 and 0.05. The last one is out, because
0.05 is below 0.10. The second one wins with 0.73 against 0.72.

## Limitations

- **The winner is partly the luckiest.** With 39 candidates instead of 13, the highest validation score is a little further
  above what the configuration would reach again. Experiment 3 is not affected, because it compares on the test months.
- **A close second is not proved worse.** The rule needs a winner. T-exp2-best shows how far it is ahead of the best
  configuration of each other mechanism, with an interval.
- **Each mechanism has the settings of its own paper.** None was tuned for this study, so the comparison is between the
  mechanisms as published, with the same floor added.
- **Some numbers were known beforehand.** Seven of the 39 configurations, six of them with K = 10, had been run for
  validation check 3 and in trials and checks, one of them with all ten seeds. The review had also simulated who takes
  part with K = 5 and K = 10. The rule follows section 3.5 and was not shaped by them, and Experiment 2 runs
  all 39 again. `docs/decisions.md` lists what was known.
- **The target and the floor are the same number.** A floor of 0.10 has no room above the target of 0.10. In simulations of S2
  with K = 10 all ten seeds reached the target about nine times in ten.

## Draft text for the results chapter

**DRAFT. For Yash to reword. Nothing in Chapter 3 has to change for it.**

> The review in section 3.2 showed that F3AST, RBCS-F and E3CS all meet the five criteria once a participation floor is
> added. The choice between them was left to Experiment 2. Each mechanism was run with the 13 configurations of section
> 3.4.10, which gives 39 configurations, and the rule of section 3.5 was applied to all of them together. The rule was fixed
> before the experiment started. Seven of the 39 configurations had been run earlier to validate the simulation and to try out
> the mechanisms. They were run again and did not change the rule. The configuration it selected was used in Experiment 3.

## Sources

| Claim | Source the thesis already cites for it |
|---|---|
| The target of 0.10 | Section 3.5: T. Huang et al. (2021) and T. Huang et al. (2022) |
| The three mechanisms | Section 3.2: Ribero et al. (2023), T. Huang et al. (2021), T. Huang et al. (2022) |
| One choice over three mechanisms, the order in a tie, one step at the edge of the grid, a lowered target that stays | **No source.** The researchers' own rules, in `docs/plan/15-assumptions-and-open-questions.md` |

## Where it is

| Part | Place |
|---|---|
| The decision | `docs/decisions.md`, entry of 2026-12-29 on Experiment 2 |
| The rule in full, with a diagram | `docs/plan/11-experiments.md`, "How the configuration is chosen" |
| The tables and the heat maps | T-exp2, T-exp2-best and F-4, from `ambagai results report --experiment exp2` |
| Why no mechanism was picked by the review | `docs/mechanism_review.md` |
