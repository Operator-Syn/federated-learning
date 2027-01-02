# Possible additions to the thesis

This folder holds write-ups of work that is in the code or the plan but not in the thesis yet. Each file
explains one addition well enough to decide whether it goes in, and gives draft text for the sections it would
change.

Nothing here is part of the thesis until Yash puts it there. The thesis chapters stay the source of truth, and
this folder never edits them.

| File | What it covers | State |
|---|---|---|
| [cs-contribution.md](cs-contribution.md) | What the computer science contribution is, how the participation floor works, what is ours and what is published, and where it overlaps with RBCS-F | Built; Yash asked for the page (Jan 2); Chapter 3 needs no change; no results yet |
| [noisy-sensitivity-run.md](noisy-sensitivity-run.md) | A sensitivity run in which station speeds change every round and late updates are left out | The switch and both runs are built (M8); no results yet, they come with the full sets |
| [validation-checks.md](validation-checks.md) | How validation checks 1, 2 and 4 of section 3.5.5 are judged | Built. Yash decided how check 1 compares and accepted the rule of check 2; the other rules of check 1 and those of check 4 are still open |
| [class-weighted-loss.md](class-weighted-loss.md) | What the class-weighted loss of a batch is divided by | Built, and decided by Yash; compared on the validation months |
| [tier-scores.md](tier-scores.md) | What stands beside the mean score of a tier, and the exact rules for four points that section 3.5 leaves open | Built; for Yash to accept; no results yet |
| [tuning-results.md](tuning-results.md) | What the tuning and the T pilot chose, how sure that is, and the sentences of 3.4.7 and 3.4.9 it touches | Run; the LSTM sizes are an assumption that Yash has not decided on |
| [paired-tests.md](paired-tests.md) | Which measures get a p value, and why ten seeds can carry at most 25 tests in one experiment | Built; Yash chose the two measures of the outperform rule for Experiment 3 (Dec 31); Chapter 3 needs no change; no results yet |
| [robustness.md](robustness.md) | When a finding of Experiment 3 counts as robust in the sensitivity runs, what is used where 3.5.5 is silent, and what the word does not say | Built; the open cases are assumptions; Chapter 3 needs no change; no results yet |
| [mechanism-review.md](mechanism-review.md) | Which statements of Chapter 2, 3.2 and 3.4 about the nine mechanisms differ from their papers, and draft text for the results of the review | For Yash to correct in the thesis |
| [experiment-2-three-mechanisms.md](experiment-2-three-mechanisms.md) | Experiment 2 runs all three mechanisms instead of one, and its rule picks the one for Experiment 3 | Decided by Yash; no results yet; the thesis text stays as it is |

## What each file holds

1. Why the addition exists, and which sections of the thesis it touches.
2. How it works. Every formula is in its own block, with the plain arithmetic and a small example under it.
3. What was measured and how to measure it again from a clean clone.
4. Its limitations and what is assumed.
5. Draft text, marked as draft, for Yash to reword.
6. Sources: only works the thesis already cites for the same claim. A claim without a source says so.

Station names and figures of single stations never go in these files, because the repository is public.
