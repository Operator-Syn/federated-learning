# How validation checks 1, 2 and 4 are judged

**In short:** section 3.5.5 says that the simulation will be validated before the experiments. For the first check it
compares federated with centralized training, and for the second the observed with the assigned availability. It does
not say how long the centralized model trains, or how close is close enough. For the fourth check it says that each
mechanism has to behave as its reference study describes, and not how that is seen. This file explains what the code does.

**State:** the three checks are built. The third one, on the participation floor, has its own place in
`docs/plan/11-experiments.md`.

- Check 1, how long the centralized model trains: **decided by Yash, Dec 27, 2026.** The limit of
  0.05 too (Dec 27: "Keep 0.05"), asked after 0.014 had been measured. Its other rules have not been put to Yash.
- Check 2: **accepted by Yash, Dec 27, 2026.** The wider limit per station and the test on stations that are online
  together were explained right after the first yes, and Yash answered "address that" and "i am good".
- Check 4: its rules and limits **have not been put to Yash yet.**

The full list of what differs from the original plan, with the state of each point, is in
`docs/plan/15-assumptions-and-open-questions.md` ("Checks 1 and 2 beside the original plan").

## Why this needs a few sentences in the thesis

Section 3.5.5 says "substantial differences will be investigated". A reader will ask what counts as substantial. Someone
who repeats check 1 from the text alone could also train the centralized model much longer and find a large gap that has
nothing to do with the simulation.

## Check 1: federated against centralized training

Federated: scenario S0, all 47 stations in every round, 150 rounds. Centralized: the same model from the same first
weights, trained on the records of all stations together. Both are scored on the validation months.

### How long the centralized model trains

It is judged after as many training steps as the federated run takes. The 47 stations of a round train side by side and
are averaged. So the averaged model moves by the average of the stations' steps, each weighted by its share of the records:

```
steps in a round = E x sum over the stations of [ n(s) / N x ceil( n(s) / 16 ) ]
```

- `E` is the number of local passes, 2.
- `n(s)` is the number of training records of station s, and `N` that of all stations.
- `ceil( n(s) / 16 )` is the number of batches of 16 that the records make, with a last, smaller one counted as one.

In plain arithmetic: count the steps of each station, multiply each count by the station's share of the records, add
them up, and double the result because of the two passes.

Example with two made-up stations of 160 and 32 records:

```
steps:   160 / 16 = 10      and  32 / 16 = 2
shares:  160 / 192 = 0.83   and  32 / 192 = 0.17
one pass:  0.83 x 10 + 0.17 x 2 = 8.7 steps
```

In this study a round is 24.2 steps, and 150 rounds are 3,635. The centralized model takes 501 steps in one pass over all
records, so it is judged after 3,635 / 501 = 7.3, rounded 7 passes.

### Why not equally many passes

The plan first let the centralized model use every record as often as the federated run does, 150 x 2 = 300 times. After
that many passes it has overfitted: it keeps getting better at the months it trains on and gets worse at later ones.

| Centralized model | Score on the training months | Score on the validation months |
|---|---|---|
| Around pass 11, its highest | 0.744 | 0.721 |
| Around pass 300 | 0.927 | 0.623 |

The validation scores in this table are averages over 5 passes.

### What was found

Mean balanced accuracy on the validation months over 10 seeds, with the tuned settings. The gap is federated minus
centralized, and the limit is 0.05.

| Compared after | Federated | Centralized | Gap | Decides |
|---|---|---|---|---|
| Equally many steps, 7 passes | 0.733 | 0.719 | 0.014 | yes |
| Equally many passes, 300 | 0.733 | 0.625 | 0.108 | no |

**Known beforehand:** equal steps were not chosen blindly. When Yash decided on Dec 27, both gaps had been measured
with the starting settings, before the tuning: 0.012 after equally many steps and 0.103 after equally many passes. So
it was known which comparison would pass. The reason for the choice is the overfitting above, and the other gap is
always reported beside it. The table shows the tuned settings, which were measured after the decision.

### A case in which nothing may differ

A small gap does not prove that the averaging is right. So the check also plays 20 rounds in which every station takes one
step over all of its records, without class weights. The averaged model then has to be the centralized one, up to
rounding. It was, and three averages that were wrong on purpose were noticed.

## Check 2: observed against assigned availability

Each scenario is drawn with the simulator's own code, only for more rounds than a run has: 10,000, and 190,000 in S3.
There an offline station tends to stay offline, so 19 rounds tell as much as one independent round:

```
(1 + 0.9) / (1 - 0.9) = 1.9 / 0.1 = 19
```

| What is compared | Limit |
|---|---|
| Each station's share of rounds online with its chance in Table 3.2 | 3.9 standard errors |
| Each tier's average share with its chance | 0.01 |
| Each tier's mean outage with L of Eq 3.5 | 10% of L |
| How much the number of stations online changes from round to round, with stations that are independent | 5% |

The standard error is the usual size of a difference that comes from luck alone:

```
standard error = sqrt( p x (1 - p) / rounds )
```

In plain arithmetic, for p = 0.5 and 10,000 rounds: 0.5 x 0.5 = 0.25, divided by 10,000 is 0.000025, and the root of that is
0.005. A station may be off by 3.9 x 0.005 = 0.0195.

The plan first asked for every station to lie inside its own 99% interval. With 47 stations at 99% each, all of them are
inside in only 0.99 x 0.99 x ... (47 times) = 62% of tries, so correct code would fail in about 4 of 10. The check also draws
twelve generators that are wrong on purpose, and each has to be rejected.

The simulator passed with seed 0 in all 8 scenario conditions.

## Check 4: the mechanisms against their papers

The three mechanisms choose among made-up stations for thousands of rounds. Nothing is trained, because only the choice
and the averaging are looked at. Each one gets the clients and settings of its own paper, and then 47 made-up stations
with the settings of this study.

**In every round** the numbers have to be those of the paper's equations. The equations were written a second time for
this, apart from the simulator, so one mistake would have to be made twice to stay hidden.

**After many rounds** each mechanism has to be where its paper says:

| Mechanism | What its paper says | Found, seed 0 |
|---|---|---|
| F3AST | Two clients that are online in 37.5% and 80% of the rounds are selected in 0.375 and 0.5 of them (Ribero et al., 2023, p. 2) | 0.373 and 0.505 |
| RBCS-F | Every client gets its promised share of rounds, here 0.150 (Huang et al., 2021, p. 8) | 0.148 or more, with V = 5 |
| E3CS | Every client keeps its minimum chance, here 0.100, and about 65% of the selected clients succeed (Huang et al., 2022, p. 7 and 12) | 0.0996 or more; 64.6% |

Why the second client of F3AST gets 0.5, in plain arithmetic: the first one is there in 0.375 of the rounds and is then taken
every time. The second one is there in 0.8 of the other rounds:

```
0.8 x (1 - 0.375) = 0.8 x 0.625 = 0.5
```

Nineteen versions that are wrong on purpose are played as well, for example one that never learns and one that averages
like the baseline. Each has to be rejected.

**What a reader should know about the length of a run.** The papers' promises are for long training. A run of this study
has 150 rounds. After that many rounds F3AST's rate still holds 37% of its starting value, and the slowest clients of
RBCS-F's paper had 0.110 of the rounds instead of 0.150.

## Limitations

- **The limits are choices.** The limit of 0.05 in check 1, which was kept after the difference was known, and those of check 2 come from no source. For check 2 a
  simulation showed that they accept correct code and reject small mistakes.
- **Check 1 is not a claim about the methods.** It looks for mistakes in the simulation. It does not show that federated
  training is as good as centralized training in general.
- **Few rare records.** The validation months have 23 below-usual records, so a single one moves a score by about 0.014.
- **Not noticed by check 2:** a single station whose chance changes during a run while its average stays right.
- **Check 4 says that the mechanisms are built right, not which one is better.** Its stations are made up.
- **E3CS does not select a client exactly as often as its chance says.** Clients are drawn one after another, so a small
  chance is drawn a little more often and a large one less often. The paper treats the two as the same (p. 6).
- As section 3.5.5 says, the checks confirm the simulation and not the real stations.

## Draft text for the thesis

**DRAFT. For Yash to reword.**

### Section 3.5.5, after the sentence on the comparison with centralized training

> Both models are compared after the same number of training steps, because a centralized model that passes over the
> records as often as the federated run does would overfit the training months. A difference of more than 0.05 in
> balanced accuracy on the validation months, averaged over the 10 seeds, is treated as substantial.

### Section 3.5.5, after the sentence on the observed availability rates

> The availability of each scenario is drawn for 10,000 rounds, and for 190,000 rounds in S3, where consecutive rounds
> depend on each other. The observed rate of each station has to lie within 3.9 standard errors of its assigned
> probability and the average rate of each tier within 0.01. The mean length of the outages has to lie within 10% of
> Equation 3.5, and the number of stations online has to vary as it would if the stations were independent.

### Section 3.5.5, after the sentence on the mechanisms

> Each mechanism is run on simulated clients with the settings of its reference study, without the participation floor.
> Its rates, queues or probabilities, its choice and its weights have to match the published equations in every round.
> Over the whole run, F3AST has to reach the participation rates of the example of Ribero et al. (2023), RBCS-F has to
> give every client its guaranteed rate (Huang et al., 2021), and E3CS has to keep its minimum probability (Huang et
> al., 2022).

## Sources

| Claim | Source the thesis already cites for it |
|---|---|
| Federated training is compared with centralized training on the pooled records | Section 3.5.5 of the thesis; no citation there |
| Counting the steps of a round by the stations' shares of the records | **No source.** It follows from the weights of Equation 3.6 |
| What each mechanism has to do in check 4 | Ribero et al. (2023), T. Huang et al. (2021) and T. Huang et al. (2022), on the pages given above |
| The limits of all three checks | **No source.** Choices by the researchers, supported for check 2 by the simulation in `docs/plan/15-assumptions-and-open-questions.md` |

The draft text gives no citation for them.

## How to get the numbers again

After `uv run ambagai data build`:

```bash
uv run ambagai validate check1
uv run ambagai validate check2
uv run ambagai validate check4
```

Check 1 runs on Flower and takes about 9 minutes on 4 cores with `--workers 4`. `--seed 0` gives a small version with
one seed in about 3 minutes. Check 2 takes about 10 seconds. Check 4 takes about 40
seconds and needs no data. More on this is in `docs/plan/11-experiments.md`, "Running checks 1, 2 and 3" and "How
check 4 decides".

The reports are `check1.md`, `check2.md` and `check4.md` in `results/validation/`. They are not in the repository, because the
second has a row for every station.

## Where it is in the code

| Part | Place |
|---|---|
| Check 1 | `src/ambagai/experiments/check1/`; how long the centralized model trains is in `effort.py` |
| Check 2 | `src/ambagai/experiments/check2/`; the limits are applied in `measure.py` |
| Check 4 | `src/ambagai/experiments/check4/`; the equations of the papers are in `paper.py` |
| Settings | the `validation` section of `configs/base.yaml` |
| Tests | `tests/test_check1_parts.py`, `tests/test_check1_run.py`, `tests/test_check2_measure.py`, `tests/test_check2_run.py`, `tests/test_check4_paper.py`, `tests/test_check4_run.py` |
| Plan | `docs/plan/11-experiments.md`, "Validation checks", and `docs/plan/15-assumptions-and-open-questions.md` |
