# Validation check 4: does every mechanism behave as its paper says?

**Result: {verdict}.** Seed {seed}, made-up stations, no training and no participation floor.
{trial}
{rules}

The limits are an assumption (plan chapter 15) that Yash still has to accept.

## How it is judged

The simulator's own mechanisms choose stations round after round. Who is online is drawn at random, with the
numbers of each paper, and once more with {n_stations} stations that are online as in scenario S2. Every equation was
written a second time from the paper, and both versions have to agree in every round. The other rules look at
where a mechanism ends up after thousands of rounds, which the papers show in a table, a figure or a proof.

These are not results of the study. They say that the mechanisms are built right, not that one of them is better.

![Share of rounds in which each group was selected so far]({figure})

## F3AST

The score decides who is selected, and the rate is a smoothed record of earlier selections:

```
score = ( data share / rate )^2
new rate = (1 - beta) x old rate + beta x (1 when selected, else 0)
```

The paper's example has two clients with the same amount of data and one place. One is online in 37.5% of the rounds
and the other in 80%. F3AST should take the rare one whenever it is there, which gives 0.375 and 0.5. Here it
ends at {toy_first:.3f} and {toy_second:.3f}. Giving each an equal chance ends at {naive_first:g} and {naive_second:g}.

{f3ast}

A run of the study has {run_length} rounds and a beta of 1/{run_length}, so part of the starting rate is still there at the end:

```
(1 - 1/{run_length})^{run_length} = {start_left:.0f}%
```

The estimate follows the real share only in longer play. That is why the rule about it leaves out the first rounds.

## RBCS-F

Each station has a queue that shows how far it is behind its promised share, and the group with the lowest cost is
selected:

```
new queue = old queue + target - (1 when selected, else 0), never below 0
cost = V x (time of the slowest one selected) - (sum of the queues of those selected)
```

{rbcs_f}

As long as the queues stop growing, every station gets its promised share in the long run. In this study the target
is three quarters of an equal share, 0.75 x {k} / {n_stations} = {target:.3f}.

{tradeoff}

With a large V the rounds are shorter and the slow stations wait much longer. After these rounds some of them are still far
below the promised share, as the paper warns for a limited number of rounds (section 5.2.2, p. 8). So the
promise is judged with V = 5, which the study uses, and the large V is only shown.

## E3CS

Every station has a minimum chance, and the rest of the places is shared out by weight. The weight grows when a
station returns its model:

```
chance = minimum + (K - N x minimum) x weight / (sum of all weights)
```

{e3cs}

In this study the minimum is half of an equal share, 0.5 x {k} / {n_stations} = {minimum:.3f}. The stations are drawn one after
another, so the share of rounds is not exactly the chance: a station with a small chance is selected a little more often than
its chance says, and one with a large chance less often. So the chances are tested exactly, and the shares only from
below. E3CS prefers stations that return reliably. Here those are the ones that are often online.

## Can this check fail?

These mechanisms are wrong on purpose. Each is judged by the rules above, and has to be rejected.

{faults}
