# Mechanism Review

This file is the Objective 1 record for the mechanism review in Ch3 3.2. It holds one table per mechanism against the five criteria, with page references, and it is extended during implementation as Ch3 3.4 adds each check. The tables, the excluded mechanisms and the checks are filled in M5 under T-DOC-02; this file currently holds the headings and criteria only.

## Five criteria (Ch3 3.2)

1. **C1, round participation.** It must decide which clients take part in a synchronous round, so that it can be compared with a baseline that also decides which clients take part.
2. **C2, intermittent availability and failures.** It must account for clients that are intermittently unavailable or that fail to return a model update.
3. **C3, participation floor or tracking.** It must either set a minimum level of participation for each client or keep track of how often each client takes part, so that the participation floor needed by the fourth research question can be set or added.
4. **C4, scale of the setting.** It must run with 47 clients over a finite number of rounds.
5. **C5, FedAvg weighted averaging.** It must work with the weighted averaging of model updates used in FedAvg (McMahan et al., 2017).

For each mechanism, the review records which criteria it meets as published and which it would meet only after a change.

## F3AST (Ribero et al., 2023)

| Criterion | As published | After adaptation | Page reference |
|---|---|---|---|
| C1, round participation | | | |
| C2, intermittent availability and failures | | | |
| C3, participation floor or tracking | | | |
| C4, scale of the setting | | | |
| C5, FedAvg weighted averaging | | | |

## RBCS-F (T. Huang et al., 2021)

| Criterion | As published | After adaptation | Page reference |
|---|---|---|---|
| C1, round participation | | | |
| C2, intermittent availability and failures | | | |
| C3, participation floor or tracking | | | |
| C4, scale of the setting | | | |
| C5, FedAvg weighted averaging | | | |

### Specification of RBCS-F

The rules as published, for `src/ambagai/selection/rbcs_f.py` and the two parts it is made of,
`src/ambagai/selection/queues.py` and `src/ambagai/selection/exchange_time.py`. Pages are those of the PDF in
`docs/federated-learning/selection-and-inclusion/pdf/`. "Our choice" marks what the paper leaves open; every such choice
is an `ASSUMPTION`.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    ONLINE["Stations that checked in"]
    QUEUE["Queue of every station:<br/>how far it is behind<br/>selection/queues.py"]
    TIME["Lowest likely time<br/>of every station<br/>selection/exchange_time.py"]
    PICK["K stations with long queues<br/>that make no slow round"]
    TRAIN["They train and answer"]
    GROW["Queues: up for everyone,<br/>down by 1 for the selected"]
    LEARN["Learn from the times<br/>of those that answered"]

    ONLINE --> PICK
    QUEUE --> PICK
    TIME --> PICK
    PICK --> TRAIN
    TRAIN --> GROW
    TRAIN --> LEARN
    GROW -->|"next round"| QUEUE
    LEARN -->|"next round"| TIME
```

**The queue** (Eq 6, p. 4):

```
Z(s, t + 1) = max( Z(s, t) + beta - 1[s in S(t)], 0 )
```

Every round a station's queue goes up by the target rate beta, and it goes down by 1 when the station is selected.
With beta = 0.15 and a queue of 0.80, a station that is passed over goes to 0.80 + 0.15 = 0.95. One that is selected
goes to 0.80 + 0.15 - 1 = -0.05, which becomes 0. An offline station's queue grows too.

**The choice** (P4, Eq 21, p. 7), among the stations that checked in:

```
S(t) = the K stations with the smallest   V * max of time(s) - sum of Z(s, t)
```

Take the longest expected time in the group, multiply it by V, and subtract the group's queues. The group with the
smallest result is selected. With V = 5, two places and stations A (queue 3, 1 second), B (queue 2, 1 second) and C
(queue 9, 4 seconds), A and B give 5 x 1 - (3 + 2) = 0, and A and C give 5 x 4 - (3 + 9) = 8. A and B are selected.
Once C's queue is above 17, C is selected although it is slow. Algorithm 1 (p. 7) finds the best group without trying
them all: for each station's time as the limit, it takes the K longest queues among the stations within that limit.

**The expected time** (Eq 14 and 17 to 19, p. 6 and 7), for each station on its own:

```
time_expected = c' * H^-1 * b
H = lambda * I + sum of c c'          b = sum of (measured time) * c
time_lowest = max( time_expected - alpha * root( c' * H^-1 * c ), 0 )
```

This is a ridge regression on the times the station needed before. c holds three facts known before the round: 1
divided by the free computing share, whether the station has to start cold, and the model size divided by the
bandwidth. With c = (1, 0, 1), lambda = 1 and one answer after 6 seconds the expected time is 6 x 2 / 3 = 4 seconds,
and after three such answers 6 x 6 / 7 = 5.1. The choice uses the lowest likely time. It is 0 for a station that never
answered, so such a station looks fast and gets tried.

| Part | Value here | Where in the paper | Note |
|---|---|---|---|
| Stations to choose from | those that checked in, min(K, online) of them | Eq 3 and 4, p. 4 | as published |
| Start | every queue 0, H = lambda x I, b = 0 | Algorithm 2, line 2, p. 8 | as published |
| V, queue against time | 5 | 5, 10, 20 and 50 are tried, none is recommended (p. 9 to 13) | our choice: the fairest one tried, and a smaller V gave a higher final accuracy (p. 12) |
| lambda, ridge | 1 | Table 2, p. 9 | as published |
| alpha, exploration | 0.1 in every round | Table 2, p. 9 | as published; Lemma 1 (p. 7) also has a value that changes with t |
| Context c | (1, 0, 1) for every station | Eq 14, p. 6 | our choice: in the timing model (Ch3 Eq 3.15) stations work at full speed and have no cold start, and what the server knows beforehand is the same for all |
| Two equal queues | random order | not said | our choice; in round 1 all queues are equal |
| A selected station that sends nothing | its queue goes down, no time is learned | Eq 6 counts the selection; line 16 of Algorithm 2 needs a time | our choice: the paper assumes that every selected client answers |
| Averaging weights | n(s) / N(t), as in FedAvg (Ch3 Eq 3.6) | the text gives none (p. 3, stage 4); Fig. 1 shows a plain mean | our choice: it is criterion C5, and the same as the baseline's |
| beta, target rate | 0.75 of an equal share, 0.75 x K / 47; 0.160 for K = 10 | Table 2, p. 9: 0.15 when 8 of 40 are selected | our choice: the same part of an equal share, 0.15 / (8 / 40) = 0.75 |
| Unit of time | the median station time of the run counts as 4.6 seconds | Tables 1 and 2 and the setup on p. 9 | our choice, explained below |

**Why beta is not 0.15 itself.** Eq 4 (p. 4) asks that every client is selected in at least a share beta of the rounds.
With K = 5 an equal share is only 5 / 47 = 0.106, so 47 stations cannot all reach 0.15 and every queue would grow for
ever. The paper's 0.15 is three quarters of its own equal share of 8 / 40 = 0.20. Three quarters of ours is 0.160 for
K = 10, 0.080 for K = 5 and 0.239 for K = 15. This beta belongs to RBCS-F. It is neither the participation floor rho
nor the 0.10 target of Experiment 2.

**The unit of time.** V weighs time against queue length, so it only means something together with a unit. The paper
measures seconds, and the times in this study (Ch3 Eq 3.15) have no unit. Every time is therefore changed first:

```
seconds(s, t) = d(s, t) / (median of d(s) over the 47 stations) * 4.6
```

With a median of 800, a station that takes 1,600 counts as 1,600 / 800 x 4.6 = 9.2 seconds. The median is one number,
fixed before round 1 and the same for every station. The mechanism uses it only as a unit and learns each station's own
time from its answers.

The 4.6 seconds are what the median client of the paper needs. It follows from the paper's setup (p. 9), where a client
of class 1, 2, 3 or 4 needs that many seconds to train at full speed, its free computing share lies between 0.5 and 2,
and a client that was not selected last (8 in 10) starts cold for 1 second:

| Class | Training | Cold start | Upload | Together |
|---|---|---|---|---|
| 1 | 1 x 0.92 | 0.8 | 0.70 | 2.4 |
| 2 | 2 x 0.92 | 0.8 | 1.04 | 3.7 |
| 3 | 3 x 0.92 | 0.8 | 2.00 | 5.6 |
| 4 | 4 x 0.92 | 0.8 | 6.93 | 11.4 |

Half of the clients are in classes 1 and 2, so the median lies between 3.7 and 5.6, at (3.7 + 5.6) / 2 = 4.6. Without
this step the longest time in a group would be in the hundreds. V times that number would outweigh every queue, and
RBCS-F would only look for fast stations.

Two places where the paper disagrees with itself:

- Eq 19 (p. 7) stops the lowest time at 0 and line 9 of Algorithm 2 (p. 8) does not. The code follows Eq 19, which the
  proof uses as well.
- The cold-start mark is defined as "has participated in the last round" and then used for clients that have not (p. 6).
  The code of the test below uses the second meaning. The study has no cold start.

**Check against the paper:** with the paper's 40 clients and settings, the sum of the queues levels off near 85, 170 and
390 for V = 5, 10 and 20, as in its Fig. 2 (`tests/test_selection_published_figures.py`).

## E3CS (T. Huang et al., 2022)

| Criterion | As published | After adaptation | Page reference |
|---|---|---|---|
| C1, round participation | | | |
| C2, intermittent availability and failures | | | |
| C3, participation floor or tracking | | | |
| C4, scale of the setting | | | |
| C5, FedAvg weighted averaging | | | |

### Specification of E3CS

The rules as published, for `src/ambagai/selection/e3cs.py` and its part `src/ambagai/selection/chances.py`. Pages are
those of the PDF in `docs/federated-learning/selection-and-inclusion/pdf/`. "Our choice" marks what the paper leaves
open; every such choice is an `ASSUMPTION`. The paper writes k for the places in a round and K for the number of
clients. Here K is the places, as in the thesis, and there are 47 stations.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    FLOOR["The floor takes its places first<br/>(off when rho = 0)"]
    ALL["All other stations,<br/>online or not"]
    WEIGHT["Weight of every station:<br/>how well it did before"]
    CHANCE["Chance of every station:<br/>a minimum plus a share by weight<br/>selection/chances.py"]
    DRAW["Draw a different station<br/>for every place left"]
    TRAIN["They train, some fail"]
    RAISE["Raise the weight of a drawn station<br/>that sent a usable update"]
    AVERAGE["Average: each usable update by its share<br/>of all rows, the current model for the rest<br/>selection/e3cs.py"]

    FLOOR --> ALL
    FLOOR --> TRAIN
    ALL --> CHANCE
    WEIGHT --> CHANCE
    CHANCE --> DRAW
    DRAW --> TRAIN
    TRAIN --> RAISE
    TRAIN --> AVERAGE
    RAISE -->|"next round"| WEIGHT
```

**The chances** (Eq 17, p. 8):

```
p(s) = sigma + (K - 47 * sigma) * w(s) / (sum of all w)
```

Every station first gets the minimum chance sigma. What is left of the K places is shared out by weight. With 4
stations, 2 places and sigma = 0.25, 4 x 0.25 = 1 place is given away as minimum and 1 is left. Weights of 1, 1, 1 and
2 give the last station 0.25 + 1 x 2 / 5 = 0.65 and the others 0.25 + 1 x 1 / 5 = 0.45. Together that is 2, the number
of places.

A chance above 1 is cut to 1, and the rest is shared again among the others (Eq 18 to 23, p. 8 and 9; Algorithm 2,
p. 10). Weights of 1, 1 and 8 with 2 places and no minimum would give the last station 2 x 8 / 10 = 1.6. It gets 1, and
the other two share the second place, 0.5 each.

**The draw** (p. 6 and p. 9): K different stations, one after another, each time in proportion to the chances of the
stations that are left. The paper calls this a multinomial draw without replacement. It takes p(s) as the exact chance
of being selected, which is close but not exact, because the chances change after every draw.

**The weights** (Eq 15 and 16, p. 8):

```
x(s) = 1 / p(s) when s was selected and sent a usable update, otherwise 0
w(s, t + 1) = w(s, t) * e^( (K - 47 * sigma) * eta * x(s) / 47 )
```

A success raises a station's weight, and it raises it more when the station had a small chance. With K = 10 and sigma =
0.106 the first part is (10 - 47 x 0.106) x 0.5 / 47 = 0.053. A station selected with a chance of 0.2 grows by the
factor e^(0.053 / 0.2) = e^0.27 = 1.3. A failure changes nothing. A station whose chance was cut to 1 keeps its weight.

| Part | Value here | Where in the paper | Note |
|---|---|---|---|
| Stations to choose from | all 47, online or not | Algorithm 1, line 4, p. 9 | as published (Ch3 3.4.5) |
| Start | every weight 1, so every chance is K / 47 | Algorithm 1, line 1, p. 9 | as published |
| sigma, minimum chance | half an equal share, 0.5 x K / 47; 0.106 for K = 10 | E3CS-0.5, p. 11: 0.5 x 20 / 100 = 0.10 | our choice among the paper's 0, 0.5, 0.8 and "inc" |
| eta, learning rate | 0.5 | Table I, p. 11 | as published |
| Success | the update was used in the average | Eq 5 and 8, p. 6 and 7: one mark for both | as published; a rejected update counts as a failure (p. 5: the server checks what comes back) |
| Averaging | a station counts with its share of the training rows of all 47 stations; w(t) stands in for everyone who sent nothing usable | Eq 5, p. 6; Algorithm 1, line 9, p. 9 | as published |
| Stations picked by the floor | chance 1, weight unchanged; the rule above then runs on the places and stations left | the paper has no floor | our choice, explained below |

Why sigma is half an equal share: Ch3 3.4.3 describes E3CS by its minimum chance in every round. E3CS-0 has none, and
E3CS-inc has none in the first quarter of the rounds (p. 11). Of 0.5 and 0.8, 0.5 reached the highest final accuracy of
all seven schemes on both data sets when the clients' data were uneven and FedAvg was used (Tables II and III, p. 13
and 14). It is also the 0.10 that the thesis quotes for this paper in Ch3 3.5.

**The averaging** (Eq 5, p. 6; Algorithm 1, line 9, p. 9):

```
w(t + 1) = sum over all 47 stations of share(s) * v(s, t)      share(s) = n(s) / (n(1) + ... + n(47))
v(s, t) = w(s, t) when s was selected and sent a usable update, otherwise w(t)
```

The shares of all stations add up to 1, so this is the same as moving the current model by part of each change:

```
w(t + 1) = w(t) + sum over the returned stations of share(s) * ( w(s, t) - w(t) )
```

With four stations of 100, 200, 300 and 400 rows, of which the first two return, the shares are 0.1 and 0.2. The new
model is 0.1 of the first update, 0.2 of the second and 0.7 of the current model.

FedAvg divides by the rows of the returned stations only, so there the two updates would count 1/3 and 2/3 and nothing
would be left of the current model. **E3CS therefore moves the model much less in a round than the baseline does.** With
10 of 47 equally large stations returning, the shares add up to 10 / 47 = 0.21, about a fifth of the way. This comes from
the averaging alone and not from which stations are selected, so it has to be kept in mind when learning curves are
compared.

**Stations picked by the floor** (our rule). The floor's picks take their places first. E3CS then draws the places left
from all other stations, online or not, with its own rule:

```
sigma(t) = 0.5 * (places left) / (stations left)
step(t) = ( places left - stations left * sigma(t) ) * eta / (stations left)
```

- When the floor picks 3 of 10 places, 7 places and 44 stations are left. The minimum chance is 0.5 x 7 / 44 = 0.080, and
  the step in the exponent is (7 - 44 x 0.080) x 0.5 / 44 = 0.040.
- When the floor picks nobody, both are the published values: 0.5 x 10 / 47 = 0.106 and 0.053.
- When the floor fills all places, nothing is drawn and no weight changes.

A floor pick was in the round for certain, so its chance is 1. The paper leaves the weight of a client alone whose chance
was cut to 1 (Eq 16), and a floor pick is handled the same way.

The step has to follow the places left. With one place and 38 stations left a chance is about 1 / 38 = 0.026. With the
step for ten places, 0.053, one success would multiply a weight by e^(0.053 / 0.026) = 7.5. With the step above it is
0.0066, and e^(0.0066 / 0.026) = 1.28. That is what a success gives without a floor when all weights are equal,
e^(0.053 / 0.213) = 1.28.

The code keeps logarithms of the weights, because a weight can grow too large for a computer number. Only ratios of
weights are used, so this changes no chance.

**Check against the paper:** with the paper's 100 clients, 84, 65, 54 and 47.5% of the selected clients succeed for a
quota of 0, 0.5, 0.8 and 1, as in its Fig. 4, p. 12 (`tests/test_selection_published_figures.py`).

## Excluded mechanisms

The mechanisms excluded from the detailed review in Ch3 3.2 are MIFA, FedBuff, ColRel, FedBalancer, Power-of-Choice and FairFedCS. They are kept as related work. Reasons and page references are filled in M5.

| Mechanism | Reason excluded | Page reference |
|---|---|---|
| MIFA | | |
| FedBuff | | |
| ColRel | | |
| FedBalancer | | |
| Power-of-Choice | | |
| FairFedCS | | |

## Checks added during implementation

Placeholder for the checks added during implementation, as Ch3 3.4 asks. Every check made in this phase is added to the record started in Ch3 3.2. Filled in M5.

| Check | Mechanism or option | Result | Supporting run or page |
|---|---|---|---|

## Choice for Experiments 2 and 3

Placeholder for Yash's future decision at M5 (CP5): which mechanism is adapted for Experiments 2 and 3, or whether Experiment 2 runs for all three. The choice is recorded here and in [decisions.md](decisions.md) when made. No choice has been made yet.
