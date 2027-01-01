# Mechanism Review

This file is the Objective 1 record for the mechanism review in Ch3 3.2. It checks three selection mechanisms against the five criteria, says why six others are left out, and collects what the checks during implementation add (Ch3 3.4). It answers the first research question together with the choice at the end: Yash runs all three in Experiment 2, and its result picks the one for Experiment 3.

**In short:** all three mechanisms can meet all five criteria, so the criteria alone do not decide. With the participation floor, which this study adds to any of them, RBCS-F and F3AST bring every station to a rate of 0.10 at K = 10. At K = 5 a station still misses it in some seeds. RBCS-F has a small lead at K = 10: the stations that are rarely online take part more often, and rounds are about 40% shorter. Against it, it prefers fast stations, so over all stations F3AST spreads the turns more evenly. F3AST also leaves less to choose. This is a judgement for Yash and not a clear result. E3CS fits least, because it draws stations without knowing who is online.

Page numbers are those printed on the pages of the PDFs in `docs/federated-learning/`. All nine papers have highlights and a review note from the group in the Zotero library "Thesis_BJY".

## From nine mechanisms to three

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    NINE["Nine mechanisms<br/>from Chapter 2"]
    WHO{"Does it choose the<br/>clients of a round?"}
    KEEP{"Does it handle absent clients<br/>and count or guarantee turns?"}
    OUT1(["Left out: MIFA, FedBuff,<br/>ColRel, FedBalancer"])
    OUT2(["Left out: Power-of-Choice,<br/>FairFedCS"])
    THREE["F3AST, RBCS-F, E3CS<br/>against five criteria"]
    CHECK["Check 4: does the code<br/>do what the paper says?"]
    CHOICE(["Experiment 2 runs all three<br/>(Yash, CP5)"])
    BEST(["The best one goes<br/>into Experiment 3"])

    NINE --> WHO
    WHO -->|"no"| OUT1
    WHO -->|"yes"| KEEP
    KEEP -->|"no"| OUT2
    KEEP -->|"yes"| THREE
    THREE --> CHECK
    CHECK -->|"yes, all three"| CHOICE
    CHOICE --> BEST

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class CHOICE,BEST later
```

The yellow boxes are newer than the original plan, whose default was to take one mechanism into both experiments. Both experiments are built, and their full
runs are still owed. The first question is criterion 1. The second is criteria 2 and 3.

## Five criteria (Ch3 3.2)

1. **C1, round participation.** It must decide which clients take part in a synchronous round, so that it can be compared with a baseline that also decides which clients take part.
2. **C2, intermittent availability and failures.** It must account for clients that are intermittently unavailable or that fail to return a model update.
3. **C3, participation floor or tracking.** It must either set a minimum level of participation for each client or keep track of how often each client takes part, so that the participation floor needed by the fourth research question can be set or added.
4. **C4, scale of the setting.** It must run with 47 clients over a finite number of rounds.
5. **C5, FedAvg weighted averaging.** It must work with the weighted averaging of model updates used in FedAvg (McMahan et al., 2017).

For each mechanism, the review records which criteria it meets as published and which it would meet only after a change.

## Side by side

| Criterion | F3AST | RBCS-F | E3CS |
|---|---|---|---|
| C1, round participation | Met | Met | Met |
| C2, availability and failures | Met for availability, and it corrects the averaging for it | Met for availability | Met for failures; does not see who is online |
| C3, floor or tracking | Met by tracking; no minimum | Met by both: a minimum rate and a queue per client | Met by a minimum chance; no count of turns |
| C4, 47 clients, finite rounds | Met; the guarantee is for the long run | Met; the guarantee is for the long run | Met; the minimum holds in every round |
| C5, FedAvg averaging | Met, with its own weights | Only after a choice: the paper draws a plain mean, without weights | Met, with a changed form of FedAvg |
| Settings the study has to choose | Starting rate, rate step | Target rate, V, exploration, ridge term, context, weights | Minimum chance per round, learning rate |
| Changes for this study | Floor, fixed K | Floor, weights, exchange times from the timing model | Floor on actual selections |

## F3AST (Ribero et al., 2023)

File: `Ribero2022 - Federated Learning Under Intermittent Client Availability and Time-Varying Communication Constraints.pdf`, the accepted author version.

| Criterion | As published | After adaptation | Page reference |
|---|---|---|---|
| C1, round participation | Met. In each round it picks up to K of the clients that are available, those whose selection lowers the variance bound H(r) most. | The same rule with a fixed K. The paper runs its own experiments with a fixed K of 10. | Eq 4 and Algorithm 1 line 4, p. 5; K = 10, p. 8 |
| C2, intermittent availability and failures | Met for availability: the available set is random, its pattern is not known beforehand, and each update is divided by the client's participation rate to undo the bias. A selected client that then fails is not covered. | Nothing to change. Stations check in before they are selected, so a selected station returns (Ch3 3.4.4). | Unknown pattern, p. 2; available set, p. 4; division by the rate, Algorithm 1 line 9, p. 5 |
| C3, participation floor or tracking | Met by tracking: a smoothed rate per client. It aims at the rates that lower the variance and promises no client a minimum. The authors say that minimum sampling requirements could be added, and leave it at that. | The floor of Eq 3.12 is added, with a count of selections beside the smoothed rate. | Rate, Eq 5, p. 5; possible requirements, Section III-C c, p. 7 |
| C4, scale of the setting | Met. Tested with 100, 500 and 715 clients, 2 to 10 of them per round, over 500 and 1,000 rounds. The proof is for the long run: the rates settle as the rate step goes to 0. | T = 150 and a rate step of 1/T. After 150 rounds the estimate still holds 37% of its starting value (see below), so check 4 looks at short runs too. | Clients, Table II, p. 7; rounds, Table III, p. 8; K, Fig 4, p. 9; Theorem III.3, p. 5 |
| C5, FedAvg weighted averaging | Met. It is written as a change of two steps of FedAvg, the sampling and the averaging. The weight is data share divided by rate, so the weights of one round do not add up to 1, only on average. | Nothing to change. The sum of the weights is logged in every round. | "Beyond FedAvg", p. 5; unbiased update, p. 7 |

**How much of the starting rate is left after a run.** Every round keeps 1 minus the rate step of the old value:

```
share left after T rounds = (1 - 1/T)^T
```

With T = 150 each round keeps 149/150 = 0.9933 of the old value. Multiplied by itself 150 times this is 0.367, so 37% of the starting rate is still in the estimate at the end. A station that was never selected starts at 10/47 = 0.213 and ends at 0.213 x 0.367 = 0.078, not at 0. The good side is that its weight stays bounded, at about 1/0.078 = 13 times its data share. The other side is that the bias of rarely online stations is not fully corrected in a run of this length.

## RBCS-F (T. Huang et al., 2021)

File: `Huang2021 - An Efficiency-boosting Client Selection Scheme for Federated Learning with Fairness Guarantee.pdf`.

| Criterion | As published | After adaptation | Page reference |
|---|---|---|---|
| C1, round participation | Met. Clients report that they are willing, then the scheduler picks up to m of them for a synchronous round. | Nothing to change, m is K. | Stages of a round, p. 3; Eq 4, p. 4 |
| C2, intermittent availability and failures | Met for availability: only clients that reported can be picked, as a hard constraint. A client that is picked and then fails is not covered, because the round waits for all of them. | Nothing to change, for the same reason as F3AST. | Eq 3, p. 4; waiting for all, p. 3 |
| C3, participation floor or tracking | Met by both. Each client has a guaranteed long-term selection rate, and a virtual queue grows while the client is behind it. The guarantee allows short-term shortfalls. | The floor of Eq 3.12 runs first. With the same rate for the floor and the queue, the two aim at the same thing. | Eq 2 and the "soft" constraint, p. 4; queue, Eq 6, p. 4; Theorem 4, p. 8 |
| C4, scale of the setting | Met, and tested closest to this study: 40 clients, 8 per round, up to 500 rounds. The guarantee is for endless training. The authors say that in a finite run fairness can suffer, more so with a larger V. | A small V, and a target rate that the stations can reach (see below). | Simulation, p. 9 and Table 2; finite rounds, Section 5.2.2, p. 8 |
| C5, FedAvg weighted averaging | Hardly stated. The text says that the server aggregates the local models and gives no weights. A small formula in Fig 1 is a plain mean, in which every client counts the same. | FedAvg's weights (Eq 3.6). The selection rule does not depend on the averaging. | Stage 4 of a round and Fig 1, p. 3 |

**When the guarantee can hold.** The paper shows it for a target rate that some selection rule can reach (proof, p. 16 to 17). With N clients and K places this needs two things:

```
target rate x N <= K
target rate     <= availability of the least available client
```

With the paper's rate of 0.15 and 47 stations, 0.15 x 47 = 7.05 places are needed per round, and K = 10 is enough. K = 5 is not. In scenario S4 with a low tier that is online in 0.10 of the rounds, those stations cannot reach a rate of 0.15 under any rule.

**What it optimizes.** Beside fairness it lowers the time of a round, with a learned estimate of each client's model-exchange time (Eq 5, p. 4; Eq 19, p. 7). In this study the times come from the timing model and stay fixed in a run, so there is little to learn.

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

File: `Huang2022 - Stochastic Client Selection for Federated Learning With Volatile Clients.pdf`, the last preprint before the journal version.

| Criterion | As published | After adaptation | Page reference |
|---|---|---|---|
| C1, round participation | Met. It draws k clients per round at random, with chances that it learns. | Nothing to change, k is K. | Eq 4, p. 6; Algorithm 1 line 4, p. 9 |
| C2, intermittent availability and failures | Met for failures: a client may drop out in the middle of a round, and the round ends at a deadline. It learns who fails often and picks them less. It does not know who is online before it draws. | Stations that are offline are treated as failures. The mechanism may then spend places on stations that cannot be reached. | Deadline, p. 5; dropout, p. 6; learning, Eq 15 and 16, p. 8 |
| C3, participation floor or tracking | Met by a minimum chance per client and round, the fairness quota. It is a chance and not a count, and it may be set to 0: one of the paper's own versions uses 0 for the first quarter of the rounds. | The floor of Eq 3.12 on actual selections, and a quota above 0. | Eq 10, p. 7; versions, p. 11 |
| C4, scale of the setting | Met. Tested with 100 clients, 20 per round, over 400 and 2,500 rounds. The minimum chance holds in every single round, not only in the long run. | Nothing to change. | Fig 3, p. 12; Table I, p. 11 |
| C5, FedAvg weighted averaging | Met with a changed form of FedAvg. The current global model stands in for every client that failed and for every client that was not selected. The weights are shares of the data of all clients. | Nothing to change, but it has a cost, explained below. | Eq 5, p. 6; Algorithm 1 line 9, p. 9 |

**What its averaging does to the speed.** The model moves only by the share of all data that the returned stations hold:

```
w(t + 1) = w(t) + sum over the returned stations of [ n(s) / n(all 47) ] x [ w(s, t) - w(t) ]
```

If all stations had equally many records and all 10 selected ones returned, the weights would add up to 10/47 = 0.21. The baseline divides by the records of the returned stations only, so its weights add up to 1. E3CS then takes about a fifth of the baseline's step in each round, which shows in the time to reach the accuracy threshold.

**What a rare station gets.** It favors clients that return reliably. In the paper's own runs the clients with the highest success rate were selected most, even with a high minimum chance (Fig 3, p. 12). For this study that is the wrong direction, and only the minimum chance and the floor work against it.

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

## Who takes part, and how long a round lasts

The criteria come from the papers. This part adds what the rules do with the stations of this study: the real numbers of training rows and tiers, the study's own availability and times, scenario S2, 150 rounds, seeds 0 to 9. Nothing was trained and no score was looked at. After `ambagai data build` this command prints all the numbers again:

```bash
uv run python scripts/compare_participation.py
```

**With a floor of 0.10**, which is how the study would use either of them:

| K = 10 | RBCS-F | F3AST | Better in this study |
|---|---|---|---|
| Stations below a rate of 0.10 | 0 | 0 | the same |
| Lowest rate of a station | 0.100 | 0.100 | the same |
| Low tier, rarely online | 0.21 | 0.12 | RBCS-F |
| High and medium tier | 0.21 and 0.22 | 0.28 and 0.23 | |
| The 12 fastest and the 12 slowest stations | 0.34 and 0.14 | 0.18 and 0.24 | F3AST |
| The 12 stations with the most and with the fewest rows | 0.21 and 0.22 | 0.30 and 0.11 | RBCS-F |
| Evenness over all 47 stations (Jain's index, 1 is even) | 0.85 | 0.90 | F3AST |
| Round time, as a part of the deadline | 0.47 | 0.75 | RBCS-F |

A rate is the share of rounds in which a station was selected and returned. All numbers are averages over the ten seeds, only the lowest rate is the lowest of all ten.

Evenness is worked out from the 47 rates:

```
Jain's index = (sum of the rates)^2 / (47 x sum of the squared rates)
```

Add the rates and multiply the total by itself. Then divide by 47 times the sum of each rate multiplied by itself. If all rates are the same the result is 1.

**With K = 5** the two are closer. Rounds take 0.60 of the deadline with RBCS-F and 0.65 with F3AST, the evenness is 0.97 and 0.99, and the low tier has 0.11 and 0.10. The floor then fills most places, so the method matters less. It also has no room to spare: 0.10 x 47 = 4.7 of the 5 places are needed in every round. Over 100 seeds an average of 0.2 stations per seed stay below 0.10 with F3AST and 0.4 with RBCS-F.

**E3CS stays below 0.10 even with the floor.** The floor counts how often a station is selected (Eq 3.12), and with it every station is selected in at least 0.10 of the rounds. But E3CS also draws stations that are offline, about 2.4 of the 10 places in each round. Such a draw counts as a selection although no update comes back, so the floor does not step in. Counted by the updates that arrived, 13.9 stations are below 0.10 at K = 10 and 24.1 at K = 5. F3AST and RBCS-F only select stations that are online, so for them both ways of counting give the same here.

**F3AST favors stations with much data.** Its score is highest where the data share is large for the rate, so in the long run the rates follow the shares:

```
rate of a station = K x its share of all rows
```

A station with half of the average number of rows is wanted in about half as many rounds: 10 x 0.5 / 47 = 0.106 in place of 10 / 47 = 0.213. In this study the stations with few rows are the ones that are rarely online: the low tier has a median of 119 training rows, the high tier 212.

**RBCS-F favors fast stations.** It counts a slow station as a cost, so it takes one only when its queue is long. That makes rounds shorter and turns less even. Which stations are fast is drawn at random for each seed, so this has nothing to do with the tiers. In this study a station needs the same time in every round, which is easy to learn. With times that change, the gain in time can be smaller.

**Without a floor**, as background:

| K = 10 | Below 0.10 | Lowest rate | High, medium and low tier | Evenness | Round time |
|---|---|---|---|---|---|
| Baseline | 7.1 of 47 | 0.047 | 0.19, 0.17, 0.10 | 0.91 | 0.99 |
| F3AST | 8 of 47 | 0 | 0.30, 0.25, 0.09 | 0.82 | 0.76 |
| RBCS-F | 0.4 of 47 | 0.053 | 0.22, 0.22, 0.21 | 0.85 | 0.42 |
| E3CS | 15 of 47 | 0.013 | 0.22, 0.18, 0.08 | 0.75 | 0.99 |

The eight stations below 0.10 under F3AST are the eight with the fewest rows. All are in the low tier. Two or three of them were never selected, and a larger weight does not help a station that is never selected. The same eight are below 0.10 in S0, where every station is always online, so the data share causes it and not the availability. The floor repairs this. At K = 5 without a floor 14 stations are below 0.10 under F3AST and 35 under RBCS-F, whose target is then 0.75 x 5 / 47 = 0.08.

All mechanisms and the floor are the simulator's own, the same ones that the experiments run.

## Which one fits best

RBCS-F has a small lead at K = 10. It is a judgement for Yash and not a clear result, because each of the two is better on something that the study measures.

| | RBCS-F | F3AST |
|---|---|---|
| Lowest rate at K = 10, with the floor | 0.100 | 0.100 |
| Stations that are rarely online | About as many turns as the others | About half as many, because they also have the fewest records |
| Turns over all stations | Less even: fast stations get more than twice as many as slow ones | More even (Table 3.4 of the thesis counts this as better) |
| Round time | About 40% shorter at K = 10, 8% at K = 5 | Does not look at time |
| Averaging | None of its own, so FedAvg's weights | Divides each update by the rate, which corrects for how often a station takes part |
| Third criterion | Guarantees a rate and tracks it | Tracks a rate, promises none |
| Tested at this size | 40 clients, 8 per round | 100 clients and more |
| Choices left to the study | Six, among them V, the averaging weights and the unit of time | Two, and both follow from K and T |
| The floor's effect (fourth research question) | Small at K = 10, because few stations are behind without it | Easy to see, because eight stations depend on it |
| Work on the thesis | 3.4.4 and 3.4.6 have to be written for it | Already written out |

- **For RBCS-F** speaks the low tier, which this study is about, and the round time.
- **For F3AST** speak the evenness over all stations, the correction in the averaging and the few settings. If these count more, F3AST comes first.
- **E3CS** is third. Without a floor it leaves 15 stations below 0.10. With one it still leaves 14. It spends places on stations that are offline and moves the model slowly.

What this does not show:

- **Which one predicts better.** No run was compared for it.
- **An unbiased choice of a winner.** The tables use the study's own scenario, so choosing by them leans toward what Experiment 3 will measure. They use no test months and no scores. That is why the rule at the end of this file was written down before Experiment 2 started.
- **How the guarantees hold in 150 rounds.** Both are for the long run. F3AST's rates are then still partly the starting value, and RBCS-F's lowest rate without a floor was 0.053 for a target of 0.16.

## Excluded mechanisms

The mechanisms excluded from the detailed review in Ch3 3.2 are kept as related work.

| Mechanism | Reason excluded | Page reference |
|---|---|---|
| MIFA (Gu et al., 2021) | Fails C1. Every active device takes part in every round. It changes the averaging: the server keeps each device's last update and uses it again while the device is offline. | p. 4; Algorithm 1 lines 5 to 9, p. 5 |
| FedBuff (Nguyen et al., 2022) | Fails C1. It is asynchronous: the server updates the model whenever K updates are in its buffer, and has no control over which clients are in that step. | p. 4, with Algorithm 1 |
| ColRel (Yemini et al., 2024) | Fails C1. All clients train in every round. It changes the way of the updates: neighbors pass them on to the server, which also needs links between the stations. | Model of the links, p. 7; Algorithm 1, p. 9 (pages of the 2022 preprint) |
| FedBalancer (Shin et al., 2022) | Fails C1 on its own. It chooses training samples inside each client and the deadline of the round. Clients are drawn at random or by another method, for which it only offers a score. | Samples, p. 4 to 5; deadline, p. 6; score for other methods, Section 3.2.3, p. 6 |
| Power-of-Choice (Cho et al., 2020) | Fails C3. It takes the clients with the highest local loss out of a random group. It sets no minimum and keeps no record of turns. It could handle absent clients, by drawing the group from those that are available, so C2 is not the reason. | Steps, p. 5; availability, p. 6 and Appendix G.3, p. 21 to 22 |
| FairFedCS (Shi et al., 2023) | Fails C2. It ranks all clients in every round, and nothing in the paper covers a client that is offline or does not return. Its queue would meet C3. | Queue, Eq 3 and 4, p. 3; choice from all clients, Eq 12 and 13, p. 4 |

## Checks added during implementation

Ch3 3.4 asks to add every check made while building. Validation check 4 tests the rows on a mechanism with the simulator's own F3AST, RBCS-F and E3CS (`ambagai validate check4`). Check 3 tests the floor (`ambagai validate check3`).

| Check | Mechanism or option | Result | Supporting run or page |
|---|---|---|---|
| Is the rate updated by selection or by return? | F3AST | By selection, as Eq 3.10 has it. | Eq 5, p. 5 |
| Is the rate updated before or after the averaging? | F3AST | The paper has both. Algorithm 1 updates it first and divides by the new rate. The text writes the updated rate as r(t + 1) and divides by r(t), the old one, as Eq 3.11 does. The code follows Eq 3.11 (`ASSUMPTION`). For a selected station at the starting rate of 0.213 and T = 150 the other order makes the weight 2.4% smaller. | Algorithm 1 lines 5 and 9, against Eq 5 and the text below it, p. 5 |
| Does the paper give averaging weights? | RBCS-F | Not in the text. Fig 1 shows a plain mean. | Stage 4 and Fig 1, p. 3 |
| Whom does the global model stand in for? | E3CS | For every client that is not in the average, not only for those that failed. | Eq 5, p. 6 |
| Does the draw give each client its stated chance? | E3CS | Not exactly. The paper draws without replacement, one after the other. On its own 100 clients those with an average chance of 0.485 were selected in 0.439 of the rounds, and those with 0.102 in 0.117. The minimum holds, the exact chance does not. | Claim, p. 6; way of drawing, p. 9; validation check 4 |
| Does the simulator follow the equations of the papers in every round? | all three | Yes. Rates, queues, chances, choices and averaging weights are the same as those of a second writing of the equations, over 20,000, 3,000 and 2,500 rounds with the papers' settings and 3,000 with this study's. No gap is larger than what rounding gives. | validation check 4 |
| Does it end where its paper says? | F3AST | Yes. In the example with two clients it selects them in 0.373 and 0.505 of the rounds, and the paper has 0.375 and 0.5. | Table I, p. 2; validation check 4 |
| Does every station get its promised share? | RBCS-F | Yes with V = 5: the lowest share is 0.148 for a target of 0.150. With V = 50 the slowest clients are still far behind after 3,000 rounds, as the paper warns (p. 8). | Theorem 4, p. 8; validation check 4 |
| Does the minimum chance hold, and do as many clients succeed? | E3CS | Yes. The lowest share of rounds is 0.0996 for a minimum of 0.100, which is luck of the draw, and 64.6% of the selected clients succeed, where Fig 4 shows about 65%. | Eq 10, p. 7; Fig 4, p. 12; validation check 4 |
| Does the participation floor select every station that is behind? | floor of 0.10 around F3AST | Yes. In 1,500 rounds (S2, K = 10, seeds 0 to 9) no online station behind the floor was left out while there was a place. In 4 to 8 rounds of each run more than 10 stations were behind, which Ch3 3.4.5 allows, and then the ones furthest behind were selected. | Ch3 Eq 3.12; validation check 3 |
| Does the floor also bring every station's updates to its rate? | floor of 0.10 around each | Yes with F3AST and RBCS-F at K = 10. No with E3CS: every station is selected often enough, but some of those selections fall on rounds in which the station is offline. | "Who takes part, and how long a round lasts" above, `scripts/compare_participation.py` |

## Choice for Experiments 2 and 3

**Experiment 2 runs all three mechanisms, each with the participation floor, and the best one goes into Experiment 3.** Yash decided this on December 29, 2026, before either experiment started. The entry in [decisions.md](decisions.md) says what was already known from earlier runs.

- **No mechanism was picked from the tables above.** The review shows that all three meet the criteria, and its small lead for RBCS-F is a judgement on made-up rounds without training. Experiment 2 measures all three under the same conditions.
- **The rule was written down before Experiment 2 started,** on December 30: among the configurations that keep every station at 0.10 or more in every seed, the highest mean balanced accuracy on the validation months wins, whatever mechanism it belongs to. The full rule is in [chapter 11](plan/11-experiments.md#how-the-configuration-is-chosen) of the plan.
- **What the review expects:** E3CS has the hardest time reaching 0.10 for every station, because it also draws stations that are offline. It runs anyway, so that this is measured and not assumed.
- **Where the outcome goes:** `results/exp2_choice.json` and T-exp2, with the best configuration of each mechanism beside the winner.

What the thesis says about these papers and should be corrected is listed in [thesis-additions/mechanism-review.md](thesis-additions/mechanism-review.md).
