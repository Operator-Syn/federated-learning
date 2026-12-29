# Mechanism Review

This file is the Objective 1 record for the mechanism review in Ch3 3.2. It checks three selection mechanisms against the five criteria, says why six others are left out, and collects what the checks during implementation add (Ch3 3.4). It answers the first research question together with the choice at the end, which is Yash's.

**In short:** all three mechanisms can meet all five criteria, so the criteria alone do not decide. With the participation floor, which this study adds to any of them, RBCS-F and F3AST bring every station to a rate of 0.10. RBCS-F has a small lead at K = 10: the stations that are rarely online take part more often, and rounds are about 40% shorter. Against it, it prefers fast stations, so over all stations F3AST spreads the turns more evenly. F3AST also leaves less to choose. This is a judgement for Yash and not a clear result. E3CS fits least, because it draws stations without knowing who is online.

Page numbers are those printed on the pages of the PDFs in `docs/federated-learning/`. All nine papers have highlights and a review note from the group in the Zotero library "Thesis_BJY".

## From nine mechanisms to one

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
    CHOICE(["Choice for Experiments<br/>2 and 3, by Yash (CP5)"])

    NINE --> WHO
    WHO -->|"no"| OUT1
    WHO -->|"yes"| KEEP
    KEEP -->|"no"| OUT2
    KEEP -->|"yes"| THREE
    THREE --> CHECK
    CHECK --> CHOICE

    classDef planned stroke-dasharray:5 4
    class CHECK,CHOICE planned
```

Dashed boxes are still to come. The first question is criterion 1. The second is criteria 2 and 3.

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

## Who takes part, and how long a round lasts

The criteria come from the papers. This part adds what the rules do with the stations of this study: the real numbers of training rows and tiers, the study's own availability and times, scenario S2, 150 rounds, seeds 0 to 9. Nothing was trained and no score was looked at.

**With a floor of 0.10**, which is how the study would use either of them:

| K = 10 | RBCS-F | F3AST | Better in this study |
|---|---|---|---|
| Stations below a rate of 0.10 | 0 | 0 | the same |
| Lowest rate of a station | 0.100 | 0.100 | the same |
| Low tier, rarely online | 0.21 | 0.12 | RBCS-F |
| High and medium tier | 0.22 and 0.22 | 0.29 and 0.23 | |
| The 12 fastest and the 12 slowest stations | 0.34 and 0.14 | 0.19 and 0.24 | F3AST |
| The 12 stations with the most and with the fewest rows | 0.22 and 0.22 | 0.30 and 0.11 | RBCS-F |
| Evenness over all 47 stations (Jain's index, 1 is even) | 0.85 | 0.90 | F3AST |
| Round time, as a part of the deadline | 0.47 | 0.76 | RBCS-F |

A rate is the share of rounds in which a station was selected and returned. All numbers are averages over the ten seeds, only the lowest rate is the lowest of all ten.

Evenness is worked out from the 47 rates:

```
Jain's index = (sum of the rates)^2 / (47 x sum of the squared rates)
```

Add the rates and multiply the total by itself. Then divide by 47 times the sum of each rate multiplied by itself. If all rates are the same the result is 1.

**With K = 5** the two are closer. Rounds take 0.60 of the deadline with RBCS-F and 0.65 with F3AST, the evenness is 0.97 and 0.99, and the low tier has 0.11 and 0.10. The floor then fills most places, so the method matters less.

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

F3AST and the floor are the simulator's own here. RBCS-F and E3CS are small versions with the settings of this study. The numbers are to be repeated with the finished ones when validation check 4 is added, together with the script that gives them and E3CS with the floor.

## Which one fits best

RBCS-F has a small lead at K = 10. It is a judgement for Yash and not a clear result, because each of the two is better on something that the study measures.

| | RBCS-F | F3AST |
|---|---|---|
| Lowest rate, with the floor | 0.100 | 0.100 |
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
- **E3CS** is third. Without a floor it leaves 15 stations below 0.10. It spends places on stations that are offline and moves the model slowly.

What this does not show:

- **Which one predicts better.** No run was compared for it.
- **An unbiased choice of a winner.** The tables use the study's own scenario, so choosing by them leans toward what Experiment 3 will measure. They use no test months and no scores. The choice and its reason should be written down before Experiments 2 and 3 are run.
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

Ch3 3.4 asks to add every check made while building. Rows without a supporting test yet are repeated in validation check 4.

| Check | Mechanism or option | Result | Supporting run or page |
|---|---|---|---|
| Is the rate updated by selection or by return? | F3AST | By selection, as Eq 3.10 has it. | Eq 5, p. 5 |
| Is the rate updated before or after the averaging? | F3AST | The paper has both. Algorithm 1 updates it first and divides by the new rate. The text writes the updated rate as r(t + 1) and divides by r(t), the old one, as Eq 3.11 does. The code follows Eq 3.11 (`ASSUMPTION`). For a selected station at the starting rate of 0.213 and T = 150 the other order makes the weight 2.4% smaller. | Algorithm 1 lines 5 and 9, against Eq 5 and the text below it, p. 5 |
| Does the paper give averaging weights? | RBCS-F | Not in the text. Fig 1 shows a plain mean. | Stage 4 and Fig 1, p. 3 |
| Whom does the global model stand in for? | E3CS | For every client that is not in the average, not only for those that failed. | Eq 5, p. 6 |
| Does the draw give each client its stated chance? | E3CS | Not exactly. The paper draws without replacement, one after the other. Two trials with 47 clients, K = 10 and a minimum of 0.10: with 3 clients of weight 1000 and 44 of weight 1, the three have a chance of 1 and were drawn in 71.4% of the rounds. With 12 clients of weight 1000 and 35 of weight 1, the 35 have a chance of 0.10 and were drawn in 11.7%. Other weights give other numbers. The minimum holds, the exact chance does not. | Claim, p. 6; way of drawing, p. 9; the trial is to be repeated in check 4 |

## Choice for Experiments 2 and 3

Placeholder for Yash's decision at M5 (CP5): which mechanism is adapted for Experiments 2 and 3, or whether Experiment 2 runs for all three. The choice is recorded here and in [decisions.md](decisions.md) when made. No choice has been made yet.

What the thesis says about these papers and should be corrected is listed in [thesis-additions/mechanism-review.md](thesis-additions/mechanism-review.md).
