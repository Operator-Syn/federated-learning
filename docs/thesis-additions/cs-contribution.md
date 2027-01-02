# The computer science contribution

**In short:** we take an existing method that chooses which stations train, add one rule to it that we call the participation floor,
and test on the records of 47 real health stations when including the weak stations helps and what it costs. The floor is our own
rule. The idea of a minimum share is not: two of the papers we build on have one.

**State, January 2, 2027:** the floor, the checks and all three experiments are built. There are no results yet. They come with the
official full runs, which Yash makes after all milestones are done. The thesis text stays as it is.

## What the contribution is

Said to a panel, in the order of Chapter 1:

> We adapt an existing client selection method for federated learning to stations that are often offline, and we test on real
> medicine records when that gives every station its turn, and at what price in accuracy and time. To give a station that falls
> behind its turn within a limited number of rounds, we put a participation floor in front of the method. It works with three
> different methods, and each keeps its own rule for the places that are left.

The first sentence is the claim of section 1.5, that the study "will contribute to computer science by adapting and empirically
evaluating an existing inclusion-aware client selection mechanism". Section 1.4 adds that it does not introduce a new federated
learning algorithm. The floor supports that claim and does not have to stand alone.

| Part | What it is | Why the others need it |
|---|---|---|
| The adapted method, with the floor | A rule on how often each station was really selected (section 3.4.5), in front of F3AST, RBCS-F or E3CS | It is the one setting for inclusion that works the same way in all three methods, so it can be turned up and down and measured |
| The way of testing | Dropouts that follow the gaps in the stations' own medicine records, because there are no records of their connection (section 1.4), full availability to compare with, and both approaches facing the same dropouts and station speeds (sections 3.3.4 and 3.5) | Without it a difference could come from luck |
| The evidence | Participation, accuracy and time, measured for 47 real stations (sections 3.5.1 to 3.5.4) | It is what the other two are for |

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart LR
    PAPERS["Published methods<br/>F3AST, RBCS-F, E3CS"]
    FLOOR["Our floor in front<br/>selection/floor.py"]
    ADAPTED["The adapted method"]
    BASE["The baseline<br/>selection/baseline.py"]
    SAME["Same dropouts and speeds<br/>availability/ and timing/"]
    COMPARE["Compared seed by seed<br/>stats/compare.py"]
    ANSWER(["When does inclusion help,<br/>and what does it cost?"])

    PAPERS --> ADAPTED
    FLOOR --> ADAPTED
    ADAPTED --> SAME
    BASE --> SAME
    SAME --> COMPARE
    COMPARE --> ANSWER
```

Read it from left to right. Only the box of the floor is a new rule. The methods are published, and the answer at the end is the
contribution that Chapter 1 promises.

## How the floor works

In every round, the stations that are online and have been selected too few times so far get their places first. The method chooses for
the places that are left.

```
F(t) = { s in V(t) : c(s, t) < rho x t }
```

This is Eq 3.12. In plain arithmetic: multiply the floor by the number of the round. That is how often a station should have been
selected by now. A station that is online and has fewer selections is behind.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    START(["Round 40, floor 10%, 10 places"])
    DUE["Turns due by now:<br/>0.10 x 40 = 4"]
    WHO{"Online, and selected<br/>fewer than 4 times?"}
    FIRST["Gets a place first,<br/>fewest turns before the others<br/>selection/floor.py"]
    REST["The method fills the places left<br/>with its own rule"]
    TRAIN["10 stations are selected"]
    COUNT["Every selected station:<br/>count + 1"]

    START --> DUE
    DUE --> WHO
    WHO -->|"yes"| FIRST
    WHO -->|"no"| REST
    FIRST --> TRAIN
    REST --> TRAIN
    TRAIN --> COUNT
    COUNT -->|"round 41"| DUE
```

Example with made-up numbers: the floor is 10%, 10 stations are selected per round, and a station has been selected 2 times before
round 40. Two other stations are behind as well.

| Round | Turns due | Turns so far | Behind? | If it is online |
|---|---|---|---|---|
| 40 | 0.10 x 40 = 4.0 | 2 | yes, 2 is less than 4.0 | gets a place first |
| 41 | 0.10 x 41 = 4.1 | 3 | yes | gets a place first |
| 42 | 0.10 x 42 = 4.2 | 4 | yes | gets a place first |
| 43 | 0.10 x 43 = 4.3 | 5 | no | competes like everyone else |

In round 40 the three stations that are behind take 3 places, and the method chooses 10 - 3 = 7 stations by its own rule. If our
station were offline in round 41, it would stay behind and get its place in the next round in which it is online. Its priority ends
as soon as it has caught up. With a floor of 0 nobody is ever behind, and the method works by its own rule alone.

## What is ours and what is published

Each of the three papers protects weak clients in its own way. Page numbers are those printed on the PDFs in
`docs/federated-learning/`.

| | What it sets | What it promises | When it holds | Page |
|---|---|---|---|---|
| F3AST (Ribero et al., 2023) | A participation rate that it learns for each client, the one that lowers the variance of the model | No client a minimum. The authors say that minimum sampling requirements on groups of clients could be added, and leave it at that | In the long run | Eq 5 and Theorem III.3, p. 5; possible requirements, p. 7 |
| RBCS-F (T. Huang et al., 2021) | A queue for each client, which grows while the client waits | A minimum share of rounds, as a "soft" rule that allows short-term violation | On average over endless training. The authors say that a finite run can lose some fairness | Eq 2 and 6, p. 4; Theorem 4 and section 5.2.2, p. 8 |
| E3CS (T. Huang et al., 2022) | A minimum chance of being selected, the fairness quota | A chance, and not a number of turns | In every round | Eq 10, p. 7 |
| **Our floor** (section 3.4.5) | A minimum share of rounds, compared with the turns a station really had | A place in the next round in which the station is online, as long as no more than K stations are behind | In every such round, also in a short run | Eq 3.12 |

A chance is not a turn. With 10 places the minimum chance of E3CS is 0.106 in our setup:

```
expected turns = 0.106 x 150 = 16
```

In plain arithmetic: a chance of about 1 in 10 in each of 150 rounds gives about 16 turns on average. Luck decides the rest. If the
draws are independent, about one in three stations with just this chance gets fewer than 15 turns, which is less than 10% of the
rounds.

### What we may claim

- **Not new:** giving every client a minimum. RBCS-F and E3CS both have one, and section 2.5 says that their minimums "correspond to
  what the present study calls a participation floor". The sizes of our floors also follow these two papers (section 3.4.10).
- **Not new either:** looking at past turns. The queue of RBCS-F does that, and so does the queue of FairFedCS (Shi et al., 2023,
  Eq 3 to 5, p. 3), whose promise is for the long run too.
- **Ours:** the way the minimum is kept. Among the mechanisms reviewed in this study, none sets places aside for the available clients
  whose count of real selections is too low before its own rule starts. We do that, with the same rule in front of three
  different methods.

"Among the mechanisms reviewed in this study" belongs to the claim. The review compared nine mechanisms
([mechanism_review.md](../mechanism_review.md)), and it cannot show that nobody else has done it.

## The overlap with RBCS-F

RBCS-F comes closest to the floor, and it is better to say so before a panelist does.

**What they share.** Both remember who has been waiting, both move those stations to the front, and both are set by a minimum share of
rounds.

**Where they differ.**

| | The queue of RBCS-F | Our floor |
|---|---|---|
| What waiting does | It adds to a score, which is weighed against the time of the round | It gives a place, whatever the station's speed |
| A slow station that is behind | Can be passed over until its queue is long enough | Is selected when it is next online, if no more than K are behind |
| The promise | For the average over endless training | For every round of the run in which no more than K are behind |
| What it remembers | The queue never goes below 0, so turns beyond the minimum are forgotten | All turns since round 1 |
| Where it works | Inside RBCS-F | In front of F3AST, RBCS-F and E3CS |

The first two rows are the main difference. RBCS-F selects the group with the smallest result of this (Eq 21, p. 7):

```
V x (longest time in the group) - (sum of the queues in the group)
```

In plain arithmetic, with V = 5 and two places: station A has a queue of 3 and needs 1 second, B has 2 and needs 1 second, and C
has waited longest with 9 but needs 4 seconds. A and B give 5 x 1 - (3 + 2) = 0. A and C give 5 x 4 - (3 + 9) = 8. The smaller result
wins, so C is passed over although it waited longest. It is selected once its queue is above 17. At our target rate of 0.16 per round
a queue needs 17 / 0.16 = 106 rounds for that, if the other two stay as they are. That is most of a run of 150 rounds.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    WAIT["A station has waited too long<br/>and is online again"]
    QUEUE["RBCS-F alone: its queue is long<br/>selection/queues.py"]
    WEIGH{"Is the queue worth<br/>the longer round?"}
    LATER["Waits, the queue grows"]
    BEHIND["With the floor: its count is low<br/>selection/floor.py"]
    ROOM{"At most K behind?"}
    PLACE(["Gets a place"])
    FURTHEST["Only the K furthest<br/>behind get one"]

    WAIT --> QUEUE
    WAIT --> BEHIND
    QUEUE --> WEIGH
    WEIGH -->|"yes"| PLACE
    WEIGH -->|"no"| LATER
    BEHIND --> ROOM
    ROOM -->|"yes"| PLACE
    ROOM -->|"no"| FURTHEST
```

**What the floor adds to RBCS-F.** It catches the stations that the queue leaves waiting, and RBCS-F can still look at speed for all other
places. How much that is depends on K:

| Lowest share of rounds of any station | Without a floor | With a floor of 0.10 |
|---|---|---|
| RBCS-F, K = 10 | 0.100 | 0.107 |
| RBCS-F, K = 5 | 0.020 | 0.100 |

**TRIAL, NOT A RESULT.** This is the small version of Experiment 2: scenario S2 with seeds 0 and 1 only. How to read it:

- **K = 10:** in these two seeds RBCS-F needed no help. Over ten seeds it sometimes does. The simulation of the selection alone in
  [mechanism_review.md](../mechanism_review.md#who-takes-part-and-how-long-a-round-lasts) has a lowest share of 0.053 without a floor
  and 0.100 with one.
- **K = 5:** the same simulation with ten seeds has 0.013 without a floor and 0.093 with one. So the floor helps a lot and is still
  missed now and then, by 0.4 stations per seed. It needs 4.7 of the 5 places, which leaves almost no room to catch up.
- **Not a fair race at K = 5:** RBCS-F aims at 0.75 x 5 / 47 = 0.08 there and not at 0.10. It misses its own 0.08 as well.

**What a strict panelist can still say.** Two settings of RBCS-F decide how long a station can wait, its target rate and V. The paper itself says that a smaller
V is fairer, and that rounds get shorter as V grows (p. 12). With other settings RBCS-F comes very close to the floor without our help:

| Setting | K | Lowest share of any station | Seeds with a station below 0.10 | Length of a round, as a part of the deadline |
|---|---|---|---|---|
| V = 5, as we use it, no floor | 10 | 0.027 | 18 of 40 | 0.43 |
| V = 5 with a floor of 0.10 | 10 | 0.100 | 0 of 40 | 0.48 |
| V = 2, no floor | 10 | 0.080 | 2 of 40 | 0.47 |
| V = 0 and target rate 0.10, no floor | 10 | 0.153 | 0 of 40 | 0.72 |
| V = 5, as we use it, no floor | 5 | 0.007 | 40 of 40 | 0.33 |
| V = 5 with a floor of 0.10 | 5 | 0.093 | 16 of 40 | 0.60 |
| V = 2 and target rate 0.10, no floor | 5 | 0.033 | 40 of 40 | 0.41 |
| V = 0 and target rate 0.10, no floor | 5 | 0.093 | 4 of 40 | 0.64 |

**SIMULATION, NOT A RESULT.** Only the selection was played, with nothing trained and no score looked at: scenario S2, 150 rounds, seeds 0
to 39, with the training rows, tiers and station times of the study. How to read it:

- **K = 10:** V = 2 alone is nearly as good as the floor, and its rounds are about equally long. With V = 0 no station stayed below, but
  rounds took about half as long again.
- **K = 5:** V = 0 with a target of 0.10 left a station behind in fewer seeds than the floor did, with slightly longer rounds.

So the floor is not the only way to give every station a minimum when the method is RBCS-F. What it adds is this:

1. **One number that is the minimum itself.** V says how much a second is worth, so the right V has to be found by trying. V = 2
   nearly did it at K = 10 and was far from enough at K = 5.
2. **A minimum for a method that has none.** F3AST has no setting for it. The same floor works there.

Experiments 2 and 3 do not compare these settings, because each method keeps the ones that follow from its paper. After
`ambagai data build` these commands print the lowest share and the length of a round again. The seeds with a station below 0.10 were
counted from the same runs:

```bash
uv run python scripts/compare_participation.py --k 5 10 --seeds 40
uv run python scripts/compare_participation.py --k 10 --seeds 40 --set selection.rbcs_f.tradeoff=2
uv run python scripts/compare_participation.py --k 5 --seeds 40 --set selection.rbcs_f.tradeoff=2 --set selection.rbcs_f.target_rate=0.10
uv run python scripts/compare_participation.py --k 5 10 --seeds 40 --set selection.rbcs_f.tradeoff=0 --set selection.rbcs_f.target_rate=0.10
```

## What the floor guarantees, and what it cannot do

It gives three guarantees (section 3.4.5):

1. When no more than K online stations are behind, every one of them is selected in that round.
2. A station that is online in every round ends the run at or above the floor, unless too many were behind at once near the end.
3. A station that is online too rarely misses the floor, and the run goes on without stopping.

It cannot do the following:

| Limit | What happens |
|---|---|
| A station is offline | Nobody can select it. A station that is online in fewer than 10% of the rounds cannot reach a floor of 10%, and one that is offline at the end may have no time left to catch up |
| More than K stations are behind at once | The K furthest behind get the places and the others wait, so the first guarantee does not apply in that round. It happens in the first rounds of every run, because at the start all 47 are behind. When the floor needs nearly all places it happens in most rounds: in the trial in 79 to 100 of 150 rounds with K = 5 and a floor of 0.10, and in about 70 with K = 10 and a floor of 0.20 under F3AST and RBCS-F. With K = 10 and a floor of 0.10 it was 4 to 6 |
| The floor is too high for the number of places | 47 stations at 10% need 47 x 0.10 = 4.7 places in every round. K = 5 is just enough. At 20% it is 9.4, so K = 5 is too few. Section 3.5 leaves out every floor above K / 47 |
| E3CS selects offline stations | The floor counts selections, and E3CS also draws stations that are offline. Such a turn counts although no update comes back. So with E3CS a station can reach the floor and still be heard in fewer rounds |
| Many early turns | The floor counts from round 1. A station with 5 turns in the first 5 rounds is not behind again until round 51, even if it gets none in between |
| E3CS gives chances for fewer places | The floor takes its places first, so the minimum chance of E3CS is worked out again from what is left: 0.5 x places left / stations left ([mechanism_review.md](../mechanism_review.md#specification-of-e3cs)) |
| The proofs of the papers | They are for the published rules. We do not claim that they still hold with a floor above 0 |
| Accuracy | The floor promises turns, not better predictions. Whether those follow is what Experiments 2 and 3 measure |

## Where to see it

| What | Where |
|---|---|
| The rule in code, one wrapper around any of the three methods | `src/ambagai/selection/floor.py`, explained in [chapter 07](../plan/07-selection-and-aggregation.md#participation-floor-ch3-345-eq-312-selectionfloorpy) |
| Tests of the three guarantees, and that a floor of 0 changes nothing | `tests/test_selection_floor.py`, `tests/test_selection_huang_floor.py` |
| The count worked out a second time, without the floor's own code | `src/ambagai/metrics/floor_audit.py`, reported in every run with a floor as `floor_violations` |
| Validation check 3, which also has to reject wrong floors | `ambagai validate check3`, explained in [chapter 11](../plan/11-experiments.md#how-check-3-decides) |
| The floor turned up from 0 to 0.20 for all three methods | Experiment 2: T-exp2, T-exp2-best and the heat maps F-4 |
| The adapted method against the baseline | Experiment 3: T-exp3-verdict, T-exp3 and the figures F-2, F-5 and F-6 |
| Does it hold when an assumption changes | The sensitivity runs: T-sens |
| The dropouts and how they are checked | [Chapter 06](../plan/06-availability-and-timing.md#who-is-online-from-the-records-to-the-matrix) and validation check 2 |

## What the evidence says so far

**TRIAL, NOT A RESULT.** Two seeds of ten, scenario S2, K = 10, made on January 1, 2027. The number is the lowest share of rounds of any
station in any of the two seeds, counted by the updates that arrived.

| Method | No floor | Floor of 0.10 | Floor of 0.20 |
|---|---|---|---|
| F3AST | 0.000 | 0.100 | 0.200 |
| RBCS-F | 0.100 | 0.107 | 0.193 |
| E3CS | 0.020 | 0.040 | 0.113 |

The floor did the most for F3AST, where a station was never heard without it. For RBCS-F a floor of 0.10 changed little at this K, because
the lowest share was there already. A floor of 0.20 nearly doubled it, and the lowest station ended a single turn short (29 of 150
rounds, and 30 were due). With E3CS some stations stayed far below the
floor, because it also selects stations that are offline. The accuracy on the validation months did not clearly rise with the floor
at K = 10, and with two seeds it cannot be said whether it fell. So the thesis should not promise that inclusion
raises accuracy.

The same trial can be made with the command in
[run-experiments.md](../run-experiments.md), with `exp.seeds=[0,1]`.

### Results of the full runs

> **To be filled in.** Waits for the official full runs of Experiments 1, 2 and 3 with ten seeds. Take the numbers from T-exp2,
> T-exp3-verdict and T-exp3, and then replace the trial numbers on this page.

| Question | Table | Answer |
|---|---|---|
| Which floors keep every station at 0.10 or more? | T-exp2 | not run yet |
| Does the adapted method give more participation than the baseline, without losing accuracy? | T-exp3-verdict | not run yet |
| What does it cost in time? | T-exp3 | not run yet |

## Questions a panel may ask

**Isn't your floor just the queue of RBCS-F?**
Our contribution is adapting three methods to stations that are often offline and testing them on real records, and it does not rest on the
floor alone. The two do overlap: both bring stations that waited to the front, and with a smaller V RBCS-F comes close to the floor by
itself. The queue is weighed against speed, and its promise is for endless training. The floor is set directly as the minimum we want,
it gives the place when the station is next online as long as no more than K are behind, and it also works in front of F3AST, which has
no minimum at all.

**Does it work with any selection method?**
We tested three, so we say three. The floor runs before the method and passes on the places that are left, so it needs nothing from
inside the method. Another method that can choose from a given list of stations should fit, but we have not tried one. How much it
helps also differs between the three.

**If accuracy does not go up, what is the contribution?**
The question of the thesis is when inclusion can be had and what it costs. "Every station takes part and accuracy stays about the
same" would be an answer, and so would "it costs this much". Which one it is, the full runs will show.

## Draft text

**DRAFT. For Yash to reword, and only if it is wanted. Nothing in the thesis has to change for it.**

For the discussion, or for an answer in the defense:

> This study contributes to computer science by adapting an existing client selection mechanism to health stations with intermittent
> connectivity and by testing it on their own medicine records. A participation floor was added in front of the mechanism. In each
> round it counts how often every station has been selected and gives the first places to available stations that are below their
> minimum share. The idea of a minimum is shared with RBCS-F, which guarantees a long-term selection rate (T. Huang et al., 2021),
> and with E3CS, which sets a minimum selection probability (T. Huang et al., 2022). The floor differs in how the minimum is kept.
> It acts on actual selections, its value is the minimum share itself, and it was used with three mechanisms, which fill the remaining
> places by their own rules. RBCS-F can come close to the same minimum when it gives less weight to the length of a round. Among
> the mechanisms reviewed in this study, none gives places first to clients whose count of selections is too low.
>
> The floor has limits. It cannot select a station that is offline, and when more than K stations are behind at the same time, some
> of them have to wait. It also counts selections and not received updates, which matters for a mechanism that selects stations
> without knowing whether they are available. [Results of Experiments 2 and 3: how participation, balanced accuracy and training
> time changed.]

## Sources

Only papers that the thesis already cites and that are reviewed in the group's Zotero library, with highlights and a note.

| Claim | Source |
|---|---|
| F3AST learns long-term rates and sets no minimum | Ribero et al. (2023), p. 5 and 7 |
| RBCS-F: the minimum rate, the queue, the soft promise, the choice against time, finite runs | T. Huang et al. (2021), p. 4, 7 and 8 |
| RBCS-F: a smaller V is fairer, and rounds get shorter as V grows | T. Huang et al. (2021), p. 12 |
| E3CS: the minimum chance | T. Huang et al. (2022), p. 7 |
| FairFedCS: a queue with a long-term promise | Shi et al. (2023), p. 3 |
| The floor itself, and its limits | **No source.** It is this study's own rule (section 3.4.5) |
| The simulation of RBCS-F with other settings | This study's own, with `scripts/compare_participation.py`. Not a source for the thesis |
| The trial numbers | The small version of Experiment 2 ([decisions.md](../decisions.md#2027-01-01-evidence-for-checkpoint-cp6-m6-issue-115)). Not a source for the thesis |
