# 07. Client Selection, Participation Floor and Aggregation (module `selection`)

Source: Ch3 3.2, 3.4.1 to 3.4.6, Eq 3.6 to 3.14. No mechanism is locked in (Ch3 3.2, 3.4.3): build all
three behind one interface, with the floor as a wrapper that works with any of them.

## Who picks the stations

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    ALL["All 47 stations"]
    VT["Only the stations that<br/>checked in this round"]
    BLIND["Baseline: K at random<br/>selection/baseline.py"]
    FLOOR["Participation floor first, Eq 3.12<br/>selection/floor.py"]
    RULE["Then the mechanism's own rule<br/>selection/f3ast.py<br/>selection/rbcs_f.py<br/>selection/e3cs.py"]
    CHOSEN["K stations for this round"]
    FEDAVG["FedAvg, Eq 3.6<br/>selection/aggregators.py"]
    OWN["The mechanism's own weights<br/>F3AST: Eq 3.11<br/>RBCS-F: as in Eq 3.6<br/>E3CS: share of all 47 stations"]
    MODEL(["Next global model"])

    ALL --> BLIND
    BLIND --> CHOSEN
    VT --> FLOOR
    FLOOR --> RULE
    RULE --> CHOSEN
    CHOSEN -->|"baseline"| FEDAVG
    CHOSEN -->|"adapted"| OWN
    FEDAVG --> MODEL
    OWN --> MODEL
```

One way is the baseline (M3). The other is the adapted mechanism (M5), with only one of the three in a run. Everything else
in a round is the same for both ways. One difference is left out: after the floor, E3CS's own rule picks from all 47
stations, online or not. How one round of each mechanism goes is drawn for
[F3AST](#f3ast-ribero-et-al-2023-as-adapted-in-ch3-344-and-346) below, and for
[RBCS-F](../mechanism_review.md#specification-of-rbcs-f) and [E3CS](../mechanism_review.md#specification-of-e3cs) in the
mechanism review.

## Common rules for every adapted mechanism (Ch3 3.4.2)

1. Selects exactly the same K per round as the baseline (or all candidates if fewer than K).
2. Keeps a count c(s, t) of rounds in which each station was selected.
3. Runs for a fixed T from a stated starting state.
4. Combines model updates by weighted averaging.
5. With rho = 0 it behaves exactly as the published mechanism (test this).

Round index convention: rounds are numbered t = 1..T. c(s, t) counts selections in rounds 1..t - 1.

## Baseline: availability-blind FedAvg (Ch3 3.2, 3.4.1)

Selection: draw K stations uniformly at random without replacement from all 47, using the baseline
selection stream, ignoring availability and history. `sees_availability = False`.

Aggregation (Eq 3.6):

```
w(t + 1) = sum over s in A(t) of [ n(s) / N(t) ] * w(s, t)
N(t)     = sum over s in A(t) of n(s)
```

A(t) is the set of stations whose model updates arrived. Each returned model is multiplied by its share of
the returned training rows and the results are added: with two stations returning, n(1) = 100 and
n(2) = 300, N = 100 + 300 = 400 and w(t + 1) = (100 / 400) x w(1, t) + (300 / 400) x w(2, t).
If A(t) is empty, w(t + 1) = w(t).

## F3AST (Ribero et al., 2023) as adapted in Ch3 3.4.4 and 3.4.6

`sees_availability = True`: only stations that checked in, V(t) = {s : avail[t, s]}, can be selected.

Data share (Eq 3.7):

```
p(s) = n(s) / sum over all 47 stations j of n(j)
```

Each station's training rows divided by the training rows of all 47 stations; the 47 shares add up to 1.

Selection variance (Eq 3.8), logged for analysis:

```
H(r) = sum over s of p(s)^2 / r(s)
```

Square each station's data share, divide by its participation rate, and add the 47 results.

Selection score (Eq 3.9):

```
S(t) = the K stations in V(t) with the largest p(s)^2 / r(s, t)^2   (all of V(t) if |V(t)| <= K)
```

For each checked-in station compute p times p divided by r times r, sort from highest to lowest, take the
first K.

Rate update (Eq 3.10), applied after aggregation in round t:

```
r(s, t + 1) = (1 - beta) * r(s, t) + beta * 1[s in S(t)]
```

Keep (1 - beta) of the old rate and add beta if the station was selected this round (add 0 otherwise).
Checked against the paper: it counts "selected" too (Eq 5 and line 5 of Algorithm 1, page 5). There every selected
client returns, so the paper does not say what happens to one that fails. Here it still counts as selected, as Ch3
writes.

Aggregation (Eq 3.11):

```
w(t + 1) = w(t) + sum over returned s in S(t) of [ p(s) / r(s, t) ] * ( w(s, t) - w(t) )
```

Take each returned station's change to the model, multiply it by p divided by r (using the rate before
this round's update), and add all of these to the current model.

Starting state and rate step (Eq 3.13, 3.14):

```
r(s, 0) = K / 47        beta = 1 / T
```

Every station starts at K divided by 47 (about 0.213 for K = 10), and the rate step is 1 divided by T
(1 / 150 for T = 150).

Order inside a round: floor and selection use r(s, t); aggregation uses r(s, t); then r is updated.

Log per round: r(s, t) for all 47, H(r), the score of every checked-in station, and the sum of p/r weights
(F3AST weights are not normalized; a large sum is a warning sign worth plotting). There is no weight clipping
(`selection.f3ast.weight_clip: null`), neither in Ch3 nor in the paper. Another value stops the run with a message.

One round of F3AST, with the floor in front of it:

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    rates[("Rates r(s, t)<br/>round 1: K / 47")] --> score["Score of every checked-in station<br/>p x p / (r x r), Eq 3.9"]
    floor["Participation floor, Eq 3.12<br/>stations behind go first"] --> chosen["S(t), K stations"]
    score -->|"highest scores fill<br/>the places left"| chosen
    chosen --> train["Stations train and return"]
    train --> average["Add each change times p / r<br/>Eq 3.11"]
    rates -->|"the same rates"| average
    chosen --> update["Rates move by 1 / T<br/>Eq 3.10, 3.14"]
    update -->|"next round"| rates
    average --> model(["w(t + 1)"])
```

### Where Chapter 3 and the paper differ

The code follows Chapter 3. Pages are those of Ribero et al. in `docs/federated-learning/selection-and-inclusion/pdf/`.

| Point | Paper | Chapter 3 and the code |
|---|---|---|
| Rate that weighs an update | Not the same everywhere: Algorithm 1 moves the rate in line 5 and divides by the moved one in line 9; the text and Eq 5 write the moved rate as r(t + 1) and divide by r(t) (page 5) | r(s, t), the rate before the move (Eq 3.11), like the paper's text |
| Starting rate | any value ("arbitrarily", Algorithm 1, line 1) | K / 47 (Eq 3.13) |
| Rate step | of the order of 1 / T; 0.001 in all experiments, which had 500 or 1,000 rounds (page 17) | exactly 1 / T (Eq 3.14) |
| Selection variance | two forms (Eq 3, page 4): p / r when clients tend to be online together, p x p / r otherwise | p x p / r (Eq 3.8), because the scenarios draw each station on its own |
| Clients per round | up to K(t), which may change | the same K in every round |
| Clients that fail | none: every selected client returns | a failed station counts as selected and has no weight |
| Equal scores | open | station order (`ASSUMPTION`) |

The first point is small. For a selected station with r = 0.2128 and T = 150 the moved rate is
0.2128 x 149 / 150 + 1 / 150 = 0.2181, so its weight would be 2.4% smaller.

### How large a weight can get

The weight p / r grows while a station is not selected. How far is limited by the length of the run: a station that is
never selected keeps 149 / 150 of its rate in every round, and

```
r(s, 150) = (K / 47) x (1 - 1 / T)^(T - 1)
```

With K = 10 and T = 150 that is 0.2128 x 0.369 = 0.0785. Its weight is then 0.2128 / 0.0785 = 2.71 times what it was
in round 1, and never more, however long the station was offline. This holds because the rate step is 1 / T. The event
`f3ast_started` logs the largest weight that is possible in the run.

## Participation floor (Ch3 3.4.5, Eq 3.12), `selection/floor.py`

```
F(t) = { s in V(t) : c(s, t) < rho * t }
```

A checked-in station is a floor station when its selection count so far is less than rho times the round
number. With rho = 0.10 at round t = 40, any checked-in station selected fewer than 0.10 x 40 = 4 times is a
floor station.

Algorithm (wrapper around any mechanism):

```
F(t) = { s in V(t) : c(s, t) < rho * t }          # V(t) for every mechanism, Eq 3.12
F = sort F(t) by c(s, t) ascending (furthest behind first), ties by tie_break
floor_picks = F[:K]
rest = inner.select(t, inner_candidates minus floor_picks, K - len(floor_picks), ...)
# inner_candidates = V(t) for F3AST and RBCS-F, all 47 for E3CS
S(t) = floor_picks + rest
```

Floor stations take up to K places, the mechanism's own rule fills the remaining places, and model updates
are combined with the mechanism's own weights. rho = 0 must give exactly the inner mechanism's selection
(same RNG consumption included).

What a mechanism inside the floor can count on, every round:

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    loop["Round loop<br/>V(t), counts, K"] --> floor["Floor picks the stations<br/>furthest behind, up to K"]
    ties[("Stream floor_ties")] -.->|"order of equal counts"| floor
    floor -->|"the other candidates,<br/>places left (can be 0)"| inner["Mechanism's own rule"]
    own[("Stream mechanism_select")] -.->|"its own draws"| inner
    floor --> all["S(t) = the picks and<br/>the mechanism's choice"]
    inner --> all
    all -->|"all of S(t)"| learn["aggregate, then observe"]
```

- `select` is called exactly once per round, also when the floor has filled every place. k is then 0, the mechanism
  returns an empty list and still works out what it logs about the round.
- `aggregate` and `observe` get all of S(t). A floor pick is weighted and counted like the mechanism's own choice.
- `observe` also gets d(s, t) of every station that answered, because the server sees when an answer
  arrives. It gets no time of a station that did not answer. RBCS-F learns its exchange times this way.
- `reset` gets the median of the 47 station times d(s). It is only a unit: RBCS-F's paper gives its settings in seconds,
  and dividing by the median makes them fit our times. It names no station, and the deadline D is not passed on.
- A mechanism whose weights need not add up to 1 averages with `add_weighted_changes`: w(t) plus every returned station's
  change times its weight. A station that failed or was rejected has neither a model nor a weight there.
- The floor breaks ties with its own stream, `floor_ties`, so it never moves the mechanism's own draws.
- `metrics/floor_audit.py` works F(t) out a second time from who was online and who was selected, without using the
  floor's code or its log. Every run with a floor reports the result as `floor_violations`, and validation check 3 judges
  by it ([11](11-experiments.md#how-check-3-decides)).

Behaviour notes for tests and the write-up:

- At t = 1, rho * t > 0 = c(s, 1) for every station, so every checked-in station is a floor station and the
  floor fills all K places in the first rounds. Log the share of slots filled by the floor per round
  (Ch3 3.5 asks for this proportion).
- Guarantees to test (Ch3 3.4.5): (a) if at most K stations are behind at once, a behind station that
  checks in is selected that round; (b) a station available every round ends at or above rho;
  (c) a station available in fewer than a rho share of rounds cannot reach the floor, and rounds still run.
- Log per round: floor set size, number of floor picks, whether |F(t)| > K, and the deficit max(rho t - c).

## RBCS-F (T. Huang et al., 2021), `selection/rbcs_f.py`

What Ch3 fixes: chooses among available clients in synchronous rounds (`sees_availability = True`); keeps
a virtual queue per client that grows while the client is behind its long-term selection rate; weighs an
estimate of model-exchange time; the floor runs before its queue-based choice; exchange times come from
the timing model d(s).

General virtual-queue form (verify against the paper before use):

```
Z(s, t + 1) = max( Z(s, t) + target_rate(s) - 1[s in S(t)], 0 )
```

Each round the queue grows by the station's target selection rate and drops by 1 when it is selected,
never going below 0, so a station that keeps missing selection builds up a large queue.

The paper confirms this form (Eq 6, p. 4). The selection objective, the trade-off weight, the estimator of the
exchange time with its exploration setting and the averaging weights are in `docs/mechanism_review.md`
("Specification of RBCS-F"), each with its page. The queues and the choice are in `selection/queues.py` and the
estimator in `selection/exchange_time.py`. The target rate is 0.75 x K / 47, and the median station time of a run
counts as 4.6 of the paper's seconds, so that the paper's V keeps its meaning.

## E3CS (T. Huang et al., 2022), `selection/e3cs.py`

What Ch3 fixes: built for volatile clients whose training may fail; sets a minimum selection probability
for every client each round; replaces a failed model update with the current global model when averaging;
the floor acts on actual selection counts alongside the minimum probability.

Aggregation replacement rule:

```
w(t + 1) = sum over all 47 stations of share(s) * v(s, t),   share(s) = n(s) / (sum of n over all 47 stations)
v(s, t) = w(s, t) if s was selected and returned, else w(t)
```

Corrected on Dec 28: this sum ran over the selected stations only, and the paper (Eq 5, p. 6) sums over all
clients. A station that was not selected or failed contributes the current global model, so the same rule reads

```
w(t + 1) = w(t) + sum over the returned stations of share(s) * (w(s, t) - w(t))
```

With 10 of 47 equally large stations returning, the shares add up to 10 / 47 = 0.21. E3CS therefore moves the
model about a fifth as far per round as the baseline, whatever stations it selects.

A station whose update the round loop rejected (a NaN or infinite value, chapter 09) is handled like one that
failed: `aggregate` gets it neither in `updates` nor in `returned`. It must not appear in the `weights` that
`state_for_log` reports, because the loop stops when a rejected station has an averaging weight. So report
weights only for the stations in `returned`, and count the share of the failed ones as weight on w(t).

The update of the chances (exponential weights), the minimum chance, the learning rate and how K stations are drawn
are in `docs/mechanism_review.md` ("Specification of E3CS"), each with its page, and in `selection/chances.py`.

Floor under E3CS (Ch3 3.4.5, Eq 3.12, fixed Dec 25): E3CS, as published, does not see availability, so
its own rule still draws from all 47 stations (`e3cs.sees_availability = False`). The floor does not
change with the mechanism: it always takes its floor stations from the checked-in set V(t)
(`selection.floor.candidates = checked_in`). So the wrapper receives V(t) even when the inner mechanism
does not, picks the behind stations that checked in, and E3CS fills the remaining places from all 47.
`candidates = all` stays only as an alternative for Q5.

A floor pick has a chance of 1 and keeps its E3CS weight. The published rule runs on the places and stations that
are left, with a minimum chance of 0.5 x places left / stations left. With 7 places and 44 stations left that is
0.5 x 7 / 44 = 0.080. The paper has no floor, so this rule is an `ASSUMPTION` (`docs/mechanism_review.md`).

## What every mechanism saves

A run that was stopped goes on from a saved point (chapter 09), and a mechanism that learns has to go on with what it
had learned. `state_to_save` returns everything that `select`, `aggregate` or `observe` of a later round reads and that
`reset` does not set: F3AST's rates, RBCS-F's queues and bandit estimates, E3CS's weights. `restore` gets the same
arrays back after `reset`. The baseline learns nothing and returns an empty dict. The floor passes both on to the
mechanism inside it. The selection counts and the random stream are not part of it, because the round loop saves them.

`tests/test_engine_run_points.py` stops and continues a run of every mechanism in the registry and compares it with one
that was never stopped. It skips a mechanism that is not built, so a new one is tested from its first day.

## Registry and config

```yaml
selection:
  mechanism: f3ast            # baseline_fedavg | f3ast | rbcs_f | e3cs
  floor: {rho: 0.10, tie_break: random, candidates: checked_in}   # checked_in for every mechanism (Eq 3.12)
  f3ast: {beta: auto, r0: auto, weight_clip: null}   # auto = 1/T and K/47
  rbcs_f:
    target_rate: null         # null = 0.75 x K / 47
    tradeoff: 5.0             # V
    bandit: {ridge: 1.0, exploration: 0.1, seconds_per_median: 4.6}
  e3cs: {min_prob: null, lr: 0.5, sees_availability: false}   # min_prob null = 0.5 x K / 47
```

The baseline never gets a floor (`rho` is ignored when `mechanism = baseline_fedavg`; assert this).

## Tests (minimum)

- Baseline: K distinct stations; uniform over many draws (chi-square); ignores availability.
- FedAvg: weights sum to 1; one returned station gives its model unchanged; empty A(t) carries over.
- F3AST: rates start at K/47; Eq 3.10 on a hand example; selection equals top-K score on a hand example;
  Eq 3.11 on a hand example; selects only from V(t).
- Floor: rho = 0 equals the inner mechanism; guarantees (a), (b), (c) above on synthetic availability;
  regression against `reference/data-check-scripts/floor_sim.py`, the simulation behind Ch3. The test runs that script's
  own function on made-up stations and compares selections, rates and the floor's share. The same comparison on the
  real shares and tiers (`tests/test_selection_floor_real.py`) needs the prepared data and is skipped without it.
- Every selector returns min(K, |candidates|) stations, no duplicates, deterministic for a fixed stream.
