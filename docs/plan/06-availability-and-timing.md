# 06. Availability Simulator and Timing Model (modules `availability`, `timing`)

Source: Ch3 3.3.4, 3.3.5, Table 3.2, 3.4.9, Eq 3.5, 3.15, 3.16.

## Who is online, from the records to the matrix

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    SHARE["Share of months without allocation,<br/>per station: availability/tiers.py"]
    TIERS["High 0.878, 16 stations<br/>Medium 0.791, 15 stations<br/>Low 0.469, 16 stations"]
    S0["S0<br/>always online"]
    S1["S1<br/>0.7 for all"]
    S2["S2<br/>by tier"]
    S3["S3<br/>by tier, with<br/>long outages"]
    S4["S4<br/>by tier, low tier<br/>0.1, 0.3, 0.5, 0.7"]
    DRAW["Draw every round and station<br/>before round 1<br/>availability/draw.py"]
    FILE(["availability.npy<br/>150 rounds x 47 stations"])

    SHARE --> TIERS
    TIERS --> S2
    TIERS --> S3
    TIERS --> S4
    S0 --> DRAW
    S1 --> DRAW
    S2 --> DRAW
    S3 --> DRAW
    S4 --> DRAW
    DRAW --> FILE
```

Read it from the top. The numbers are the chance that a station is online in a round (Ch3 3.3.4, Table 3.2). Only S2,
S3 and S4 use the tiers. The scenarios are in `availability/scenarios.py`, and one run uses one of them. The matrix is
drawn before round 1 and does not look at the mechanism, so the baseline and the adapted mechanism meet the same
outages.

## Tiers (`availability/tiers.py`)

1. For each station, compute its zero-allocation share: station-medicine-months in the window with
   allocation exactly 0, divided by all its station-medicine-months in the window.
2. Sort stations from lowest to highest share. The first 16 are the high tier, the next 15 medium, the last 16 low.
3. Assert the Ch3 ranges (high 6.4% to 18.0%, medium 18.2% to 25.4%, low 27.7% to 91.6%) and the pooled
   supplied shares 0.878 / 0.791 / 0.469.
4. `tiers.assignment: random` (sensitivity run) shuffles stations into tiers of the same sizes using the
   seed's availability stream. `ASSUMPTION`: re-drawn for each seed, and identical for both approaches.

Output `results/tables/tiers.csv`: station_id, zero_share, tier, assigned probability under S2.

## Scenarios (Table 3.2)

| Scenario | Probability per station per round | Draws |
|---|---|---|
| S0 Full | 1 for every station | trivial |
| S1 Uniform | 0.7 for every station | independent across stations and rounds |
| S2 Tiered | high 0.878, medium 0.791, low 0.469 | independent across stations and rounds |
| S3 Tiered with outages | long-run averages as S2, two-state Markov chain per station, stickiness 0.9 | first state Bernoulli(tier p), then transitions |
| S4 Sweep | low tier in {0.1, 0.3, 0.5, 0.7}, other tiers as S2 | independent; each low-tier value is its own condition |

Generate the full boolean matrix `avail[T, 47]` before round 1 from the availability stream, so the
baseline and the adapted mechanism see exactly the same availability within a seed. Save it in the run
folder (`availability.npy`) for validation check 2.

## The two states of S3

```mermaid
stateDiagram-v2
    direction LR
    state "Online" as ON
    state "Offline" as OFF
    [*] --> ON: first round, 0.469
    [*] --> OFF: first round, 0.531
    ON --> OFF: goes offline, 0.053
    OFF --> ON: comes back, 0.047
    ON --> ON: stays, 0.947
    OFF --> OFF: stays, 0.953
```

Each arrow is the chance for the next round, here for a station of the low tier. Because coming back is rare, an
outage lasts 1 / 0.047 = 21 rounds on average. In S2 the same station would be back in the next round with a chance of
0.469. The code is `availability/markov.py`, and the formulas behind the numbers follow.

## Markov outages in S3 (Eq 3.5)

```
P(off -> on) = (1 - lambda) * pi
P(on -> off) = (1 - lambda) * (1 - pi)
L            = 1 / [(1 - lambda) * pi]
```

Here lambda is the stickiness (0.9) and pi is the station's long-run availability from its S2 tier.
The chance of coming back online in the next round is (1 - lambda) times pi; the chance of dropping off is
(1 - lambda) times (1 - pi). The expected outage length L is 1 divided by the chance of coming back. For a
low-tier station, L = 1 / (0.1 x 0.469), which is about 21 rounds, as Ch3 3.4.10 states.

Implementation:

```
state[0, s] ~ Bernoulli(pi[s])
for t in 1..T-1:
    if state[t-1, s] == on:  state[t, s] = on  with probability 1 - (1 - lambda) * (1 - pi[s])
    else:                    state[t, s] = on  with probability (1 - lambda) * pi[s]
```

Tests: the long-run share of online rounds converges to pi (within tolerance over many rounds and seeds);
the mean length of offline runs is close to L; lambda = 0 reduces to independent draws.

## From station speeds to the length of a round

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    SPEED["Speed and connection per station,<br/>drawn once per run: timing/draws.py"]
    WORK["Training rows, local epochs<br/>and size of the model"]
    TIME["Time of each station, Eq 3.15<br/>timing/round_time.py"]
    NOISE["Speeds that change every round<br/>timing/round_noise.py"]
    LIMIT["Deadline D, Eq 3.16<br/>1.5 x the time 90% can keep"]
    ROUND{"Are all selected<br/>stations online?"}
    SLOW(["The round lasts as long as the<br/>slowest one, at most D"])
    WAIT(["The round lasts D"])

    SPEED --> TIME
    WORK --> TIME
    NOISE --> TIME
    TIME --> LIMIT
    LIMIT --> ROUND
    ROUND -->|"yes"| SLOW
    ROUND -->|"no"| WAIT

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class NOISE later
```

Read it from the top. The last three boxes happen in every round (Eq 3.20), everything above them once before round 1.
The yellow box, added after the original plan, is off in the main runs and on only in two sensitivity runs ("Noise
between rounds" below).

## Timing model (`timing/`)

Each station receives a time per sample u(s) and an upload bandwidth b(s) once per run (Ch3 3.4.9).

Log-normal option:

```
u(s) = median_u * exp(sigma * Z_u(s)),   Z_u(s) ~ Normal(0, 1)
b(s) = median_b * exp(sigma * Z_b(s)),   Z_b(s) ~ Normal(0, 1)
```

Each value is the median times e raised to sigma times a standard normal draw. With sigma = 0.75, the 5th
and 95th percentiles are median x e^(-0.75 x 1.645) and median x e^(0.75 x 1.645), which are about
e^(2 x 0.75 x 1.645) = e^2.47, or about 12 times apart, matching Ch3. Both values are clipped to those two
percentiles. Draws are independent of tiers and come from the timing stream, so both approaches share them.

Round time of a station (Eq 3.15):

```
d(s) = n(s) * E * u(s) + B / b(s)
```

Training time is the number of training rows times the local epochs times the time per row; upload time
is the model size divided by the bandwidth. A station with n = 200 rows, E = 2, u = 0.01, B = 50 and
b = 10 has d = 200 x 2 x 0.01 + 50 / 10 = 4 + 5 = 9 time units.

Deadline (Eq 3.16):

```
D = deadline_scale * 1.5 * P90[ d(1), d(2), ..., d(47) ]
```

Sort the 47 round times, find the value below which 90 percent of stations finish, and multiply it by 1.5
(and by the sensitivity scale, 0.5 or 1.5, when that variant runs). The deadline is fixed before training
and is the same for both approaches within a seed.

Round duration (`timing/round_time.py`, Ch3 3.5.4, Eq 3.20):

```
RD(t) = min{ D, max over s in S(t) of d(s, t) }
d(s, t) = d(s) if station s can be reached in round t, otherwise D
```

Every selected station that can be reached returns its model update (Ch3 3.4.1: the server waits until
every reachable selected station has returned; Ch3 3.4.4: F3AST's selected stations return within the
round). The round lasts as long as the slowest selected station, capped at D. When any selected station
cannot be reached, the server waits until the deadline. Config `timing.timeout_reachable = false` keeps
this rule. `true` (a late station's update is dropped) is used only in the noise sensitivity runs below.

Notes and `ASSUMPTION`s:

- B is the model's parameter count times 4 bytes, in the same arbitrary unit as bandwidth. Only ratios
  between stations matter (Ch1 1.4), so the medians are reference values (Ch3: "[values to be set]").
- In all main runs speeds are fixed for the whole run with no per-round jitter (Yash Dec 20, "Keep it as is"). Report how
  many stations have d(s) > D in every seed (summary field `n_stations_d_gt_D`, plus a column in T-exp1
  and T-exp3). These stations still return (Ch3 3.4.1; Yash Dec 26, Q18).
- If nobody is selected (mechanism with no checked-in stations), the round duration is D (`timing.empty_round_duration`).
- Server aggregation time is ignored.
- `timing.option: trace` loads per-station (u, b) pairs from a trace file (FLASH, Yang et al., 2024),
  sampled once per run with the timing stream. Not needed for initial results.
- `timing.deadline_rule: predicted` (FedBalancer style) is listed as an option in Ch3 3.4.9 but would act as
  a second mechanism; implement only as a stub that raises `NotImplementedError` until Yash asks for it.

## Noise between rounds (sensitivity runs only)

In real use the same computer and connection are faster on some days than on others. Two extra
sensitivity runs repeat Experiment 3 with station speeds that change every round and late updates dropped
(Yash Dec 26). They are off by default, and the main runs are unchanged. Module `timing/round_noise.py`.

Every station gets its own time per sample and bandwidth in every round:

```
u(s, t) = u(s) * exp(level * Z_u(s, t)),   Z_u(s, t) ~ Normal(0, 1)
b(s, t) = b(s) * exp(level * Z_b(s, t)),   Z_b(s, t) ~ Normal(0, 1)
d(s, t) = n(s) * E * u(s, t) + B / b(s, t)
```

Each value is the station's usual one times a random factor whose middle value is 1. With level 0.2 and a
usual bandwidth of 100, Z = 1 gives 100 x e^0.2 = 122 and Z = -1 gives 100 x e^-0.2 = 82. The round time is
Eq 3.15 with that round's pair: n = 200, E = 2, B = 50 and usual values 0.01 and 10 give 9, and a round with
half the signal gives 200 x 2 x 0.01 + 50 / 5 = 4 + 10 = 14.

- `timing.per_round_jitter` is the level. At 0 nothing is drawn and every output is the same as without
  this option.
- All T rounds and all 47 stations are drawn before training from their own stream (`round_noise`, chapter
  09), so the noise never depends on the mechanism, K, the floor or who is selected, and both approaches meet
  the same slow rounds.
- The deadline D stays the one from the usual times d(s) (Eq 3.16).
- With `timing.timeout_reachable = true` a reachable selected station returns in round t only when
  d(s, t) <= D. A station that is late in one round can return in the next.
- The round duration (Eq 3.20) uses d(s, t). A late station makes the round last D.

`ASSUMPTION` (form and levels; Yash chose both levels on Dec 26, "Yes, use both"): Ch3 gives no noise between
rounds, the stations keep no connection records, and no source gives the values, so the paper states them as
assumptions. The form follows the log-normal speeds of Ch3 3.4.9: always positive, one number to set,
and separate draws for the computer and the connection, because a bad signal does not slow the computer.

| Level | A speed in 9 of 10 rounds, times its usual one | Station rounds that are late | Why this level |
|---|---|---|---|
| 0 (main runs) | exactly 1 | 0.7% | speeds fixed; the few late stations are late in every round |
| 0.2 (low) | 0.72 to 1.39 | 1.4% | an ordinary slow or fast day |
| 0.5 (high) | 0.44 to 2.28 | 5.7% | a day at half or double speed is common |

Both levels stay below the 0.75 spread between stations (Ch3 3.4.9), so a slow station is still usually slow.
The late shares count every station in every round, selected or not, over 300 seeds with an equal split of
training and upload and the default model (`scripts/measure_round_noise.py` prints them). Without noise 29% of those seeds have a station that is late in
every round; with either level none has. The write-up for the thesis, with worked examples and draft text, is
`docs/thesis-additions/noisy-sensitivity-run.md`.

## Logged per run

`availability.npy` (the matrix), `timing.json` (u, b and d per station, D, B and the count of stations with
d(s) > D) and `tiers.json` (the tier and assigned probability per station). With noise on, also every d(s, t) and
how often each station is late. Chapter 12 describes each file.
