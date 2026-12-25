# 06. Availability Simulator and Timing Model (modules `availability`, `timing`)

Source: Ch3 3.3.4, 3.3.5, Table 3.2, 3.4.9, Eq 3.5, 3.15, 3.16.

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
this rule; `true` (a reachable station with d(s) > D sends no update) is only an alternative for Q18.

Notes and `ASSUMPTION`s:

- B is the model's parameter count times 4 bytes, in the same arbitrary unit as bandwidth. Only ratios
  between stations matter (Ch1 1.4), so the medians are reference values (Ch3: "[values to be set]").
- Speeds are fixed for the whole run with no per-round jitter (Yash Dec 20, "Keep it as is"). Report how
  many stations have d(s) > D in every seed (summary field `n_stations_d_gt_D`, plus a column in T-exp1
  and T-exp3). Under the Ch3 rule these stations still return; whether they should miss the round
  instead is open (Q18) and mostly matters in the deadline x0.5 sensitivity run.
- If nobody is selected (mechanism with no checked-in stations), the round duration is D (`timing.empty_round_duration`).
- Server aggregation time is ignored.
- `timing.option: trace` loads per-station (u, b) pairs from a trace file (FLASH, Yang et al., 2024),
  sampled once per run with the timing stream. Not needed for initial results.
- `timing.deadline_rule: predicted` (FedBalancer style) is listed as an option in Ch3 3.4.9 but would act as
  a second mechanism; implement only as a stub that raises `NotImplementedError` until Yash asks for it.

## Logged per run

`avail.npy`, `u.npy`, `b.npy`, `d.npy`, `D`, count of stations with d(s) > D, the tier vector, and the
assigned probability vector.
