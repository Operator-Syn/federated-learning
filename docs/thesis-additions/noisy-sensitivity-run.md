# A sensitivity run with real-world noise

**In short:** the main experiments give every station one speed for the whole run. This extra test repeats
Experiment 3 with speeds that change every round, and leaves out updates that arrive after the deadline. It
checks whether the comparison between the two approaches still points the same way.

**State, January 2, 2027:** the switch and both runs are built (M8, T-EXP-12 in `docs/plan/14-todos.md`) and worked in a small trial. There
are no results yet; they are added here once the full set is done.

**Decided by Yash, Dec 26, 2026:** build it, and use both noise levels, 0.2 and 0.5. The dated entry is in
`docs/decisions.md`.

## Why the run exists

In real use the same computer and the same connection are faster on some days than on others. The main
experiments leave this out. Section 3.4.9 gives each station a computation speed and an upload bandwidth once,
at the start of a run. A reader may ask whether the result depends on that, and this run answers the question.

## Why the main runs stay as they are

- **Section 3.1:** the study is a simulation so that the same model can be trained on the same records while
  only the selection approach or the connectivity condition changes. If other things changed as well, a
  difference could not be traced to the selection approach.
- **Section 3.4.8:** both approaches run in the same simulation environment, so they have to meet the same
  conditions.
- **Section 3.4.9:** both approaches must use the same draws within a seed, and the times only need to be right
  relative to each other.
- **Section 3.5.5:** the two approaches are compared in pairs, seed by seed. The same section already repeats
  Experiment 3 under changed settings, so a changed condition has a place there without touching the main result.

Both approaches still meet the same slow rounds in this run. The noise is drawn for all stations and all rounds
before training starts, so it cannot depend on which stations are selected.

## How the noise works

### Speeds in each round

Every station keeps the usual time per sample and bandwidth it has in the main run. In each round, both are
multiplied by a random factor.

```
u(s, t) = u(s) x exp(level x Zu(s, t))
b(s, t) = b(s) x exp(level x Zb(s, t))
```

- `u(s)` and `b(s)` are the usual time per sample and bandwidth of station s (section 3.4.9).
- `u(s, t)` and `b(s, t)` are its values in round t.
- `Zu` and `Zb` are separate random draws from a normal distribution with mean 0 and standard deviation 1.
- `level` is the size of the noise, 0.2 or 0.5.

In plain arithmetic: draw a number near 0, multiply it by the level, raise e (about 2.718) to that power, and
multiply the usual value by the result. A draw of 0 gives a factor of 1, so the middle round is a usual round.

Example with a usual bandwidth of 100 and level 0.2:

```
draw  1:  100 x e^( 0.2) = 100 x 1.22 = 122   a good day
draw  0:  100 x e^( 0.0) = 100 x 1.00 = 100   a usual day
draw -1:  100 x e^(-0.2) = 100 x 0.82 =  82   a bad day
```

The computer and the connection get separate draws because a bad signal does not slow down the computer.

### Round time

The round time is Equation 3.15 with that round's values in place of the usual ones.

```
d(s, t) = n(s) x E x u(s, t) + B / b(s, t)
```

- `n(s)` is the number of training samples, `E` the number of local epochs and `B` the size of the model.

In plain arithmetic: samples times epochs times time per sample gives the training time. Model size divided by
bandwidth gives the upload time. Add the two.

Example with 200 samples, 2 epochs, 0.01 per sample and a model of size 50:

```
usual round, bandwidth 10:  200 x 2 x 0.01 + 50 / 10 = 4 +  5 =  9
bad signal, bandwidth 5:    200 x 2 x 0.01 + 50 / 5  = 4 + 10 = 14
```

### Which updates count

The deadline D is the one of the main run. It comes from the usual times (Equation 3.16) and stays the same in
every round.

```
the update of station s counts in round t  if  d(s, t) <= D
```

In plain arithmetic: compare the station's time in this round with the deadline. If it is larger, the server
goes on without that update. The station can be selected again, and its next update counts if it is on time.

Example with D = 12: the station above is on time in the usual round (9 is less than 12) and late in the round
with the bad signal (14 is more than 12).

### Round duration

Equation 3.20 stays as it is, with the time of that round for each selected station. A selected station that
cannot be reached counts as D, as in the main runs.

```
RD(t) = min(D, largest d(s, t) among the selected stations)
```

In plain arithmetic: take the slowest selected station. If it is slower than the deadline, the round ends at the
deadline.

Example with D = 12 and selected stations that need 8, 10 and 14: the largest is 14, which is more than 12, so
the round lasts 12 and two of the three updates count.

## The two levels

The size of the noise is an **assumption**. The stations keep no connection records (section 3.1), so there is
nothing to measure it from, and the thesis cites no source for a value. Two levels are used so that the answer does
not rest on one guess.

| Level | Speed in 9 of 10 rounds, times the usual | Station rounds that are late | Seeds with a station that is late in every round | Stations late at least once in a run |
|---|---|---|---|---|
| 0 (main runs) | exactly 1 | 0.7% | 29% | 0.3 |
| 0.2 (low) | 0.72 to 1.39 | 1.4% | 0% | 6.1 |
| 0.5 (high) | 0.44 to 2.28 | 5.7% | 0% | 25.3 |

- **Low, 0.2:** an ordinary slow or fast day. Lateness is still rare, but it moves between stations.
- **High, 0.5:** a round at half or double speed is common. More than half of the 47 stations are late at least
  once.

Without noise, lateness is all or nothing: a station that is slower than the deadline is late in every round. In
the main runs its update still counts, because the server waits for every station it can reach (section 3.4.1).

Both levels are smaller than 0.75, the spread between stations in section 3.4.9. A slow station therefore stays
slow in most rounds, and the noise does not wipe out the differences between stations.

### How the numbers were measured

- The times of 300 seeds were drawn exactly as a run draws them, with 47 stations and 150 rounds. Nothing was
  trained.
- Every station counts in every round, whether or not it would be selected or online.
- The training row counts are the real ones. The model has 7,555 parameters (hidden layers of 64 and 32) and
  E is 2.
- Training and upload take equal time at a typical station (Yash, Dec 26; Q7 in
  `docs/plan/15-assumptions-and-open-questions.md`).

The numbers describe the timing model, not the real health stations. They stay the same when the model and E are
chosen (M4). The bandwidth is set so that a typical station uploads for as long as it trains, so a change in the
training time changes the upload time by the same factor.

```
twice the epochs:  training 382 -> 764,  upload 382 -> 764,  every d(s, t) and D x 2
```

In plain arithmetic: 191 samples x 2 epochs x 1 per sample is 382, and 4 epochs give 764. When every station time
and the deadline double, a time that was over the deadline is still over it, so the shares do not move. A larger
model changes nothing at all, because the bandwidth grows with it. Only the size of the times changes, never how
often a station is late.

The range in the second column is the factor formula with draws of -1.645 and 1.645, because 9 in 10 draws of a
standard normal distribution fall between those two:

```
level 0.2:  e^(-0.2 x 1.645) = 0.72   and   e^(0.2 x 1.645) = 1.39
level 0.5:  e^(-0.5 x 1.645) = 0.44   and   e^(0.5 x 1.645) = 2.28
```

## What the run repeats and what it changes

| Repeated from Experiment 3 | Changed |
|---|---|
| Both approaches, with the K and floor chosen in Experiment 2 | Station speeds vary from round to round |
| All connectivity scenarios, with the same online and offline rounds per seed | Updates later than the deadline are left out |
| The same seeds, records, model, initial weights and training settings | |
| The usual station speeds and the deadline | |
| The measures and the statistical tests | |

Two settings change together because they stand for one situation: speeds vary, and the server does not wait.
Section 3.5.5 says that each parameter is varied independently, so the draft text below names both changes.

A finding counts as robust under the same rule as the other sensitivity runs: the difference between the two
approaches keeps its direction (section 3.5.5).

## Limitations

- **The size and the form of the noise are assumed.** They are not measured at the stations.
- **Each round is drawn on its own.** A real slow connection can last for weeks. Long outages are covered by
  scenario S3, not by this noise.
- **Every station has the same level.** In reality some connections are less steady than others.
- **Two settings change at once.** If the result differs from Experiment 3, this run alone does not show whether
  the changing speeds or the dropped updates caused it.
- **The times stay relative.** As in the main runs, they are not estimates of real training time.

## Draft text for the thesis

**DRAFT. For Yash to reword.** The equation number is left open.

### Section 3.4.9, after the paragraph under Equation 3.16 that explains the fixed deadline

> The speeds and bandwidths stay the same for all rounds of a run in Experiments 1 to 3. Computers and
> connections in actual use are not this steady, so one sensitivity test (section 3.5.5) will let them change
> from round to round. In that test, the time per sample and the bandwidth of each station will be multiplied in
> every round by a random factor, given by Equation [number].

```
f(s, t) = exp(level x Z(s, t))
```

> The factor is e raised to the noise level times a random draw. The draw comes from a normal distribution with
> a mean of 0 and a standard deviation of 1, and the time per sample and the bandwidth will have separate draws.
> A draw of 0 gives a factor of 1, which leaves the station at its usual speed. With a noise level of 0.2, a draw
> of 1 gives a factor of about 1.22, so a bandwidth of 100 becomes 122 in that round. The round time of the
> station will then be computed with Equation 3.15 from the values of that round, and it will be used as d(s, t)
> in Equation 3.20. The deadline will stay the one computed from the start-of-run times. The factors will be drawn
> before training begins, so both approaches will face the same slow rounds within a seed.

### Section 3.5.5, in the sensitivity analysis after the sentence on the round deadline

> A further test will examine whether the findings hold when station speeds are not constant. Experiment 3 will be
> repeated with speeds and bandwidths that change in every round (section 3.4.9), at a low noise level of 0.2 and
> a high noise level of 0.5. In this test, the server will combine only the updates that arrive before the round
> deadline, so a station that is slow in one round is left out of that round and can take part again in a later
> one. These two changes are made together because they describe one situation, a server that does not wait for
> slow stations.

### Table 3.5, a new row for the limitations

| Limitation | How it will be handled |
|---|---|
| Station speeds are fixed within a run, while real computers and connections change from day to day, and no record exists that shows by how much | Experiment 3 repeated with speeds that change every round and late updates left out, at two assumed noise levels, 0.2 and 0.5 (section 3.5.5); results reported as conditional on these levels |

### Sentences already in the thesis that this affects

- Section 3.5, in the paragraph on excluded configurations, and section 3.5.1 say that stations can fail to meet
  the round deadline. In the main runs only a station that cannot be reached misses it (section 3.4.1). A station
  that is reached and still too slow is left out only in this test.
- Section 3.5.4 says that d(s, t) equals d(s) when the station can be reached. In this test it equals the time of
  that round, which the draft for section 3.4.9 says.
- Section 3.5.5 says that each parameter is varied independently. This test changes two together, which the draft
  for that section says.

## Sources

| Claim | Source the thesis already cites for it |
|---|---|
| Slow clients can take many times longer to finish a round | Shin et al. (2022); Yang et al. (2024), in section 3.4.9 |
| Stations differ widely in their computers and connections | Evio & Bonito (2024), in section 3.4.9 |
| The spread between stations is 0.75 | Shin et al. (2022), in section 3.4.9 |
| The speed of one station changes from round to round | **No source.** The thesis cites none for this claim |
| The noise levels 0.2 and 0.5 | **No source.** An assumption by the researchers |
| The form of the noise (a log-normal factor per round) | **No source.** Chosen to match the log-normal speeds in section 3.4.9 |

The draft text gives no citation for the last three, and says that the levels are assumed.

Yang et al. (2024) is in the reviewed Zotero library. The draft text above does not use it.

## How to get the numbers again

From a clean clone, with the dataset folder from the repository owner:

```bash
git clone https://github.com/Operator-Syn/federated-learning.git
cd federated-learning
uv sync --locked --extra dev
mkdir -p data/raw && cp -r /path/to/dataset-folder data/raw/lrd
uv run ambagai data build
uv run python scripts/measure_round_noise.py
```

The last command prints the table under "The two levels" within seconds. It prints totals only, never the figures
of one station. A different model size, given with `--parameters`, prints the same table, because the bandwidth
follows from it. The shares move only when training and upload no longer take equal time, which `--bandwidth` sets.

To do the runs themselves, after Experiments 1 to 3 ([all steps](../run-experiments.md#the-sensitivity-runs)):

```bash
uv run ambagai exp sensitivity_round_noise_low
uv run ambagai exp sensitivity_round_noise_high
```

Each ends with its tables in `results/sensitivity_round_noise_low/tables/` or `results/sensitivity_round_noise_high/tables/`. `T-late` there says how
often selected stations were late, for both approaches in every scenario. Its last column counts all stations, selected or
not, so it is the one to hold against the table under "The two levels".

To see their settings:

```bash
uv run ambagai config show --experiment sensitivity_round_noise_low
uv run ambagai config show --experiment sensitivity_round_noise_high
```

## Where it is in the code

| Part | Place |
|---|---|
| Factors and round times | `src/ambagai/timing/round_noise.py` |
| Which updates are on time | `returning_stations` in `src/ambagai/timing/round_time.py` |
| What a run saves about it | `src/ambagai/timing/round_noise_files.py` |
| Settings | `timing.per_round_jitter` and `timing.timeout_reachable` in `configs/base.yaml` |
| The two runs | `configs/experiments/sensitivity_round_noise_low.yaml` and `sensitivity_round_noise_high.yaml` |
| The experiments and the table T-late | `src/ambagai/experiments/sensitivity.py`, `src/ambagai/reporting/late_table.py` |
| Tests | `tests/test_timing_round_noise.py`, `tests/test_reporting_sensitivity.py` |
| Plan | `docs/plan/06-availability-and-timing.md`, "Noise between rounds" |
