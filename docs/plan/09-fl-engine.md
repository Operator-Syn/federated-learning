# 09. Federated Engine, Seeds and Determinism (module `engine`)

Source: Ch3 3.4.1, 3.4.8, 3.5, 3.5.5.

## Software options (Ch3 3.4.8)

Ch3 lists six options: Flower, Fed-BioMed, SubstraFL, OpenFL, NVIDIA FLARE, and a custom Python plus
PyTorch implementation. Criteria: open source, works with Python ML libraries, custom client selection and
aggregation, 47 simulated clients on one machine with availability and round times set by the simulator.

Plan (`ASSUMPTION`, keeps the choice open):

1. `engine/native.py`: the reference engine, plain PyTorch, sequential client training in one process.
   It is the custom option and the easiest to make deterministic and fast.
2. `engine/flower_adapter.py`: a Flower simulation that plugs the same selector, availability matrix and
   timing model into a custom `Strategy` (`configure_fit` does selection; `aggregate_fit` applies the
   selector's aggregation; unavailable or timed-out clients are dropped before training). It must produce
   the same per-round selected, returned and aggregated sets and the same final parameters (within
   floating point tolerance) as the native engine for a fixed seed.
3. The other frameworks are evaluated on paper and, if time allows, with a smoke test; findings go into the
   Objective 3 record. No code is required for them in the initial results.

## Seeds and random streams (`engine/seeds.py`)

Each seed determines initial weights, availability, processing times and bandwidths (Ch3 3.5.5), and both
approaches use identical seeds. Use `numpy.random.SeedSequence(seed).spawn(...)` with fixed names:

| Stream | Used for | Shared by both approaches |
|---|---|---|
| `model_init` | initial global weights (`torch.Generator` seeded from it) | yes |
| `availability` | `avail[T, 47]`, random tier assignment | yes |
| `timing` | u(s), b(s) | yes |
| `local(s, t)` | batch shuffling for station s in round t, derived from (seed, s, t) | yes (same station, same round, same data order) |
| `baseline_select` | uniform draws of the baseline | baseline only |
| `mechanism_select` | floor tie breaks, E3CS sampling, any mechanism randomness | adapted only |
| `round_noise` | u(s, t), b(s, t) in the noise sensitivity runs; added after the others, so it moves none of them | yes |

Deriving `local(s, t)` from (seed, s, t) instead of drawing from one running stream means a station's
local training randomness does not depend on which other stations were selected.

Determinism settings (`engine/determinism.py`): `torch.use_deterministic_algorithms(True)`,
`torch.set_num_threads(1)` per worker, CPU by default. Library versions are recorded in `provenance.json`. A repeat
is exact on the same machine and library versions; another processor or torch version can round differently.

## The native loop (`engine/native.py`)

| Module | Job |
|---|---|
| `engine/launch.py` | picks the engine named in `engine.name` and the run folder |
| `training/prepared.py` | checks that one finished `data build` with these settings wrote every file the run reads |
| `training/stations.py` | reads each station's training rows and the pooled validation and test rows, in the model's view |
| `engine/conditions.py` | draws what both approaches share before round 1 (availability, tiers, times, D) and writes it |
| `engine/rounds.py` | candidates, the check on a selection, who answers, how long the round lasts |
| `engine/updates.py` | trains the stations that answered and separates broken updates |
| `engine/evaluate.py` | validation scores every round, test scores once after the last round |
| `engine/native.py` | puts these together: the T rounds and the run folder |

Three groups of stations stay apart in every round and in the log:

- **selected**, S(t): chosen by the mechanism;
- **returned**: selected and answered. They set the round duration and are what `selector.observe` gets;
- **aggregated**, A(t): returned with a usable model. Only these are averaged (Eq 3.6) and count in the
  participation rate (Eq 3.17).

`ASSUMPTION` (neither the chapters nor this plan cover it): a returned model with a NaN or infinite value is
rejected. It is never averaged, because one such value would spread to every station. The run writes a warning,
lists the station in the round's `rejected` column and goes on. When every update of a round is rejected, the
global model carries over as in an empty round.

The loop also stops when a mechanism returns a wrong selection: a station twice, one that is not a candidate, or
another number than K (or than all candidates when there are fewer than K).

## Run unit

`engine.run(cfg, seed, out_dir)` runs one condition for one seed and writes one run folder. The command is
`ambagai run --config configs/experiments/exp1.yaml --seed 0 --set engine.name=native`. `flower` is the
default engine; its adapter (T-ENG-06) follows in its own pull request, and runs use `engine.name=native` until
then. The experiment planner (M6) expands a YAML into (condition, seed) jobs, skips jobs whose run folder already
has a complete `summary.json` with the same config hash, and runs the rest in a process pool.

## Size of the job list (default settings)

| Block | Conditions | Seeds | Runs |
|---|---|---|---|
| Tuning (baseline, S0) | 3 E x 3 lr x 3 hidden x 2 windows = 54 (MLP) | 3 | 162 |
| T pilot (baseline, S0, K = 10) | 1 | 10 | 10 |
| Exp 2 pilot (adapted, S2, K = 10, rho = 0.10; reused as that Exp 2 cell) | 1 | 10 | 10 (counted again in Exp 2) |
| Validation checks 1 to 4 | about 6 | 10 | about 60 |
| Experiment 1 (baseline, S0, S1, S2, S3, S4 x 4) | 8 | 10 | 80 |
| Experiment 2 (13 configs under S2) | 13 | 10 | 130 |
| Experiment 3 (adapted, 8 scenarios; baseline reused from Exp 1 only if K = 10) | 8 | 10 | 80 |
| Experiment 3 baseline rerun (only if Exp 2 picks K other than 10) | 8 | 10 | 0 or 80 |
| Sensitivity (7 variants x Exp 3 with both approaches) | 7 x 16 | 10 | 1,120 |
| Total | | | about 1,640, or about 1,720 with the baseline rerun |

One MLP run is 150 rounds with up to 15 local trainings of about 200 rows for 2 epochs, plus a pooled
validation pass per round, which is seconds to a minute on a laptop CPU. The whole plan fits in hours with
a process pool. LSTM runs cost more; time a pilot before scheduling.

## Tests

- Same seed, same config: identical `rounds.parquet` and final parameters (hash compare).
- Baseline and adapted runs with the same seed: identical `availability.npy`, `tiers.json`, `timing.json` (d and D),
  `round_times.npy` with noise on, and initial parameters. The test runs over the mechanism registry, so each mechanism is
  compared from the day it is built.
- K = 47 under S0 with the baseline selects everyone every round.
- Native and Flower engines agree on a 10-round smoke run (when the adapter exists).
