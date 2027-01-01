# 02. Architecture and Module Map

## Components named in the thesis (Ch3 3.4.1, Figure 3.1)

1. **Server**: holds the global model, runs the selection module each round, combines returned model updates.
2. **47 station clients**: each holds only its own prepared records and trains the global model locally.
3. **Availability simulator**: decides from the active scenario which stations can be reached in a round.
4. **Timing model**: gives each returning station a simulated training plus upload time.
5. **Logger**: records selected, available and aggregated stations, round duration and validation results every round.

Only the selection module and the aggregation weights differ between the baseline and the adapted mechanism.

## Package map

```
ambagai/                      # Python package (name is a suggestion)
  config/       schema + loader + registry of named options
  data/         ingest -> clean -> relabel -> window -> labels -> features -> splits -> clients
  availability/ tiers, scenarios S0..S4, Markov outages, pre-generated availability matrix
  timing/       station speed and bandwidth draws, round time d(s), deadline D, round duration
  models/       MLP, LSTM (registry), parameter (de)serialization, model size B
  training/     local trainer (SGD, class-weighted CE), centralized trainer, class weights
  selection/    baseline, f3ast, rbcs_f, e3cs, participation floor wrapper, aggregators
  checkpoints/  the file format of a saved point, from which stopped work goes on
  engine/       shared round steps, the Flower engine (default) and the native one (reference)
  metrics/      participation, balanced accuracy (overall, per station, per tier), time to threshold, round duration
  stats/        mean and 95% CI, Wilcoxon signed-rank, Holm correction, robustness check
  experiments/  tuning, pilot, validation checks 1-4, exp1, exp2, exp3, sensitivity; run planner
  logging/      run folders, per-round logs, summaries, provenance
  reporting/    tables (CSV + Markdown), figures (matplotlib)
  cli.py        `ambagai <command>`
```

## Data flow

```
data/raw/*.xlsx
  -> data.ingest          cells table (file, band, header, station, allocation, distributed, registered)
  -> data.clean           typed values, flags (out_of_stock, refused, blank vs zero), station ids
  -> data.relabel         year fixes per band (Captopril band 2 -> 2025, Gliclazide 80 band 2 -> 2025)
  -> data.window          Jan 2024 .. Dec 2025, 729 blocks, 34,263 cells (asserted)
  -> data.labels          y(s, m, t) by the ratio rule on the configured series
  -> data.features        lagged features per target month, leakage-safe
  -> data.splits          train / val / test by target month
  -> data.clients         47 client datasets + characterization table
  -> availability.tiers   station zero-allocation share -> high / medium / low tier
                                                     |
config (yaml) --> experiments.runner --> engine.run(config, seed) --> logging (run folder)
                                                     |
                               metrics + stats + reporting  -> results tables and figures
```

## The synchronous round (Ch3 3.4.1, 3.4.4, 3.4.5, 3.4.9)

### One round, from check-in to averaging

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    PICK["The mechanism picks K stations<br/>open_round"]
    ONLINE{"Is the station<br/>online?"}
    AWAY(["Offline: nothing comes back,<br/>the server waits until D"])
    TRAIN["Trains on its own records<br/>local_train"]
    WORKED{"Did the<br/>training work?"}
    AGAIN["Second try, from the last saved<br/>point: engine/attempts.py"]
    SKIP(["Skipped this round,<br/>counted as no answer"])
    USABLE{"Are all numbers<br/>of its model finite?"}
    REJECT(["Rejected and logged"])
    AVERAGE["Average the usable models, Eq 3.6<br/>With none, the old model stays"]
    SCORE["Score on the validation months, log<br/>the round, next round: close_round"]

    PICK --> ONLINE
    ONLINE -->|"no"| AWAY
    ONLINE -->|"yes"| TRAIN
    TRAIN --> WORKED
    WORKED -->|"failed once"| AGAIN
    AGAIN --> WORKED
    WORKED -->|"failed twice"| SKIP
    WORKED -->|"yes"| USABLE
    USABLE -->|"no"| REJECT
    USABLE -->|"yes"| AVERAGE
    AVERAGE --> SCORE

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class AGAIN,SKIP,USABLE,REJECT later
```

Follow one selected station from the top; in a round this happens for all K of them, and the average is taken once, at
the end. A yellow box was added after the original plan: one failing station must not stop a run
([09](09-fl-engine.md), "When a station fails"). The steps are in `engine/round_steps.py` and `engine/updates.py`. The
pseudocode below is the same round in detail.

### The same round as pseudocode

Everything random that both approaches must share is generated before round 1.

```
setup(config, seed):
    streams      = derive_streams(seed)                 # see 09-fl-engine.md
    files        = training.find_prepared_data(config)    # refuses a missing, stale or half finished build
    model        = models.build_model(config.model, input_shape, streams.model_init)
    w1           = models.get_params(model)
    data         = training.load_run_data(files, model.input_kind)     # rows per station, pooled val and test
    B            = parameter count x 4 bytes
    avail[t, s]  = availability.generate(config.scenario, tiers, T, streams.availability)
    speed, bw    = timing.draw(config.timing, streams.timing)
    d[s]         = timing.round_time(n[s], E, speed[s], bw[s], B)      # Eq 3.15
    D            = timing.deadline(d, config.timing)                   # Eq 3.16
    selector     = selection.build(config.selection, n, K, T, median d) # floor wrapper around mechanism
    c[s] = 0                                                           # selection counts

for t in 1..T:
    V = { s : avail[t, s] }                     # V(t), stations that checked in
    if selector.sees_availability:
        candidates = V                          # F3AST, RBCS-F
    else:
        candidates = all 47 stations            # baseline, E3CS's own rule
    S = selector.select(t, candidates, V, K, c) # floor first (always from V, Eq 3.12), then the mechanism's own rule
    returned = { s in S : avail[t, s] }          # Ch3 3.4.1, 3.4.4: every reachable selected station returns
                                                 # (timing.timeout_reachable = false; see Q18 for d[s] > D)
    updates  = { s : training.local_train(model, w_t, data.train[s], config.train, streams.local(s, t)) for s in returned }
    rejected   = { s in returned : updates[s] has a NaN or infinite value }   # ASSUMPTION, see 09
    aggregated = returned - rejected                                  # A(t)
    w_{t+1}  = selector.aggregate(w_t, updates of aggregated, S, aggregated)  # Eq 3.6, 3.11 or the mechanism's own
               (if aggregated is empty: w_{t+1} = w_t)
    duration = timing.round_duration(S, returned, d, D)
    c[s] += 1 for s in S
    selector.observe(t, S, returned, d of returned)    # e.g. F3AST rate update, Eq 3.10; a rejected station did answer
    val = metrics.evaluate(w_{t+1}, val_pooled)  # every round, for curves and time to threshold
    log.round(t, V, S, returned, rejected, duration, val, selector.state_for_log())

test = metrics.evaluate(w_{T+1}, test_pooled, per_station=True)
log.summary(...)
```

Round duration rule (`timing.round_duration`, see `06-availability-and-timing.md`):

- Every reachable selected station returns (Ch3 3.4.1, 3.4.4); the round lasts as long as the slowest of
  them, capped at D (Eq 3.20).
- If any selected station cannot be reached, the server waits until D.

## Interfaces (Python `Protocol`s)

```python
class AvailabilityModel(Protocol):
    def generate(self, T: int, rng: np.random.Generator) -> np.ndarray: ...   # bool [T, 47]
    def assigned_probability(self) -> np.ndarray: ...                         # float [47], for check 2

class TimingModel(Protocol):
    def draw(self, rng) -> tuple[np.ndarray, np.ndarray]: ...                 # u(s), b(s)

class Selector(Protocol):
    name: str
    sees_availability: bool
    def reset(self, ctx: "RunContext") -> None: ...
    def select(self, t: int, candidates: list[int], checked_in: list[int], k: int, counts: np.ndarray, rng) -> list[int]: ...
    def aggregate(self, w_global, updates: dict[int, "Params"], selected, returned) -> "Params": ...
    def observe(self, t: int, selected: list[int], returned: list[int], times: dict[int, float]) -> None: ...
    def state_for_log(self) -> dict: ...                                      # rates, queues, probabilities
    def state_to_save(self) -> dict[str, np.ndarray]: ...                     # all it has learned, for a saved point
    def restore(self, state: dict[str, np.ndarray]) -> None: ...              # go on from there

class FloorWrapper(Selector):            # composes any Selector, Eq 3.12
    def __init__(self, inner: Selector, rho: float): ...

class Classifier(nn.Module):              # models/base.py, the base of every model
    input_kind: Literal["flat", "sequence"]  # which feature view it reads
    def from_config(cls, config: "ModelConfig", shape: "InputShape") -> "Classifier": ...
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor: ...  # (flat,) or (sequence, static)

class Engine(Protocol):
    def run(self, cfg: "RunConfig", seed: int, out_dir: Path) -> "RunSummary": ...
```

Registries map config strings to classes:

| Registry | Keys |
|---|---|
| `selection.mechanism` | `baseline_fedavg`, `f3ast`, `rbcs_f`, `e3cs` |
| `models.name` | `mlp`, `lstm` |
| `engine.name` | `flower`, `native`, `nvflare` (not built) |
| `timing.option` | `lognormal`, `trace` |
| `availability.scenario` | `S0`, `S1`, `S2`, `S3`, `S4` |
| `labels.series` | `registered`, `allocation` |
| `features.scaling` | `log1p`, `client_zscore`, `global_zscore` |
| `train.class_weights` | `per_station_balanced`, `none` |
| `train.loss_reduction` | `rows`, `weights` |

## Design decisions in this plan

- **One simulation, two engines.** Everything that decides a result (data, availability, timing, selection,
  averaging, scores, run folder) is written once and shared. An engine only trains the returning stations of a
  round: `flower` (the default) in worker processes, `native` one after another in plain PyTorch. Both are
  among the six software options in Ch3 3.4.8, and with the same config and seed they write the same rounds
  and the same final model, byte for byte. This keeps the software choice open, as Ch3 asks.
- **Simulation logic is framework-free.** Availability, timing, selection, floor and metrics never import
  Flower or torch, so they can be unit tested in milliseconds.
- **Evaluation is server-side on pooled records** (the simulation can see all records; this is how Ch3
  defines overall balanced accuracy on "pooled test records of all stations").
