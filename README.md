# AmbagAI

## Inclusion-Aware Client Selection for Federated Learning under Intermittent Connectivity: Medicine Surge Classification at Iligan City Barangay Health Centers

**A Simulation Study Calibrated to Iligan City Barangay Health Centers**

CSC198 · Group Beira, Jagonia, Ybanez

---

Federated learning lets health facilities train one shared model without their records ever leaving the clinic. Each site trains on its own data, and only the resulting model weights travel. The dividend is architectural rather than incidental: fewer copies of patient data exist, and facility-level separation survives contact with the design. The promise is well established. What it costs in a place like Iligan is not.

The one part of the argument that is easier to operate than to describe. Four phases, one round: the server shares the model, each station trains on its own records, only weights come back, and the aggregator averages them into the next version.

[![One federated round: the server shares v1 with three health stations, each trains on its own records, only the updates travel back, and the aggregator averages them, with the matching step highlighted below](assets/round-loop.gif)](https://operator-syn.github.io/federated-learning/figures/round-loop/)

*Three health stations keep their own records; only model updates cross to the aggregator. Click to step through one round.*

Client selection under intermittent availability is already an active line of work. Adaptive sampling reacts to which clients happen to be reachable, resource-aware selection prefers the ones that finish a round soonest, and fair-sampling strategies raise the probability of clients that keep getting passed over. What that literature cannot tell the Iligan City health office is what any of these policies would cost *here*, because the parameters that decide the answer are local. The city has forty-four barangays; this study does not attempt all of them, and starts with three facility nodes. Most facilities hold only a few hundred records, so a station that has never recorded a surge has almost nothing to learn from. Links are uneven across the city and change with weather, staffing, and power; a round cannot complete until its slowest selected facility answers, so whichever station is having a bad week sets the pace for everyone. And the records themselves live in stock cards and iClinicSys, not in a research warehouse.

This study therefore does not propose a new selection algorithm. It takes the policy families that already exist, instantiates them under Iligan's constraints, and measures the two things the general literature does not report at this scale: how long each takes to reach a usable model, and what holding every facility above a participation floor costs in time. The output is a starting protocol the city health office could adopt and extend, with its price stated rather than implied — together with a calibrated parameter set that outlives the study, so the comparison can be re-run as more facilities come online.

---

## Working in this repository

```bash
uv sync --extra dev      # environment from uv.lock, with pytest, ruff, basedpyright and notebooks
uv sync --extra dev --extra flower   # optionally the default Flower engine (M3 onward)
uv sync --extra dev --extra nvflare  # optionally NVIDIA FLARE
make help                # every target, with what it does
make check               # lint, types, pytest, gate self-tests, spec checks, notebooks, literature — what a commit must pass
make test                # pytest only (fast, no torch)
make spec                # build the technical specification PDF
```

| path | what lives there |
|---|---|
| `docs/` | the source library, its index, and the generated bibliography |
| `docs/spec/` | **technical specification** — entities, selection policies, metric formulas, parameters, conformance. Not the paper: the paper cites its section numbers |
| `docs/plan/` | the implementation plan copied into the repository (00 to 16, README, reference); the thesis chapters remain the source of truth |
| `docs/decisions.md` | dated record of decisions, who made each one and the supporting runs |
| `docs/mechanism_review.md` | Objective 1 record: the five criteria against F3AST, RBCS-F and E3CS; filled in M5 |
| `src/fl_thesis/` | reusable logic behind the notebooks, organised by concern: `workspace` (paths), `runtime` (environment), `data` (generators), `viz` (figures), `eda` (the exploratory analysis). The simulation package lives in `src/ambagai/` |
| `src/ambagai/` | the simulation package: `config/` (Pydantic schema, layered YAML loader, option registries) and `cli.py` are implemented at M0, and `data/` (`ambagai data build`, `ambagai data report`) at M1; the availability, timing, models, training, selection, engine, metrics, stats, experiments, logging and reporting modules are documented stubs until their milestones. Default engine: `flower`, with `native` and `nvflare` selectable through `engine.name` |
| `configs/` | simulation configuration: `base.yaml` holds every default, with scenario, mechanism, model and experiment overlays alongside it |
| `tests/` | pytest suite: config schema, loader, derived values, registry, CLI and `.gitignore` coverage |
| `notebooks/` | workspace; cells hold configuration and calls only, and outputs are stripped before commit |
| `scripts/` | repository tooling, documented in `scripts/README.md` |

**Partner data.** Put the 31 LRD workbooks under `data/raw/` (this clone keeps them at
`data/raw/lrd/`). The directory is git-ignored and the committed `data/lrd-manifest.json` is the
record; `data/interim/`, `data/processed/` and `*.xlsx` are ignored too. Never commit raw or derived data.

### Milestone commands

The CLI verbs below already exist (`ambagai --help`); from M1 onward a command exits 1 with the
milestone named until that milestone lands. `make check` and `make test` are real from M0.

| Milestone | Command |
|---|---|
| M0 Scaffold | `uv sync --extra dev && make check`; `ambagai config show --experiment exp1` |
| M1 Data pipeline | `ambagai data build` then `ambagai data report` |
| M2 Availability and timing | `make test` (availability and timing tests) |
| M3 Models, training, engine, baseline | `ambagai run --config configs/experiments/exp1.yaml --seed 0` |
| M4 First results | `ambagai exp tuning`, `ambagai exp pilot`, `ambagai validate check1`, `ambagai exp exp1`, `ambagai results check --experiment exp1` |
| M5 Adapted mechanisms and floor | `ambagai validate check3`, `ambagai validate check4` |
| M6 Runner, statistics, reporting | `ambagai exp exp2`, `ambagai exp exp3`, `ambagai results collect --experiment exp3`, `ambagai results report --experiment exp3` |
| M7 Full experiments | rerun `ambagai exp exp1`, `ambagai exp exp2`, `ambagai exp exp3` from a clean checkout |
| M8 Sensitivity | `ambagai exp sensitivity_surge13` (and the other four `sensitivity_*` experiment files) |
| M9 Freeze | `ambagai results report --experiment exp3`; tag `v1.0-results` |

Prerequisites are `uv` and, for the specification, a LaTeX distribution with `latexmk`. Without
`latexmk`, `make spec` cannot run and `make check` skips the PDF audit with a printed notice.

