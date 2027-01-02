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
uv sync --extra dev      # environment from uv.lock, with Flower, pytest, ruff, basedpyright and notebooks
uv sync --extra dev --extra nvflare  # optionally NVIDIA FLARE
make help                # every target, with what it does
make check               # lint, types, pytest, gate self-tests, spec checks, notebooks, literature — what a commit must pass
make test                # pytest only (made-up data, no partner data)
make spec                # build the technical specification PDF
```

| path | what lives there |
|---|---|
| `docs/` | the source library, its index, and the generated bibliography |
| `docs/spec/` | **technical specification** — entities, selection policies, metric formulas, parameters, conformance. Not the paper: the paper cites its section numbers |
| `docs/plan/` | the implementation plan copied into the repository (00 to 16, README, reference); the thesis chapters remain the source of truth |
| `docs/run-experiments.md` | running a whole experiment on your own computer, from `git pull` to the tables |
| `docs/windows-setup.md` | from nothing to a first run on Windows |
| `docs/decisions.md` | dated record of decisions, who made each one and the supporting runs |
| `docs/thesis-additions/` | explanations and draft text for work that may be added to the thesis |
| `docs/mechanism_review.md` | Objective 1 record: the five criteria against F3AST, RBCS-F and E3CS; filled in M5 |
| `src/ambagai_eda/` | reusable logic behind the notebooks, organised by concern: `workspace` (paths), `runtime` (environment), `data` (generators), `viz` (figures), `eda` (the exploratory analysis). The simulation package lives in `src/ambagai/` |
| `src/ambagai/` | the simulation package: `config/` (Pydantic schema, layered YAML loader, option registries) and `cli.py` are implemented at M0, `data/` (`ambagai data build`, `ambagai data report`) at M1, and `availability/` (tiers and scenarios S0 to S4) and `timing/` (station speeds, round time, deadline, round duration) at M2, and `models/` (MLP, LSTM), `training/` (one station, and the pooled reference), `selection/` (the interface, the baseline and FedAvg), `logging/` (run folders) and `engine/` (the training rounds and `ambagai run`) at M3, and `metrics/` (every measure of a run) with `reporting/` (tables, figures and the report of Experiment 1) at M4, and the selection mechanisms F3AST, RBCS-F and E3CS with the participation floor at M5; the remaining stats and experiments modules are documented stubs until their milestones. Default engine: `flower`, with `native` selectable through `engine.name` |
| `configs/` | simulation configuration: `base.yaml` holds every default, with scenario, mechanism, model and experiment overlays alongside it |
| `tests/` | pytest suite: config schema, loader, derived values, registry, CLI and `.gitignore` coverage |
| `notebooks/` | workspace; cells hold configuration and calls only, and outputs are stripped before commit |
| `scripts/` | repository tooling, documented in `scripts/README.md` |

**Partner data.** Put the 31 LRD workbooks under `data/raw/` (this clone keeps them at
`data/raw/lrd/`). The directory is git-ignored and the committed `data/lrd-manifest.json` is the
record; `data/interim/`, `data/processed/` and `*.xlsx` are ignored too. Never commit raw or derived data.

### Reproduce M1 from a clean clone

You need `git`, `make` and [`uv`](https://docs.astral.sh/uv/) (uv fetches Python 3.13 itself).
The environment takes about 7 GB, most of it PyTorch. A LaTeX distribution with `latexmk` is
needed only for the specification PDF.

The workbooks are partner data and are not in this repository. Ask the repository owner for the
dataset folder. `ambagai data build` checks every workbook against `data/lrd-manifest.json` by
SHA-256 and stops, naming the file, when one is missing, unlisted or changed.

Run every command from the repository root:

```bash
git clone https://github.com/Operator-Syn/federated-learning.git
cd federated-learning
uv sync --locked --extra dev                  # the exact package versions in uv.lock
uv run python scripts/setup_git_hooks.py      # pre-commit and pre-push hooks, once per clone
uv run python scripts/setup_notebook_filters.py   # notebook output stripping, once per clone
mkdir -p data/raw && cp -r /path/to/dataset-folder data/raw/lrd
uv run ambagai data build     # ends with "checks: 48 passed, 0 failed, ..."
uv run ambagai data report    # writes T-data-1 to T-data-3 to results/tables/, each with its .meta.json
make check                    # lint, types and tests; the workbook tests run too
```

On Windows, clone with this line instead and follow [Setting up on Windows](docs/windows-setup.md), which
replaces the steps above:

```bash
git clone -c core.longpaths=true https://github.com/Operator-Syn/federated-learning.git
```

A clone that was set up before 27 December 2026 needs one more setting, once. Without it, `git pull` stops
at the first changed notebook:

```bash
git config filter.nbstripout.smudge cat
git pull
```

If a pull has already stopped with `smudge filter nbstripout failed`, a notebook is missing and some files
are half updated. This finishes the pull. Run it from the repository's main folder:

```bash
cp -r notebooks ../my-notebooks
git config filter.nbstripout.smudge cat
git stash -u
git pull
```

Keep the copy: `git stash -u` puts away the half-updated files and any work you had not committed, but it drops
the outputs of notebooks for good. Do not run `git stash pop`; it would mix the old files into the new ones.
[`notebooks/README.md`](notebooks/README.md#when-a-pull-stops-at-a-notebook) says how to get your own files back.

The build also writes `data/processed/quality_report.md`, a list of cells worth knowing about
(a month header it cannot read, a station name it does not know, text where a count belongs, a
medicine label that differs from the file name, a count far above that station's usual level).
A header or station name it cannot read stops the build with the cell and a suggestion. Counts
are used as the stations entered them, so an unusually high one is only listed for information.
If the source itself sends a correction for a cell, record it and build again:

```bash
uv run ambagai data correct "Workbook name.xlsx" P6 12 --note "correction sent by the health office"
uv run ambagai data accept "Workbook name.xlsx" P6 --note "checked with the health office"
```

Decisions go in `corrections.yaml` inside the dataset folder, so copy the folder with that file
in it to a new computer. Without the file the build says "none found" and keeps every value as
typed.

After the build, `uv run ambagai validate check2` compares the simulated availability with Table 3.2 and writes
its report, table and figure to `results/validation/`. `uv run ambagai validate check3` does ten runs with a participation floor and
works out from their records whether the floor was kept. `uv run ambagai validate check4` compares the three selection
mechanisms with their papers. It needs no data.

Everything the build writes (`data/interim/`, `data/processed/`, including the station id map
and the 47 client folders, and `results/tables/`) is rebuilt from the dataset folder alone, and two
clean builds give byte-identical tables. Without the workbooks, `make check` still passes (the
six tests that need them are skipped, as in CI) and `data build` exits with status 3 and says what
is missing.

Every `ambagai data` command leaves a log of what it did under `data/processed/logs/` or
`results/tables/logs/`: `log.txt` to read and `events.jsonl` to analyse. A run has the same two files in
its run folder, also when it was stopped. Add `--verbose` to `data build`, `data report` or `run` to
follow it on the screen. How to follow one station through a run is in
[chapter 12](docs/plan/12-logging-outputs-reporting.md) of the plan, under "Following one station".

### Milestone commands

The CLI verbs below already exist (`ambagai --help`); a command that is not built yet exits 1 and
names its milestone. `make check` and `make test` are real from M0.

| Milestone | Command |
|---|---|
| M0 Scaffold | `uv sync --extra dev && make check`; `ambagai config show --experiment exp1` |
| M1 Data pipeline | `ambagai data build` then `ambagai data report` |
| M2 Availability and timing | `make test` (availability and timing tests) |
| M3 Models, training, engine, baseline | after `ambagai data build`: `ambagai run --config configs/experiments/exp1.yaml --seed 0 --set availability.scenario=S2` |
| M4 First results | `ambagai exp tuning --freeze`, `ambagai exp pilot --freeze`, `ambagai validate check1`, `ambagai validate check2`, `ambagai exp exp1`, `ambagai results check exp1`, `ambagai results report --experiment exp1` |
| M5 Adapted mechanisms and floor | `ambagai validate check3`, `ambagai validate check4` |
| M6 Runner, statistics, reporting | `ambagai exp exp2`, `ambagai exp exp3`, `ambagai results check exp3`, `ambagai results report --experiment exp3`, `ambagai results collect exp3` |
| M7 Full experiments | pull once, then rerun `ambagai exp exp1`, `ambagai exp exp2`, `ambagai exp exp3` from a clean checkout, then `ambagai results all` and `ambagai results verify` |
| M8 Sensitivity | after Experiment 3 and with the same code: `ambagai exp sensitivity_surge13` and the other six `sensitivity_*` names, then `ambagai results all` and `ambagai results verify` |
| M9 Freeze | after `ambagai results verify`: `ambagai results archive`, then `ambagai results trace`, with `--chapter FILE` for the numbers of a text, and `ambagai results export` for one page in the look of the thesis ([steps](docs/run-experiments.md#the-last-step-freeze-the-results)); [`results/README.md`](results/README.md) says what every table and figure is for; the tag `v1.0-results` comes last |

The full runs of M7 and M8 and the tag of M9 come after all milestones, and that is when to pull once. Until then only small versions run
([When the full runs start](docs/run-experiments.md#when-the-full-runs-start)).

`ambagai exp` runs a whole experiment and goes on where it was after a stop; finished runs are kept. With `--freeze` it
also writes what it chose into `configs/base.yaml` and `docs/decisions.md`. How it works is in
[chapter 11](docs/plan/11-experiments.md) of the plan, under "Running an experiment". The steps for a full experiment on
your own computer are in [Running an experiment on your own computer](docs/run-experiments.md).

`ambagai run` uses the default engine, Flower, which trains the stations in worker processes.
`--set engine.name=native` trains them one after another in one process instead. Both write the same
rounds, scores and final model, byte for byte. The native engine is faster for one run (about 15
seconds against 35 for 150 rounds of the baseline on 4 cores), because Flower first has to start its
workers. Flower's simulation needs Linux or macOS. Nothing is reported to the makers of Flower or Ray:
the engine switches their usage reports off.

Prerequisites are `git`, `make`, `uv` (which fetches Python 3.13) and, for the specification, a
LaTeX distribution with `latexmk`. Without
`latexmk`, `make spec` cannot run and `make check` skips the PDF audit with a printed notice.

