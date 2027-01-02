# Repository map

Every path in a code span below is checked by
`.agents/skills/onboarding/scripts/check_repository_map.py`: it must exist, every tracked file a
coverage rule names must be indexed here, and every `make` target named must exist in a Makefile.
Folders the project creates at run time (`runs/`, `data/`) are written with a trailing slash and never
checked. A path named here *because it is absent* is listed in the checker and fails if it appears.
Do not quote a glob out of `.gitignore`: a tree-wide pattern matches every file under it and silently
satisfies coverage for all of them, which is how a map passes while indexing nothing.

## Task routes

| Need | Start here | Follow with |
|---|---|---|
| Find out what the study claims, and what is actually built | `README.md` | the target list in `Makefile` via `make help`; `docs/spec/README.md` for the vocabulary the code keyed to |
| Change an entity, metric, parameter or conformance rule | `docs/spec/README.md` | the numbered section under `docs/spec/sections/`, then `docs/spec/glossary.yml`, then `make spec` and `make spec-check` |
| Change how the health-centre workbooks are read | `src/ambagai/data/ingest.py` | `src/ambagai/data/labels.py` for the demand levels, `docs/plan/05-data-pipeline.md` for the rules, then `ambagai data build`, then `make check` |
| Regenerate or extend the exploratory analysis | `notebooks/01-lrd-eda.ipynb` | `src/ambagai_eda/eda/` and `tests/test_eda.py`, then the run commands in `notebooks/README.md` (needs `ambagai data build` and `ambagai data report` first), then `make notebooks` |
| Change a figure's geometry or its saved output path | `src/ambagai_eda/viz/figures.py` | `src/ambagai_eda/workspace/paths.py` for where output lands, then `make lint` |
| Add, rename or relocate a PDF in the source library | `docs/README.md` | the record under `docs/literature/method/`, then `make literature-check` |
| Change one of the nine literature search strings | `scripts/literature_search.py` | `docs/literature/method/01-method.md`, then `make literature` — needs network |
| Check a citation against the DOI registries | `scripts/openalex_match.py` | `docs/literature/method/04-included.csv`, then `make literature-match` — needs network |
| Add or change a repository check | `scripts/README.md` | `scripts/selftest_gates.py`, then `make selftest`, then `make check` |
| Set up a fresh clone | `notebooks/README.md` | `scripts/setup_git_hooks.py` and `scripts/setup_notebook_filters.py`, then `make sync` |
| Run a whole experiment on your own computer | `docs/run-experiments.md` | `README.md`; the plan's rules in `docs/plan/11-experiments.md` |
| Set up a clone on Windows | `docs/windows-setup.md` | `README.md`; the job `runs on Windows` in `.github/workflows/check.yml` |
| Change a config key, default, experiment YAML or CLI verb | `src/ambagai/config/schema.py` | `src/ambagai/config/loader.py`, `src/ambagai/config/registry.py`, `src/ambagai/cli.py`, `configs/` and `tests/`, then `ambagai config show --experiment exp1` and `make check` |
| Add or switch a thesis option (engine, model, mechanism, scenario, timing option, label series, scaling) | `src/ambagai/config/registry.py` | the option's one module under `src/ambagai/` and its config string in `docs/plan/04-config-reference.md`; an unknown string fails listing the valid options; `AGENTS.md` records the convention |
| Implement or change the simulation, client selection or evaluation | `docs/plan/07-selection-and-aggregation.md` | the matching module under `src/ambagai/` (module tree below), `docs/spec/sections/05-policies.tex` and `docs/spec/sections/06-metrics.tex` as the contract, then `make check`; `flwr`/`nvflare` imports stay in `src/ambagai/engine/` only |
| Trace a research question, equation, part or number, or add the diagram of a new part | `docs/plan/16-traceability.md` | the page it links to; `AGENTS.md` for the rule; `scripts/check_diagrams.py`, then `make check` |
| Read the plan, checkpoints or open questions | `docs/plan/README.md` | `docs/plan/13-milestones-and-checkpoints.md`, `docs/plan/14-todos.md`, `docs/plan/15-assumptions-and-open-questions.md`; record choices in `docs/decisions.md` |
| Place or check partner workbooks | `data/lrd-manifest.json` | `data/raw/` locally only (git-ignored, now at `data/raw/lrd/`), never committed; `docs/plan/05-data-pipeline.md` for the block offsets and checks |
| Reproduce the technical specification PDF | `docs/spec/Makefile` | `make spec`, then `make spec-audit` — the audit needs `latexmk` |
| Write or revise a thesis chapter | `thesis/cs_thesis_main.tex` | the chapter's own file under `thesis/chap1/` to `thesis/chap6/` and its bibliography beside it; the definitions it cites come from `docs/spec/sections/` |

## Where the code lives

Each module is small and single-purpose; the package is a `src` layout, so `uv sync --extra dev`
installs it and the notebooks, scripts and tests import one copy instead of carrying their own.

| Path | Holds |
|---|---|
| `src/ambagai_eda/__init__.py` | package marker and shared exports |
| `src/ambagai_eda/workspace/__init__.py` | the `workspace` concern, re-exported |
| `src/ambagai_eda/workspace/paths.py` | `repo_root()` and `runs_dir()`: where the checkout is and where output goes |
| `src/ambagai_eda/runtime/__init__.py` | the `runtime` concern, re-exported |
| `src/ambagai_eda/runtime/environment.py` | the interpreter, host and library versions a run is using |
| `src/ambagai_eda/data/__init__.py` | the `data` concern, re-exported |
| `src/ambagai_eda/data/lrd.py`, `src/ambagai_eda/data/label.py` | the December 14 workbook reader and 1.25x surge label; no longer called, replaced by `src/ambagai/data/` |
| `src/ambagai_eda/data/synthetic.py` | placeholder inputs for the workspace smoke test, not study data |
| `src/ambagai_eda/viz/__init__.py` | the `viz` concern, re-exported |
| `src/ambagai_eda/viz/figures.py` | figure geometry and drawing; sets the Agg backend before pyplot |
| `src/ambagai_eda/eda/__init__.py`, `src/ambagai_eda/eda/load.py`, `src/ambagai_eda/eda/reconcile.py`, `src/ambagai_eda/eda/coverage.py`, `src/ambagai_eda/eda/levels.py`, `src/ambagai_eda/eda/figures.py`, `src/ambagai_eda/eda/render.py`, `src/ambagai_eda/eda/display.py` | the exploratory analysis behind `notebooks/01-lrd-eda.ipynb`: reads processed data only, stops when a count differs from the data report, and takes labels, splits and tiers from `src/ambagai/` |
| `thesis/` | the thesis paper's LaTeX source as exported: the main file `thesis/cs_thesis_main.tex`, the chapters under `thesis/chap1/` to `thesis/chap6/`, `thesis/frontmatter/`, the appendices under `thesis/appA/`, and the class, bibliography style and images beside them. The compiled PDF is not committed |

Simulation package `src/ambagai/` (M0 implements the config and CLI layers; the other modules are
documented stubs until the milestone named in `docs/plan/14-todos.md`):

| Path | Holds |
|---|---|
| `src/ambagai/__init__.py`, `src/ambagai/cli.py`, `src/ambagai/stop_signal.py` | package marker; `stop_signal.py` ends every command in good order when the computer stops it or its terminal is closed; Typer CLI (`config show`, `data build/report`, `run`, `exp` for tuning, pilot, exp1, exp2 and exp3, `validate check1` to `check4`, and `results check/collect/report` work) |
| `src/ambagai/config/__init__.py`, `src/ambagai/config/schema.py`, `src/ambagai/config/loader.py`, `src/ambagai/config/registry.py`, `src/ambagai/config/changes.py` | resolved Pydantic config, validation and derived values; layered YAML loader (`extends`, `--set` overrides); `changes.py` says in what two configs differ; option registries (mechanisms, models, engines, timing options, scenarios, label series, scaling, class weights, loss reduction) |
| `src/ambagai/data/__init__.py`, `src/ambagai/data/ingest.py`, `src/ambagai/data/clean.py`, `src/ambagai/data/relabel.py`, `src/ambagai/data/window.py`, `src/ambagai/data/checks.py`, `src/ambagai/data/labels.py`, `src/ambagai/data/features.py`, `src/ambagai/data/splits.py`, `src/ambagai/data/clients.py`, `src/ambagai/data/characterize.py`, `src/ambagai/data/pipeline.py`, `src/ambagai/data/paths.py`, `src/ambagai/data/manifests.py`, `src/ambagai/data/report.py`, `src/ambagai/data/checklog.py`, `src/ambagai/data/expected.py`, `src/ambagai/data/addresses.py`, `src/ambagai/data/corrections.py`, `src/ambagai/data/quality.py`, `src/ambagai/data/quality_run.py`, `src/ambagai/data/decide.py`, `src/ambagai/data/stage_events.py` | the M1 data pipeline: ingest, clean, relabel, window, count checks (`checks.py`, with the log in `checklog.py` and the plan 05 values in `expected.py`), label series, features, splits, client datasets, characterization; `pipeline.py` chains the stages for `ambagai data build` (paths in `paths.py`, stage caching in `manifests.py`) and `report.py` writes `ambagai data report`; typo handling: `quality.py` flags mistyped cells, `corrections.py` reads and applies the local corrections file (cell addresses from `addresses.py`), `quality_run.py` runs both inside the build and `decide.py` records a decision for `ambagai data correct` and `data accept`; `stage_events.py` logs what each stage took in and left out |
| `src/ambagai/availability/__init__.py`, `src/ambagai/availability/tiers.py`, `src/ambagai/availability/scenarios.py`, `src/ambagai/availability/markov.py`, `src/ambagai/availability/draw.py`, `src/ambagai/availability/files.py`, `src/ambagai/availability/events.py` | who is online in each round (M2): tiers from the records or at random, scenarios S0-S4, the S3 outage chain (Eq 3.5); `draw.py` is the entry point a run calls and `files.py` writes the run folder's two availability files; `events.py` logs the draw |
| `src/ambagai/timing/__init__.py`, `src/ambagai/timing/draws.py`, `src/ambagai/timing/round_time.py`, `src/ambagai/timing/run_timing.py`, `src/ambagai/timing/timing_file.py`, `src/ambagai/timing/round_noise.py`, `src/ambagai/timing/round_noise_files.py`, `src/ambagai/timing/events.py` | station timing (M2): speed and bandwidth draws and the trace reader; round time, deadline, round duration and slow stations (Eq 3.15, 3.16, 3.20); all of a run's times in one call; the timing file in the run folder; speeds that change every round and their files (sensitivity runs only); `events.py` logs the speeds and the deadline |
| `src/ambagai/models/__init__.py`, `src/ambagai/models/base.py`, `src/ambagai/models/inputs.py`, `src/ambagai/models/mlp.py`, `src/ambagai/models/lstm.py`, `src/ambagai/models/build.py`, `src/ambagai/models/torch_seed.py`, `src/ambagai/models/params.py`, `src/ambagai/models/events.py` | the models (M3): `build.py` is the entry point and builds the MLP or the LSTM from the config, the feature sizes (`inputs.py`) and the seed; `params.py` reads, writes, combines, hashes and counts parameters, without importing torch; `events.py` logs the new model |
| `src/ambagai/training/__init__.py`, `src/ambagai/training/examples.py`, `src/ambagai/training/class_weights.py`, `src/ambagai/training/loss_divisors.py`, `src/ambagai/training/sgd.py`, `src/ambagai/training/local.py`, `src/ambagai/training/saved_state.py`, `src/ambagai/training/centralized.py`, `src/ambagai/training/predict.py`, `src/ambagai/training/prepared.py`, `src/ambagai/training/stations.py`, `src/ambagai/training/events.py` | training (M3): `prepared.py` finds and checks the files of `ambagai data build`, `stations.py` reads them per station and pooled; checked records, class weights, what a batch's loss is divided by, the SGD steps both trainers share, one station's training in one round, `saved_state.py` with what a training needs to go on after an epoch, the pooled reference of validation check 1, and prediction; `events.py` logs the data and the pooled training |
| `src/ambagai/selection/__init__.py`, `src/ambagai/selection/base.py`, `src/ambagai/selection/baseline.py`, `src/ambagai/selection/f3ast.py`, `src/ambagai/selection/rbcs_f.py`, `src/ambagai/selection/e3cs.py`, `src/ambagai/selection/floor.py`, `src/ambagai/selection/queues.py`, `src/ambagai/selection/exchange_time.py`, `src/ambagai/selection/chances.py`, `src/ambagai/selection/aggregators.py`, `src/ambagai/selection/build.py` | client selection without any framework: `base.py` holds the interface and the run context, `baseline.py` the uniform baseline, `aggregators.py` FedAvg (Eq 3.6), and `build.py` turns the config into a mechanism and its random stream (M3); `f3ast.py` is F3AST, `rbcs_f.py` RBCS-F (made of `queues.py` and `exchange_time.py`), `e3cs.py` E3CS (made of `chances.py`), and `floor.py` puts the participation floor around any of them (M5) |
| `src/ambagai/checkpoints/__init__.py`, `src/ambagai/checkpoints/point_file.py` | saved points: the file format from which stopped work goes on, whole and exact or refused |
| `src/ambagai/engine/__init__.py`, `src/ambagai/engine/launch.py`, `src/ambagai/engine/simulation.py`, `src/ambagai/engine/round_steps.py`, `src/ambagai/engine/run.py`, `src/ambagai/engine/events.py`, `src/ambagai/engine/attempts.py`, `src/ambagai/engine/training_points.py`, `src/ambagai/engine/run_points.py`, `src/ambagai/engine/run_identity.py`, `src/ambagai/engine/saved_run.py`, `src/ambagai/engine/point_events.py`, `src/ambagai/engine/native.py`, `src/ambagai/engine/conditions.py`, `src/ambagai/engine/rounds.py`, `src/ambagai/engine/updates.py`, `src/ambagai/engine/evaluate.py`, `src/ambagai/engine/measures.py`, `src/ambagai/engine/determinism.py`, `src/ambagai/engine/seeds.py`, `src/ambagai/engine/flower_adapter.py`, `src/ambagai/engine/flower/__init__.py`, `src/ambagai/engine/flower/messages.py`, `src/ambagai/engine/flower/station.py`, `src/ambagai/engine/flower/attempt_files.py`, `src/ambagai/engine/flower/grid.py`, `src/ambagai/engine/flower/strategy.py`, `src/ambagai/engine/flower/runtime.py`, `src/ambagai/engine/flower/ending.py`, `src/ambagai/engine/flower/own_group.py`, `src/ambagai/engine/nvflare_adapter.py` | the training rounds (M3): `launch.py` picks the engine and the run folder, `simulation.py` fixes everything before round 1, `round_steps.py` is one round before and after the training, `run.py` writes the run folder, `native.py` trains the stations one after another, `conditions.py` draws who is online and how fast before round 1, `rounds.py` checks a selection and settles who returned and how long the round took, `attempts.py` gives a station that fails a second try, `training_points.py` keeps the saved point it goes on from, `updates.py` trains the returned stations and sets broken updates aside, `evaluate.py` scores the model, `measures.py` works out the measures of a run's summary, `determinism.py` fixes the torch settings, `seeds.py` holds the named random streams. `flower_adapter.py` is the default engine, `flower`; its parts are in the `flower` package beside it, the only one allowed to import `flwr`. `nvflare_adapter.py` is a stub and the only module allowed to import `nvflare` |
| `src/ambagai/metrics/__init__.py`, `src/ambagai/metrics/balanced_accuracy.py`, `src/ambagai/metrics/duration.py`, `src/ambagai/metrics/floor_audit.py`, `src/ambagai/metrics/participation.py`, `src/ambagai/metrics/station_scores.py`, `src/ambagai/metrics/tier_means.py`, `src/ambagai/metrics/threshold.py`, `src/ambagai/metrics/tau_file.py` | metrics: balanced accuracy, recalls and the confusion matrix; participation rates and their evenness; the participation floor worked out again; station scores per tier and of the lowest stations; the threshold tau, the time to it and `results/tau.json`; round durations |
| `src/ambagai/stats/__init__.py`, `src/ambagai/stats/compare.py`, `src/ambagai/stats/pairs.py`, `src/ambagai/stats/measures.py`, `src/ambagai/stats/wilcoxon.py`, `src/ambagai/stats/families.py`, `src/ambagai/stats/holm.py`, `src/ambagai/stats/outperform.py`, `src/ambagai/stats/events.py`, `src/ambagai/stats/ci.py`, `src/ambagai/stats/robustness.py` | statistics (M6): `compare.py` is the way in and takes every comparison of an experiment, `pairs.py` pairs by seed, `measures.py` names what is compared, `wilcoxon.py` is the exact test, `families.py` and `holm.py` correct the tests together, `outperform.py` judges RQ5, `events.py` logs it all; `ci.py` has the mean over seeds with its 95% interval (M4); `robustness.py` is a stub until M8 |
| `src/ambagai/experiments/__init__.py`, `src/ambagai/experiments/catalog.py`, `src/ambagai/experiments/planner.py`, `src/ambagai/experiments/settled.py`, `src/ambagai/experiments/runner.py`, `src/ambagai/experiments/capacity.py`, `src/ambagai/experiments/run_state.py`, `src/ambagai/experiments/run_files.py`, `src/ambagai/experiments/processes.py`, `src/ambagai/experiments/data_variants.py`, `src/ambagai/experiments/plan_events.py` | whole experiments (M4): `catalog.py` says what an experiment is and which exist, `planner.py` lists its runs, `settled.py` fills the settings that an earlier experiment decides, `runner.py` finishes them and concludes, `capacity.py` decides how many go at once, `run_state.py` judges a run folder and `run_files.py` reads and compares its files, `processes.py` runs several at once, `data_variants.py` builds the data for other settings, `plan_events.py` logs the plan |
| `src/ambagai/experiments/tuning.py`, `src/ambagai/experiments/pilot.py`, `src/ambagai/experiments/exp1.py`, `src/ambagai/experiments/scores.py`, `src/ambagai/experiments/bandwidth.py`, `src/ambagai/experiments/freeze.py` | the tuning grid and its rule, the T pilot, Experiment 1 with tau; `scores.py` reads validation scores only, `bandwidth.py` sets the median bandwidth from the chosen model, `freeze.py` writes a choice into `configs/base.yaml` and `docs/decisions.md` |
| `src/ambagai/experiments/exp2/__init__.py`, `src/ambagai/experiments/exp2/grid.py`, `src/ambagai/experiments/exp2/outcome.py`, `src/ambagai/experiments/exp2/choice.py`, `src/ambagai/experiments/exp2/choice_file.py`, `src/ambagai/experiments/exp2/full_set.py`, `src/ambagai/experiments/exp2/events.py`, `src/ambagai/experiments/exp2/run.py` | Experiment 2 (M6), all three mechanisms and one winner: `run.py` is the experiment, `grid.py` lists the configurations and what lies past the edge, `outcome.py` reads what the runs measured without any test score, `choice.py` is the rule, `choice_file.py` writes and reads `results/exp2_choice.json` for Experiment 3, `full_set.py` refuses a file that is not the full experiment, `events.py` writes the log |
| `src/ambagai/experiments/exp3.py`, `src/ambagai/experiments/adapted_setup.py` | Experiment 3 (M6): the adapted mechanism against the baseline in every scenario; `adapted_setup.py` takes the mechanism, K and floor from Experiment 2's choice or from values given by hand |
| `src/ambagai/experiments/sensitivity.py` | the seven sensitivity variants (M8): Experiment 3 with one thing changed, and where the threshold tau comes from when the labels are others |
| `src/ambagai/experiments/validation.py`, `src/ambagai/experiments/check2/__init__.py`, `src/ambagai/experiments/check2/assigned.py`, `src/ambagai/experiments/check2/measure.py`, `src/ambagai/experiments/check2/wrong.py`, `src/ambagai/experiments/check2/rules.py`, `src/ambagai/experiments/check2/events.py`, `src/ambagai/experiments/check2/figure.py`, `src/ambagai/experiments/check2/report.py`, `src/ambagai/experiments/check2/run.py` | validation checks (Ch3 3.5.5): `validation.py` has the shared rules, the verdict and what makes a trial. Check 2, observed against assigned availability (M4): `run.py` is the check, `assigned.py` says what Table 3.2 gives, `measure.py` applies the limits, `wrong.py` has generators with a planted mistake, and the others write the rules, the log, the figure and the report |
| `src/ambagai/experiments/check1/__init__.py`, `src/ambagai/experiments/check1/effort.py`, `src/ambagai/experiments/check1/exact.py`, `src/ambagai/experiments/check1/pooled.py`, `src/ambagai/experiments/check1/compare.py`, `src/ambagai/experiments/check1/overfitting.py`, `src/ambagai/experiments/check1/rules.py`, `src/ambagai/experiments/check1/events.py`, `src/ambagai/experiments/check1/figure.py`, `src/ambagai/experiments/check1/report.py`, `src/ambagai/experiments/check1/run.py` | validation check 1 (M4), federated against pooled training: `run.py` is the check, `effort.py` says how long the pooled model trains, `pooled.py` trains it, `compare.py` sets both sides beside each other, `overfitting.py` finds when the pooled model starts to overfit, `exact.py` is the case in which both have to be equal, and the others write the rules, the log, the figures and the report |
| `src/ambagai/experiments/check3/__init__.py`, `src/ambagai/experiments/check3/audit.py`, `src/ambagai/experiments/check3/wrong.py`, `src/ambagai/experiments/check3/rules.py`, `src/ambagai/experiments/check3/events.py`, `src/ambagai/experiments/check3/figure.py`, `src/ambagai/experiments/check3/report.py`, `src/ambagai/experiments/check3/run.py` | validation check 3 (M5), the participation floor counted again: `run.py` is the check, `audit.py` holds a run's record against `src/ambagai/metrics/floor_audit.py` and against the floor's own log, `wrong.py` has floors and records with a planted mistake, and the others write the rules, the log, the figure and the report |
| `src/ambagai/experiments/check4/__init__.py`, `src/ambagai/experiments/check4/stages.py`, `src/ambagai/experiments/check4/subjects.py`, `src/ambagai/experiments/check4/play.py`, `src/ambagai/experiments/check4/paper.py`, `src/ambagai/experiments/check4/outcomes.py`, `src/ambagai/experiments/check4/judge_f3ast.py`, `src/ambagai/experiments/check4/judge_rbcs_f.py`, `src/ambagai/experiments/check4/judge_e3cs.py`, `src/ambagai/experiments/check4/faults.py`, `src/ambagai/experiments/check4/run.py`, `src/ambagai/experiments/check4/events.py`, `src/ambagai/experiments/check4/figure.py`, `src/ambagai/experiments/check4/report.py` | validation check 4 (M5), every mechanism against its paper: `run.py` is the check, `stages.py` makes the stations, `subjects.py` has the papers' settings and the study's, `play.py` plays a mechanism without training, `paper.py` holds the equations a second time, the three `judge_` files have the rules, `faults.py` the planted mistakes, and the others write the log, the figure and the report |
| `src/ambagai/logging/__init__.py`, `src/ambagai/logging/run_folder.py`, `src/ambagai/logging/provenance.py`, `src/ambagai/logging/runlog.py`, `src/ambagai/logging/round_record.py`, `src/ambagai/logging/round_rows.py`, `src/ambagai/logging/schemas.py`, `src/ambagai/logging/training_failures.py`, `src/ambagai/logging/summary.py`, `src/ambagai/logging/finished_run.py`, `src/ambagai/logging/final_model.py`, `src/ambagai/logging/whole_files.py`, `src/ambagai/logging/file_lock.py` | the run records (M3): `run_folder.py` starts and finishes a run's folder, `runlog.py` collects the rounds and writes the four tables (one round in `round_record.py`, its rows in `round_rows.py`, the columns in `schemas.py`, a station that failed in `training_failures.py`), then where the run came from, its summary and its final model; `finished_run.py` reads finished runs back for everything that comes after them; `whole_files.py` writes a run file completely or not at all, and `file_lock.py` keeps two processes out of one folder on every system |
| `src/ambagai/logging/events.py`, `src/ambagai/logging/log_files.py`, `src/ambagai/logging/outputs.py`, `src/ambagai/logging/formats.py`, `src/ambagai/logging/plain_values.py`, `src/ambagai/logging/fingerprint.py`, `src/ambagai/logging/stopwatch.py`, `src/ambagai/logging/summaries.py`, `src/ambagai/logging/read_events.py`, `src/ambagai/logging/command_log.py`, `src/ambagai/logging/command_events.py`, `src/ambagai/logging/machine.py`, `src/ambagai/logging/arithmetic.py` | the event log every part shares: `events.py` is the one function modules call, `log_files.py` opens the two log files, `command_log.py` gives each use of a data command a log folder of its own, `command_events.py` writes the first and last event of a log, `outputs.py` connects files and screen, `formats.py` and `plain_values.py` write a line, `fingerprint.py`, `stopwatch.py`, `summaries.py` and `machine.py` give values for it, `arithmetic.py` names the processor and the instructions that decide the last digits of a result, `read_events.py` reads it back; the rules are in `docs/plan/12-logging-outputs-reporting.md` |
| `src/ambagai/reporting/__init__.py`, `src/ambagai/reporting/catalog.py`, `src/ambagai/reporting/run_groups.py`, `src/ambagai/reporting/trial.py`, `src/ambagai/reporting/sources.py`, `src/ambagai/reporting/tables.py`, `src/ambagai/reporting/interval_cells.py`, `src/ambagai/reporting/origin.py`, `src/ambagai/reporting/data_tables.py`, `src/ambagai/reporting/figures.py`, `src/ambagai/reporting/looks.py`, `src/ambagai/reporting/style.mplstyle`, `src/ambagai/reporting/exp1.py`, `src/ambagai/reporting/exp1_tables.py`, `src/ambagai/reporting/exp1_paired.py`, `src/ambagai/reporting/paired_table.py`, `src/ambagai/reporting/curve_figure.py`, `src/ambagai/reporting/participation_figure.py`, `src/ambagai/reporting/station_score_figure.py`, `src/ambagai/reporting/station_means.py`, `src/ambagai/reporting/exp2.py`, `src/ambagai/reporting/exp2_tables.py`, `src/ambagai/reporting/grid_figure.py` | tables and figures (M4, M6): `catalog.py` lists the experiments with a report and finds their runs, `run_groups.py` keeps runs with different settings apart, `trial.py` says when numbers are not results yet, `sources.py` warns when the runs come from different processors or versions; `tables.py` writes CSV and Markdown (a mean with its interval in `interval_cells.py`), `figures.py` PNG and PDF, and `origin.py` the file beside them that names the runs; `style.mplstyle` and `looks.py` hold the style and the look of each tier. `exp1.py` puts Experiment 1 together: its tables in `exp1_tables.py`, the comparison with S0 in `exp1_paired.py` (`paired_table.py` is for every experiment with p values), F-1 in `curve_figure.py`, F-2 in `participation_figure.py`, F-3 in `station_score_figure.py`; `exp2.py` does the same for Experiment 2, with its tables in `exp2_tables.py` and the heat maps F-4 in `grid_figure.py` |
| `src/ambagai/experiments/completeness.py`, `src/ambagai/experiments/completeness_text.py`, `src/ambagai/experiments/completeness_events.py`, `src/ambagai/experiments/pairing.py`, `src/ambagai/logging/shared_conditions.py`, `src/ambagai/reporting/checked.py`, `src/ambagai/reporting/run_table.py` | is an experiment complete (M6): `completeness.py` looks at every planned run, `completeness_text.py` says what was found and what to do, `completeness_events.py` logs it; `pairing.py` compares what runs of one seed must share, with the codes from `shared_conditions.py`; `checked.py` puts the check before every report; `run_table.py` writes one row per run |
| `src/ambagai/reporting/exp3.py`, `src/ambagai/reporting/exp3_compared.py`, `src/ambagai/reporting/exp3_tables.py`, `src/ambagai/reporting/run_pairs.py`, `src/ambagai/reporting/tau_times.py`, `src/ambagai/reporting/compared_figures.py`, `src/ambagai/reporting/sweep_figures.py` | the report of Experiment 3 (M6): `exp3.py` writes it, `exp3_compared.py` makes the comparison behind it, which the sensitivity runs (M8) share, its tables in `exp3_tables.py`; `run_pairs.py` stops it when the two runs of a pair did not meet the same conditions, `tau_times.py` says when each run reached tau or why that is open; F-1 to F-3 with both approaches in `compared_figures.py`, F-5 and F-6 in `sweep_figures.py` |
| `src/ambagai/reporting/sensitivity.py`, `src/ambagai/reporting/late_table.py` | the report of a sensitivity variant (M8): the four tables of Experiment 3 from the same comparison, and how often selected stations were late in the two variants with changing speeds |
| `src/ambagai/study/__init__.py`, `src/ambagai/study/remake.py`, `src/ambagai/study/remake_text.py`, `src/ambagai/study/extent.py`, `src/ambagai/study/events.py` | Experiments 1 to 3 together (M7), and the sensitivity runs once they are begun (M8): `remake.py` makes every result again from the runs (`ambagai results all`), with tau and the choice of Experiment 2 in between, `remake_text.py` says what became of each experiment, `extent.py` how much of the study that covers, `events.py` logs it |
| `src/ambagai/study/verify.py`, `src/ambagai/study/verify_text.py`, `src/ambagai/study/compare.py`, `src/ambagai/study/file_values.py`, `src/ambagai/study/second_count.py`, `src/ambagai/study/origin_check.py`, `src/ambagai/study/code_versions.py` | do the results match their runs (M7, `ambagai results verify`): `verify.py` makes them again in a folder that is thrown away and asks the others, `compare.py` names every difference, `file_values.py` reads each kind of file, `second_count.py` averages the main numbers straight from the summaries, `origin_check.py` asks for a clean checkout and the frozen settings, `code_versions.py` whether one version of the code made all runs, `verify_text.py` says what was found |
| `configs/` | `configs/base.yaml` holds every default; `configs/data/`, `configs/scenarios/`, `configs/mechanisms/`, `configs/models/` are fragments merged through `extends`; `configs/experiments/` has the 16 experiment overlays |
| `tests/` | pytest suite, one file per module or behaviour; `tests/small_dataset.py` builds a small made-up dataset, so whole runs are tested without partner data |

Notebooks, the only entry points that are executed rather than imported:
`notebooks/00-workspace-check.ipynb` (environment sanity), `notebooks/01-lrd-eda.ipynb` (the
exploratory analysis).

Tooling lives under `scripts/`, one row per script in `scripts/README.md` with its preconditions and
whether it needs the network or LaTeX. The three a reader runs directly are
`scripts/setup_git_hooks.py` (points `core.hooksPath` at the committed hooks in `scripts/git-hooks/`, tested by
`tests/test_git_hooks.py`),
`scripts/setup_notebook_filters.py` (registers the output-stripping filter, tested by
`tests/test_notebook_filter.py`) and
`scripts/selftest_gates.py` (feeds each checker a fixture it must reject).
`scripts/measure_round_noise.py` reproduces the lateness table in `docs/thesis-additions/noisy-sensitivity-run.md`
and needs a data build. `scripts/measure_overfitting.py` reproduces the comparison of training and validation scores in
`docs/thesis-additions/tuning-results.md` and needs one too. `scripts/compare_participation.py` reproduces the
tables on who takes part under each selection mechanism in `docs/mechanism_review.md`; it needs a data build as well.

## Worked traces

**A parameter the simulation will consume.** `docs/spec/sections/07-parameters.tex` defines it, its
name is registered in `docs/spec/glossary.yml`, and the code that reads it will key off that name.
`make spec-check` is the check that can disprove a reading, and what it cannot cover is the whole
comparison: it compares four policy-family names, not entities, and it reports `skipped` while
`src/ambagai_eda/federation/policies.py` is absent, which it currently is. A green `spec-check` here
means the glossary parses, not that names agree.

**The demand level.** `configs/base.yaml` sets the rule (`labels.*`) and the split (`splits.*`);
`compute_labels()` in `src/ambagai/data/labels.py` applies it and `ambagai data build` writes
`data/processed/labelled.parquet`. `notebooks/01-lrd-eda.ipynb` reads that file through
`src/ambagai_eda/eda/load.py`, labels the table again with the same function and stops when a count
differs from `ambagai data report`. `tests/test_data_labels.py` pins the thresholds. What no check
covers is whether the written reading under a table still fits after the data changes.

**A PDF entering the library.** The naming rule and the category list are in `docs/README.md`; the
one hand-written row goes into `docs/literature/method/04-included.csv`; the procedure and the order
are recorded beside `docs/literature/method/01-method.md`; `make literature-check` fails if any layer
is left behind, and prints the phrase the method record needs when a count moved.
What it cannot cover is eligibility — it proves the record is consistent, not that the work belongs
in the review.

**A notebook change before a commit.** `make eda` replaces the one render,
`runs/eda-snapshots/01-lrd-eda.pdf` (git-ignored), `make notebooks` judges the form git would store, and
`.github/workflows/notebooks.yml` repeats that check on a push. What it cannot cover: whether the
numbers in the run are right, only that the committed file has no outputs.

## Boundaries and pitfalls

- **Tests cover the M0 scaffold only.** `make check` is the gate — `lint`, `typecheck`, `test`,
  `selftest`, `spec-check`, `spec-audit`, `notebooks`, `literature-check`, `map-check` — and `make test` runs
  pytest over `tests/` (config, derived values, registry, CLI, `.gitignore`). `tests/test_eda.py` covers the
  notebook's functions on made-up tables; `src/ambagai_eda/data/` is still covered only by lint. `scripts/selftest_gates.py` tests the checkers themselves, not the analysis.
- **`make spec-audit` skips without `latexmk`.** It prints a notice and `make check` still passes,
  so a green run on a machine without a LaTeX distribution has not audited the specification PDF.
- **The simulation is scaffolded, not implemented.** `src/ambagai/` holds the M0 config layer and
  CLI skeleton plus docstring-only stubs for data, availability, timing, models, training,
  selection, engine, metrics, stats, experiments, logging and reporting; `configs/` holds the M0
  defaults and overlays. `docs/plan/` says when each stub is filled; `docs/spec/` remains the
  contract. The default engine is Flower, with native and NVFlare selectable through `engine.name`.
- **`spec-check` still looks for the old policy module.** `scripts/check_glossary.py` looks for
  `src/ambagai_eda/federation/policies.py`, which is absent; the simulation lives in `src/ambagai/`,
  so the check reports `skipped` until a later milestone points it at the selection registry. A green
  `spec-check` here means the glossary parses only.
- **CSV files are ignored repository-wide, by extension, except committed reference inputs and named
  result tables.** `.gitignore` excludes CSV files, then re-includes `data/reference/` and `results/`,
  which is why the method logs and planned reference CSVs are tracked while a CSV written anywhere
  else (including `data/raw/` and `runs/`) is silently untracked. Read the ignored listing before
  committing anything tabular outside those folders.
- **`runs_dir(*parts)` returns and creates a directory.** Passing a filename as one of the parts
  creates a directory named after that file rather than a path to it; join the filename onto the
  returned directory instead.
- **`docs/literature/method/` and `docs/literature/methods/` are two different folders.** The
  singular one holds the method record and its logs; the plural one holds PDFs, under
  `docs/literature/methods/pdf/`.
- **Notebook outputs are stripped by a per-clone git filter.** The filter is registered by
  `scripts/setup_notebook_filters.py`, once per clone; a clone that skipped it can stage a notebook
  with outputs, which is why `make notebooks` judges the stored form separately.
- **`data/raw/` is partner data and is not in a clone.** The workbooks are git-ignored and described
  by `data/lrd-manifest.json`, which is committed; the manifest is the record, not the data.

## Documents this map covers

`AGENTS.md`, `README.md`, `docs/README.md`, `docs/run-experiments.md`, `docs/windows-setup.md`, `docs/spec/README.md`, `notebooks/README.md`,
`scripts/README.md`, `docs/decisions.md`, `docs/mechanism_review.md`, `docs/literature/method/01-method.md`,
`docs/literature/method/02-adding-a-reference.md`, `docs/plan/README.md`, `docs/plan/00-agent-brief.md`,
`docs/plan/01-thesis-summary.md`, `docs/plan/02-architecture.md`, `docs/plan/03-tech-stack-and-repo-layout.md`,
`docs/plan/04-config-reference.md`, `docs/plan/05-data-pipeline.md`, `docs/plan/06-availability-and-timing.md`,
`docs/plan/07-selection-and-aggregation.md`, `docs/plan/08-models-and-training.md`, `docs/plan/09-fl-engine.md`,
`docs/plan/10-evaluation-metrics-statistics.md`, `docs/plan/11-experiments.md`,
`docs/plan/12-logging-outputs-reporting.md`, `docs/plan/13-milestones-and-checkpoints.md`,
`docs/plan/14-todos.md`, `docs/plan/15-assumptions-and-open-questions.md`, `docs/plan/16-traceability.md`,
`docs/plan/agent-prompt.md`, `docs/plan/review-2026-12-25.md`,
`docs/plan/reference/data-check-scripts/README.md`, `docs/thesis-additions/README.md`,
`docs/thesis-additions/noisy-sensitivity-run.md`, `docs/thesis-additions/class-weighted-loss.md`,
`docs/thesis-additions/tier-scores.md`, `docs/thesis-additions/tuning-results.md`,
`docs/thesis-additions/paired-tests.md`, `docs/thesis-additions/validation-checks.md`,
`docs/thesis-additions/mechanism-review.md`, `docs/thesis-additions/experiment-2-three-mechanisms.md`, and the frozen one-off analysis kept as evidence at
`docs/literature/snapshots/matrix-vs-rrl-2026-11-26/report.md`. Build inputs:
`pyproject.toml`, `uv.lock`, `.python-version`, `.gitignore`.