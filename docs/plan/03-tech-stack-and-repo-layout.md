# 03. Tech Stack and Repository Layout

## Stack

Named in the chapters: Python, PyTorch (Ch3 3.4.8 custom option, and the ML library behind the models),
Flower and the other frameworks as options (Ch3 3.4.8), pandas and SciPy for statistics (Ch3 3.5.5),
SGD with class-weighted cross-entropy (Ch3 3.4.7). Everything else below is an `ASSUMPTION` chosen for a
small, reproducible research codebase.

| Purpose | Package | Notes |
|---|---|---|
| Language | Python 3.11 | 3.11 or 3.12; pick one and pin it |
| Environment | `uv` (or `venv` + `pip`) | lock file committed |
| Deep learning | `torch` | CPU is enough for the MLP; CUDA optional (RTX 4050 on Yash's laptop) |
| Arrays | `numpy` | `np.random.Generator` with `SeedSequence` for all randomness |
| Tables | `pandas`, `pyarrow` | Parquet for interim and processed data and logs |
| Spreadsheets | `openpyxl` | reads the 31 workbooks (`data_only=True`) |
| Metrics | `scikit-learn` | `balanced_accuracy_score`, `recall_score`, `confusion_matrix`; also the centralized sanity models |
| Statistics | `scipy` (`scipy.stats.wilcoxon`, `t`), `statsmodels` (`multipletests(method="holm")`) | Holm can be hand-written as a cross-check |
| Config | `pydantic` v2 + `PyYAML` | typed schema, validation, defaults; one YAML per experiment |
| CLI | `typer` | `ambagai data build`, `ambagai run`, `ambagai exp exp1`, ... |
| FL framework (default engine) | `flwr[simulation]`, held at 1.47 | only in `engine/flower/`; not imported elsewhere. Its simulation runs on Ray, which has no build for Windows with Python 3.13 |
| Plots | `matplotlib` | one style file; Times New Roman for thesis figures |
| Progress / logs | `rich` or `tqdm`, stdlib `logging` | |
| Parallel seeds | `joblib` or `concurrent.futures.ProcessPoolExecutor` | one process per run; set `torch.set_num_threads(1)` per worker |
| Tests | `pytest`, `hypothesis` (optional) | |
| Quality | `ruff` (lint + format), `basedpyright` (types), own Git hooks | versions fixed in `uv.lock`; `make check` runs both |
| Notebooks | `jupyter` | EDA notebook lives in `notebooks/`, reads processed data only |

Pin exact versions in the lock file at scaffold time. Record `torch`, `numpy` and `flwr` versions in every
run's provenance file.

## Environment setup (Garuda Linux, Arch based)

```bash
sudo pacman -S --needed python git base-devel   # or use uv's managed Python
curl -LsSf https://astral.sh/uv/install.sh | sh  # or: pacman -S uv
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[dev]"            # core + test tools
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

GPU is optional. With 47 clients, about 300 training rows each and a 64/32 MLP, CPU runs in seconds per
round; parallelizing seeds across CPU cores is a bigger speedup than CUDA.

## Repository layout

```
thesis-fl-sim/
  README.md
  pyproject.toml                # deps, extras: dev, nvflare
  uv.lock
  .gitignore                    # data/raw, data/interim, data/processed, runs/, *.xlsx
  .pre-commit-config.yaml
  configs/
    base.yaml                   # every default from 04-config-reference.md
    data/default.yaml
    scenarios/S0.yaml .. S4.yaml
    mechanisms/baseline.yaml f3ast.yaml rbcs_f.yaml e3cs.yaml
    models/mlp.yaml lstm.yaml
    experiments/
      tuning.yaml pilot.yaml
      validation_check1.yaml .. validation_check4.yaml
      exp1.yaml exp2.yaml exp3.yaml
      sensitivity_surge13.yaml sensitivity_surge20.yaml
      sensitivity_random_tiers.yaml sensitivity_deadline_short.yaml sensitivity_deadline_long.yaml
      sensitivity_round_noise_low.yaml sensitivity_round_noise_high.yaml
  data/
    raw/                        # copies of the 31 workbooks (never committed)
    interim/                    # cells.parquet, clean.parquet
    processed/                  # labelled.parquet, features_<hash>.parquet, clients/
    reference/                  # medicine_groups.csv, station_ids.csv, year_rules.yaml (committed, no records)
  src/ambagai/
    __init__.py
    cli.py
    config/       schema.py loader.py registry.py
    data/         ingest.py clean.py relabel.py window.py labels.py features.py splits.py clients.py characterize.py checks.py
    availability/ tiers.py scenarios.py markov.py
    timing/       draws.py round_time.py
    models/       base.py inputs.py mlp.py lstm.py build.py torch_seed.py params.py
    training/     prepared.py stations.py examples.py class_weights.py loss_divisors.py sgd.py local.py saved_state.py centralized.py predict.py
    selection/    base.py baseline.py f3ast.py rbcs_f.py queues.py exchange_time.py e3cs.py chances.py floor.py aggregators.py
    checkpoints/  point_file.py
    engine/       launch.py simulation.py round_steps.py run.py native.py flower_adapter.py flower/ conditions.py rounds.py updates.py training_points.py run_points.py run_identity.py saved_run.py point_events.py evaluate.py measures.py determinism.py seeds.py
    metrics/      participation.py balanced_accuracy.py station_scores.py tier_means.py threshold.py tau_file.py duration.py
    stats/        compare.py pairs.py wilcoxon.py families.py holm.py outperform.py measures.py events.py ci.py robustness.py
    experiments/  planner.py catalog.py capacity.py runner.py run_state.py run_files.py processes.py data_variants.py scores.py bandwidth.py freeze.py plan_events.py adapted_setup.py
                  tuning.py pilot.py validation.py exp1.py exp2/ exp3.py sensitivity.py
    logging/      runlog.py provenance.py summary.py finished_run.py
    reporting/    catalog.py run_groups.py trial.py sources.py tables.py interval_cells.py origin.py figures.py looks.py style.mplstyle
                  exp1.py exp1_tables.py exp1_paired.py paired_table.py curve_figure.py participation_figure.py station_score_figure.py station_means.py
                  exp2.py exp2_tables.py grid_figure.py
                  exp3.py exp3_compared.py exp3_tables.py run_pairs.py tau_times.py compared_figures.py sweep_figures.py
                  sensitivity.py late_table.py robustness.py robustness_tables.py one_change.py same_numbers.py
    study/        remake.py remake_text.py verify.py verify_text.py compare.py file_values.py second_count.py origin_check.py code_versions.py extent.py robustness.py robustness_count.py events.py
    trace/        outputs.py guide.py run_index.py run_lists.py archive.py check.py quoted.py places.py chapter.py check_text.py events.py
    export/       thesis_page.py page.py shown_table.py thesis_look.css
  tests/
    data/ availability/ timing/ selection/ models/ engine/ metrics/ stats/
    fixtures/                   # tiny synthetic workbooks and client sets, no real records
  notebooks/
    01_eda.ipynb                # can absorb the eda-prompt instructions
  runs/                         # run folders (gitignored)
  results/                      # aggregated tables and figures (commit the small CSV/MD/PNG outputs)
    README.md                   # what each of them is for
    run-summaries/              # the list of archived runs; the archives themselves are gitignored
  docs/
    mechanism_review.md         # Objective 1 record (criteria table per mechanism)
    decisions.md                # dated log of choices Yash makes
    thesis-additions/           # write-ups and draft text that may go into the thesis
    plan/                       # copy of this implementation plan
```

## Reusing existing work

`data-check/scripts/` already holds working logic the new package should port, with tests:

| Existing script | Port to | What to keep |
|---|---|---|
| `parse_blocks.py` | `data/ingest.py` | block detection by every "Name of BHS" cell, month from block position, 9-column blocks |
| `count_rules.py` | `data/relabel.py`, `data/window.py`, `data/checks.py` | year relabel table, misspelling map, window, count assertions |
| `ch3_current_rule.py` | `data/checks.py`, `availability/tiers.py` | the current window (Amlodipine 10 mg 2026 band left out) and tier figures |
| `demand_levels.py` | `data/labels.py` | ratio rule; but it labels from allocation with 6 supplied months and the old split, see `15-...md` |
| `noniid.py`, `station_zero_share.py`, `tiers.py` | `data/characterize.py` | per-station characterization |
| `floor_sim.py` | `tests/selection/test_floor_sim_regression.py` | count-based floor behaviour on real shares and tiers |
| `eda-prompt/eda_prompt_2026-12-17.txt` | `notebooks/01_eda.ipynb` | update its label rule and split to the current Ch3 before use |
