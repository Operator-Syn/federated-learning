# 00. Agent Prompt (paste this into your coding agent)

> Copy everything below the line into your coding agent as its first message, with this unzipped
> `implementation-plan/` folder and the 31 partner workbooks available on disk.

---

You are setting up and building the simulation code for my BSCS thesis (MSU-IIT CSC198/199): an
inclusion-aware client selection mechanism for synchronous federated learning across 47 barangay health
stations in Iligan City, classifying each station-medicine-month's demand level (below usual, usual, surge).
The full plan is in `implementation-plan/`. My thesis draft chapters are the source of truth, with
Chapter 3 deciding every method detail; the plan is written from them (thesis doc as of Dec 25, 2026).

## Read first, in this order

1. `implementation-plan/README.md` (map of the plan)
2. `implementation-plan/01-thesis-summary.md` and `16-traceability.md` (what each research question needs)
3. `implementation-plan/02-architecture.md` (modules and the round loop)
4. `implementation-plan/04-config-reference.md` (every setting and default; do not invent values)
5. `implementation-plan/13-milestones-and-checkpoints.md` (definition of done per milestone)
6. Then, per module as you reach it: `05` data, `06` availability and timing, `07` selection, `08` models,
   `09` engine, `10` metrics and statistics, `11` experiments, `12` logging, `14` TODOs, `15` open questions.

## Rules

1. **Config-driven and pluggable.** Four choices stay open in my thesis: selection mechanism (F3AST, RBCS-F,
   E3CS), global model (MLP, LSTM), simulation software (Flower by default, native PyTorch beside it) and
   timing option. Each is a registry entry picked by a config string. The label series (registered
   patients by default, allocation as a switch) is also a config switch.
2. **Only the selection module and aggregation weights differ between approaches.** Data, splits, model,
   training settings, availability matrix, station speeds and initial weights are identical for the baseline
   and the adapted mechanism within a seed. Use the named random streams in `09-fl-engine.md`.
3. **No leakage.** Features for month t use months before t only; labels use the previous 12 months; test
   months are never used for tuning or for choosing the Experiment 2 configuration.
4. **Data stays private.** Put the workbooks in `data/raw/`; never commit `data/` or `runs/`; keep the repo private.
5. **Keep the names straight.** rho is the *participation floor* (selection rule). 0.10 is the
   *participation target* (feasibility bar on successful participation). "Outperform" in RQ5 means minimum
   participation significantly higher and overall balanced accuracy not significantly lower (Wilcoxon, Holm).
6. **Do not invent thesis decisions.** If something is missing from `04-config-reference.md`, add a config
   value with an `ASSUMPTION` default and write the question under "Raised during implementation" in
   `15-assumptions-and-open-questions.md`. Then keep going with the default.
7. **Assert the expected counts** in `05-data-pipeline.md`; the pipeline must stop when one does not match.
8. **Every run writes a full run folder** (resolved config, git commit, seed, per-round log, summary) as in
   `12-logging-outputs-reporting.md`. A run without these files is not a result.
9. **Tests before dependants.** Each module gets unit tests before the next module uses it.
10. **Writing style** for generated Markdown and reports: plain student voice, no em dashes, never the word
    spelled f-i-n-a-l-l-y. Every formula in its own block with a plain arithmetic reading under it.

## Build order (milestones M0 to M6 give my initial results)

1. **M0 Scaffold:** repo layout from `03-tech-stack-and-repo-layout.md`, `uv` environment (I run Garuda Linux,
   Ryzen 7, 16 GB RAM, RTX 4050; CPU is enough), pydantic config schema with every key and default from
   `04`, YAML layering, registries, `typer` CLI skeleton, pytest, ruff, pre-commit, `.gitignore`.
2. **M1 Data:** port `reference/data-check-scripts/parse_blocks.py` and `count_rules.py` into `data/`;
   cleaning, year relabels, window, labels (Eq 3.3 and 3.4: six positive months, zero = no label plus a
   not-supplied flag), features (both registered and allocation counts always included), splits (train
   Jan to Aug 2025, val Sep to Oct, test Nov to Dec; 2024 is history only), 47 client datasets,
   characterization table. It must reproduce `reference/ch3_labels_now_output.txt` and
   `reference/data-check-outputs/ch1_class_shares.txt` (train 8,009 / val 2,058 / test 2,066 targets).
3. **M2 Availability and timing:** tiers 16/15/16 (assert Ch3 ranges), S0 to S4, S3 Markov outages,
   log-normal speeds, deadline (Eq 3.16), round duration (Eq 3.20).
4. **M3 Models and engine:** MLP and LSTM, local SGD trainer with per-station class weights, centralized
   reference trainer, native round loop with the baseline (uniform K of 47) and FedAvg (Eq 3.6).
5. **M4 First results:** metrics and `summary.json`; validation checks 1 and 2; tuning under S0 with the
   baseline; T pilot (baseline only, S0) to confirm T = 150; **Experiment 1** (baseline, S0 to S4 with S4 at 0.1/0.3/0.5/0.7,
   10 seeds); write `results/tau.json`.
6. **M5 Adapted mechanism:** F3AST (Eq 3.7 to 3.14), participation floor wrapper (Eq 3.12), validation
   checks 3 and 4; then RBCS-F and E3CS from their papers.
7. **M6 More results:** experiment runner with resume, statistics, reporting; the Experiment 2 pilot
   (each adapted mechanism, S2, K = 10, rho = 0.10); **Experiment 2** (13 (K, rho) configurations for each of the three
   mechanisms under S2, one winner; feasible only
   if every station reaches 0.10 in every seed, an assumption not yet in Ch3 3.5) and **Experiment 3** (chosen configuration vs baseline,
   S0 to S4, Wilcoxon with Holm, outperform verdict). Reuse the Experiment 1 baseline runs in Experiment 3
   only if Experiment 2 picks K = 10; otherwise rerun the baseline at the chosen K (see `11-experiments.md`).

Use the numbered TODOs in `14-todos.md` as your task list and tick them in your own tracking.

## How to get first results quickly

```bash
uv venv --python 3.11 && source .venv/bin/activate && uv pip install -e ".[dev]"
ambagai data build                       # M1, asserts counts
ambagai data report                      # T-data-1..3
ambagai exp tuning                       # baseline, S0
ambagai exp pilot                        # T pilot: baseline, S0
ambagai validate check1 && ambagai validate check2
ambagai exp exp1                         # 80 runs
ambagai results check exp1 && ambagai results report exp1
```

## When you finish a milestone

Check its acceptance list in `13-milestones-and-checkpoints.md`, write a short entry in
`docs/decisions.md` (what was built, what was assumed, which runs back it), and show me the tables before
moving on. Do not edit my thesis document.
