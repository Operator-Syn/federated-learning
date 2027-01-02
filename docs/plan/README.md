# Implementation Plan: Inclusion-Aware Client Selection for Federated Medicine Surge Classification

Plan written on 2026-12-20 and updated on 2026-12-25 to the thesis Google Doc after its Dec 25 alignment
pass (Chapter 1, Chapter 2, Chapter 3, Chapter 4) and the existing data checks in `data-check/`.

**To trace something** (a research question, an equation, a part of the code or a number), start with
[`16-traceability.md`](16-traceability.md): it has an overview diagram and leads to the diagram of every part.

**Start here:** paste `00-agent-brief.md` (same text as `agent-prompt.md`) into your coding agent.

The goal: give a coding agent everything it needs to scaffold a modular, config-driven simulation that
reproduces the thesis methodology, so the team can produce initial results (Experiment 1, a first
Experiment 2 grid and a first Experiment 3 comparison) before the formal schedule starts on January 18, 2027.

## Where the truth lives

1. **The thesis draft chapters (Chapters 1 to 4 in the thesis doc)** are the source of truth, and Chapter 3
   decides every method detail (Yash, Dec 25). Where this plan and the chapters disagree, the chapters win
   and this plan should be corrected.
2. Where Chapter 3 is silent, this plan states an **assumption** (marked `ASSUMPTION`) and makes it a
   config setting so it can be changed without touching code.
3. Where the chapters contradict each other, the plan picks Chapter 3, makes the other reading a config
   value, and lists the conflict in `15-assumptions-and-open-questions.md` for Yash to settle.

## Reading order

| File | What it holds | Read it when |
|---|---|---|
| `00-agent-brief.md` / `agent-prompt.md` | Ready-to-paste prompt: what to read, rules, build order, first results | First, always |
| `01-thesis-summary.md` | What the system is for, the five research questions, objective to module map | Before designing anything |
| `02-architecture.md` | Module map, data flow, the round loop, interfaces between modules | Before writing code |
| `03-tech-stack-and-repo-layout.md` | Python stack, repository tree, environment setup on Garuda Linux | When scaffolding |
| `04-config-reference.md` | Every setting with its default, allowed values and thesis section | Whenever a value is needed |
| `05-data-pipeline.md` | Ingestion, cleaning, relabelling, demand labels, features, splits | Module `data` |
| `06-availability-and-timing.md` | Tiers, scenarios S0 to S4, Markov outages, round time, deadline | Modules `availability`, `timing` |
| `07-selection-and-aggregation.md` | Baseline, F3AST, participation floor, RBCS-F, E3CS, aggregation | Module `selection` |
| `08-models-and-training.md` | MLP, LSTM, class-weighted loss, local training, centralized reference | Module `models`, `training` |
| `09-fl-engine.md` | Native PyTorch engine, Flower adapter, determinism, parallel runs | Module `engine` |
| `10-evaluation-metrics-statistics.md` | Metrics, threshold, confidence intervals, Wilcoxon, Holm | Modules `metrics`, `stats` |
| `11-experiments.md` | Tuning, pilot, validation checks, Experiments 1 to 3, sensitivity, run counts | Module `experiments` |
| `12-logging-outputs-reporting.md` | Log schema, run folders, result tables and figures | Modules `logging`, `reporting` |
| `13-milestones-and-checkpoints.md` | Milestones M0 to M9 with checkpoints and acceptance criteria, aligned to Chapter 4, M10 (real deployment) after them, and M11 (open-source readiness) | Planning and progress checks |
| `14-todos.md` | Numbered TODO checklists per module and milestone | Day-to-day work |
| `15-assumptions-and-open-questions.md` | Every assumption, every chapter conflict, questions for Yash | Before locking any result |
| `16-traceability.md` | The entry page for tracing: overview diagram, a list of all diagrams, what was added to the original plan, and the tables from RQ to Ch3 section, module, config, metric, experiment, output and milestone, and from M11's tasks to Yash's brief | Looking for where something is, why it is there or whether something is missing |
| `reference/` | Label-count script and output; copies of the `data-check` scripts and summary outputs (no raw records) | Porting the data code and regression targets |

## Quick facts (from the chapters)

- 47 barangay health stations (43 barangays, Iligan City) are the clients; 31 LRD medicines in five
  therapeutic groups; January 2024 to December 2025.
- Task: for each station, medicine and month, classify next month's demand level as below usual, usual
  or surge (3 classes). Decision support only.
- Synchronous federated learning; local training is the only privacy measure.
- Availability is simulated (S0 to S4); tiers come from each station's share of months with no allocation.
- Two approaches: availability-blind baseline (FedAvg uniform sampling) and an adapted inclusion-aware
  mechanism (F3AST, RBCS-F or E3CS, not yet chosen) with this study's participation floor rho.
- Labels: registered patients by default (allocation as a switch), six positive months of history, zero months
  unlabelled with a not-supplied flag as input. About 14% surge and 1% below usual.
- Specific objective 4 has three parts: (a) Experiment 1 for RQ3, (b) Experiment 2 for RQ4 (participation
  target 0.10), (c) Experiment 3 for RQ5 (outperform = higher minimum participation, overall BA not lower).
- 10 paired seeds per condition, mean with 95% confidence interval, Wilcoxon signed-rank, Holm correction.

## Formula style

Every formula sits in its own block and is followed by a plain arithmetic reading that uses the same
variables, so a reader with basic maths can follow it.
