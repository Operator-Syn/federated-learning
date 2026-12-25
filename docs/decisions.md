# Decisions

This log records each decision with the date, what was decided, who decided it, and the supporting runs. Entries are added in date order as decisions are made.

## 2026-12-25: Build target is the existing public repository

- **Date:** 2026-12-25
- **Decision:** Build in the existing public `Operator-Syn/federated-learning` repository instead of creating a new private `thesis-fl-sim` repository. This overrides plan T-SETUP-01 and rule 4 of the plan rules; the partner-data rule still excludes `data/raw/`, `runs/` and station names from the public repository.
- **Decided by:** Yash
- **Supporting runs:** none (scaffold)

## 2026-12-25: Python 3.13 for the scaffold

- **Date:** 2026-12-25
- **Decision:** The scaffold uses Python 3.13, the interpreter pinned by the existing repository, while the plan names Python 3.11.
- **Decided by:** Existing repository pin, recorded for Yash
- **Supporting runs:** none (scaffold)

## 2026-12-25: Public plan copy redacts station names

- **Date:** 2026-12-25
- **Decision:** The `docs/plan/` copy in the public repository redacts station names. Named examples become generic descriptions, and `docs/plan/reference/data-check-outputs/station_zero_share.txt` labels the ten station rows `station_01` to `station_10` in file order. Partner identifiers found in the reference scripts are removed as well.
- **Decided by:** Gil, under the AGENTS.md partner-data rule
- **Supporting runs:** none (scaffold)

## 2026-12-25: Implementation options stay modular

- **Date:** 2026-12-25
- **Decision:** Every implementation choice the thesis leaves open (selection mechanism, model, engine, timing option, availability scenario, label series, feature scaling, deadline rule) stays modular: one module plus one registry entry per option, chosen by config.
- **Decided by:** Yash
- **Supporting runs:** none (scaffold)

## 2026-12-25: Flower is the default FL engine, with native and NVIDIA FLARE as switches

- **Date:** 2026-12-25
- **Decision:** Flower (`flwr[simulation]`) is the default engine. The native PyTorch/NumPy engine and NVIDIA FLARE (`nvflare`) remain selectable engines behind the same `engine.name` config switch. This overrides the plan default (`engine.name: native`) and the native-first default in plan question Q13.
- **Rationale:** The contribution is the inclusion-aware selection algorithm for intermittent connectivity, not the FL framework. The framework is an implementation convenience; selection, availability, timing, training and metrics stay framework-free, and engines are adapters behind the same interfaces.
- **Decided by:** Yash
- **Supporting runs:** none (scaffold; M0 registers the engine options only)

## 2026-12-25: Project and simulation package renamed to AmbagAI

- **Date:** 2026-12-25
- **Decision:** The project, simulation package and CLI are named AmbagAI: package `src/ambagai/`, command `ambagai`, distribution name `AmbagAI`, config environment variable `AMBAGAI_CONFIG_DIR`. This supersedes the plan's provisional `fedsurge` name and the old `fl-thesis` distribution name. The README displays `AmbagAI` as the project title before the thesis title, which stays verbatim from the thesis paper. The existing `src/fl_thesis` EDA helpers and notebook kernelspec remain repository infrastructure.
- **Decided by:** Yash
- **Supporting runs:** none (rename before M1)

Entries for later milestones are added in the same format when decisions are made.
