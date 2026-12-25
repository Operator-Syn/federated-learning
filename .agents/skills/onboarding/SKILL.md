---
name: fl-thesis-onboarding
description: "Use when entering, resuming or reviewing work in the fl-thesis repository. Orients from the live checkout and a task-routed map."
---

# Onboarding for the fl-thesis repository

`fl-thesis` is the simulation workspace for an inclusion-aware federated learning study on medicine
surge classification across barangay health centres. This skill gets a reader in cold: confirm the
checkout, read what governs it, route the task through the map, and verify from the code rather than
from prose.

Run the map checker first:

```bash
python3 -B .agents/skills/onboarding/scripts/check_repository_map.py
```

It works from any directory. It confirms this is the right checkout and that every path, document,
module and `make` target the map names still exists.

## 1. Verify scope

The checker exits 2 when the workspace is not this project: `pyproject.toml` missing, or not naming
`fl-thesis`. Treat that as a damaged or partial checkout, not as a different project, and apply no
guidance from this skill until it passes. On exit 1 the map has drifted from the checkout: the
message names the file that moved, and the map is what needs fixing.

## 2. Read the live checkout

```bash
git status --short --branch
git worktree list
git status --short --ignored
```

Uncommitted work and other worktrees belong to whoever left them: preserve them, never reset, clean
or check anything out to tidy up. Note which files already differ from `HEAD` and whether the task
touches any of them. The ignored listing is worth reading on this project, because `runs/`, `data/raw/`
and every untracked `.csv` outside `docs/` are invisible to a clone.

## 3. Read what governs the change

`AGENTS.md` holds the standing repository rules (PR-only, one worktree per task, `make check`, one
file per commit, partner data, and the modular-option convention). Read it first, then the READMEs
in this order:

1. `README.md` — what the study claims, what is implemented, and the four commands that matter.
2. `scripts/README.md` — one row per script and per `make` target, including which ones need the
   network or a LaTeX installation. Read this before touching anything under `scripts/`.
3. `docs/spec/README.md` — the technical specification is the contract: entities, selection
   policies, metric formulas, parameters, conformance. The paper cites its section numbers instead of
   restating definitions, so a definition changes in the spec first.
4. `docs/README.md` — the source-library index and the naming rule for every PDF.
5. `notebooks/README.md` — first-run setup, the kernelspec, and why outputs are stripped.
6. `docs/plan/README.md` — the implementation plan, milestones and checkpoints for the simulation
   build; `docs/decisions.md` records the choices made.

Read the one nearest the files you will change. Where a README and this skill disagree, the README wins.

## 4. Load only what the task needs

Open `references/repository-map.md` and follow the row that matches the task: the governing document
first, then the implementation, then the check the row names. Do not build the spec, run a notebook,
run the searches or fetch anything just to orient; those run when the task calls for them, and two of
them need the network or LaTeX.

## 5. Report before you start

State four facts: the branch and any pre-existing changes, the governing documents you read, the files
you expect to change, and what the checks cannot prove. That last one is not a formality here: the
pytest suite pins the `fedsurge` config and CLI scaffold, not the analysis, so `make check` proves
the logs, notebooks and names are consistent, not that the analysis is right.

## Keeping the map true

Update `references/repository-map.md` in the same change that moves a boundary, a governing document
or an entry point: a renamed module, a new `make` target, a new top-level folder, a new document that
a reader needs. Ordinary implementation changes need no map update — verify those from the live tree.

Keep status out of the map. Test counts, results, dates and open work belong in the checkout or the
issue tracker; a map that carries them is wrong at the next commit.

This skill is tracked with the project, so a clone always has a map that the checker can test.
