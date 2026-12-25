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
| Change how the health-centre workbooks are read | `src/fl_thesis/data/lrd.py` | `src/fl_thesis/data/label.py` for the surge label, then `docs/spec/sections/02-entities-domain.tex`, then `make check` |
| Regenerate or extend the exploratory analysis | `notebooks/01-lrd-eda.ipynb` | `src/fl_thesis/data/` and `src/fl_thesis/viz/figures.py`, then `make eda`, then `make notebooks` |
| Change a figure's geometry or its saved output path | `src/fl_thesis/viz/figures.py` | `src/fl_thesis/workspace/paths.py` for where output lands, then `make lint` |
| Add, rename or relocate a PDF in the source library | `docs/README.md` | the record under `docs/literature/method/`, then `make literature-check` |
| Change one of the nine literature search strings | `scripts/literature_search.py` | `docs/literature/method/01-method.md`, then `make literature` — needs network |
| Check a citation against the DOI registries | `scripts/openalex_match.py` | `docs/literature/method/04-included.csv`, then `make literature-match` — needs network |
| Add or change a repository check | `scripts/README.md` | `scripts/selftest_gates.py`, then `make selftest`, then `make check` |
| Set up a fresh clone | `notebooks/README.md` | `scripts/setup_git_hooks.py` and `scripts/setup_notebook_filters.py`, then `make sync` |
| Implement the simulation, client selection or evaluation | `docs/spec/sections/05-policies.tex` | `docs/spec/sections/06-metrics.tex` and `docs/spec/sections/07-parameters.tex`, then read the boundary below: no simulation code exists yet |
| Reproduce the technical specification PDF | `docs/spec/Makefile` | `make spec`, then `make spec-audit` — the audit needs `latexmk` |
| Write or revise a thesis chapter | `thesis/cs_thesis_main.tex` | the chapter's own file under `thesis/chap1/` to `thesis/chap6/` and its bibliography beside it; the definitions it cites come from `docs/spec/sections/` |

## Where the code lives

Each module is small and single-purpose; the package is a `src` layout, so `uv sync` installs it and
the notebooks, scripts and tests import one copy instead of carrying their own.

| Path | Holds |
|---|---|
| `src/fl_thesis/__init__.py` | package marker and shared exports |
| `src/fl_thesis/workspace/__init__.py` | the `workspace` concern, re-exported |
| `src/fl_thesis/workspace/paths.py` | `repo_root()` and `runs_dir()`: where the checkout is and where output goes |
| `src/fl_thesis/runtime/__init__.py` | the `runtime` concern, re-exported |
| `src/fl_thesis/runtime/environment.py` | the interpreter, host and library versions a run is using |
| `src/fl_thesis/data/__init__.py` | the `data` concern, re-exported |
| `src/fl_thesis/data/lrd.py` | reading the Iligan City facility workbooks into a frame |
| `src/fl_thesis/data/label.py` | the surge label: `add_surge_label()`, `label_summary()` |
| `src/fl_thesis/data/synthetic.py` | placeholder inputs for the workspace smoke test, not study data |
| `src/fl_thesis/viz/__init__.py` | the `viz` concern, re-exported |
| `src/fl_thesis/viz/figures.py` | figure geometry and drawing; sets the Agg backend before pyplot |
| `thesis/` | the thesis paper's LaTeX source as exported: the main file `thesis/cs_thesis_main.tex`, the chapters under `thesis/chap1/` to `thesis/chap6/`, `thesis/frontmatter/`, the appendices under `thesis/appA/`, and the class, bibliography style and images beside them. The compiled PDF is not committed |

Notebooks, the only entry points that are executed rather than imported:
`notebooks/00-workspace-check.ipynb` (environment sanity), `notebooks/01-lrd-eda.ipynb` (the
exploratory analysis).

Tooling lives under `scripts/`, one row per script in `scripts/README.md` with its preconditions and
whether it needs the network or LaTeX. The three a reader runs directly are
`scripts/setup_git_hooks.py` (points `core.hooksPath` at the committed hook),
`scripts/setup_notebook_filters.py` (registers the output-stripping filter) and
`scripts/selftest_gates.py` (feeds each checker a fixture it must reject).

## Worked traces

**A parameter the simulation will consume.** `docs/spec/sections/07-parameters.tex` defines it, its
name is registered in `docs/spec/glossary.yml`, and the code that reads it will key off that name.
`make spec-check` is the check that can disprove a reading, and what it cannot cover is the whole
comparison: it compares four policy-family names, not entities, and it reports `skipped` while
`src/fl_thesis/federation/policies.py` is absent, which it currently is. A green `spec-check` here
means the glossary parses, not that names agree.

**The surge label.** `notebooks/01-lrd-eda.ipynb` calls `add_surge_label()` in
`src/fl_thesis/data/label.py`, which reads the frame built by `src/fl_thesis/data/lrd.py`; the rule
itself is stated in `docs/spec/sections/02-entities-domain.tex`. The mechanism that moves with a
change to it is the notebook's saved render, produced by `make eda`, and `make check` keeps the
notebook and the literature logs consistent. What it cannot cover is correctness: no test pins the
label's threshold, so a wrong threshold propagates into every figure and every number without any
gate objecting.

**A PDF entering the library.** The naming rule and the category list are in `docs/README.md`; the
one hand-written row goes into `docs/literature/method/04-included.csv`; the procedure and the order
are recorded beside `docs/literature/method/01-method.md`; `make literature-check` fails if any layer
is left behind, and prints the phrase the method record needs when a count moved.
What it cannot cover is eligibility — it proves the record is consistent, not that the work belongs
in the review.

**A notebook change before a commit.** `make eda` writes a timestamped render under
`notebooks/snapshots/`, `make notebooks` judges the form git would store, and
`.github/workflows/notebooks.yml` repeats that check on a push. What it cannot cover: whether the
numbers in the run are right, only that the committed file has no outputs.

## Boundaries and pitfalls

- **There is no test suite.** `make check` is the gate — `lint`, `selftest`, `spec-check`,
  `spec-audit`, `notebooks`, `literature-check` — and `scripts/selftest_gates.py` tests the checkers
  themselves, not the analysis. A change to `src/fl_thesis/data/` is covered by lint and by whatever
  the notebook renders, and by nothing else.
- **`make spec-audit` skips without `latexmk`.** It prints a notice and `make check` still passes,
  so a green run on a machine without a LaTeX distribution has not audited the specification PDF.
- **No simulation code exists yet.** `src/fl_thesis/federation/` and `src/fl_thesis/evaluation/` are
  named in `README.md` as arriving with the simulation; they are not in the checkout. The
  specification is the contract for what they must do, so read it before writing them.
- **CSV files are ignored repository-wide, by extension.** `.gitignore` excludes CSV files and
  re-includes what sits under `docs/`, which is why the method logs are tracked and a results CSV
  written anywhere else is silently untracked. Read the ignored listing before committing anything
  tabular outside `docs/`.
- **`runs_dir(*parts)` returns and creates a directory.** Passing a filename as one of the parts
  creates a directory named after that file rather than a path to it; join the filename onto the
  returned directory instead.
- **`docs/literature/method/` and `docs/literature/methods/` are two different folders.** The
  singular one holds the method record and its logs; the plural one holds PDFs, under
  `docs/literature/methods/pdf/`.
- **One ruff ignore is dead.** `pyproject.toml` exempts `src/fl_thesis/figures.py` from `E402`; the
  module is `src/fl_thesis/viz/figures.py`, and `ruff check --select E402` on that file is clean, so
  the exemption is guarding nothing.
- **Notebook outputs are stripped by a per-clone git filter.** The filter is registered by
  `scripts/setup_notebook_filters.py`, once per clone; a clone that skipped it can stage a notebook
  with outputs, which is why `make notebooks` judges the stored form separately.
- **`data/raw/` is partner data and is not in a clone.** The workbooks are git-ignored and described
  by `data/lrd-manifest.json`, which is committed; the manifest is the record, not the data.

## Documents this map covers

`README.md`, `docs/README.md`, `docs/spec/README.md`, `notebooks/README.md`, `scripts/README.md`,
`docs/literature/method/01-method.md`, `docs/literature/method/02-adding-a-reference.md`, and the
frozen one-off analysis kept as evidence at
`docs/literature/snapshots/matrix-vs-rrl-2026-11-26/report.md`. Build inputs:
`pyproject.toml`, `uv.lock`, `.python-version`, `.gitignore`.