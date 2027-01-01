# Agent rules for AmbagAI

Orient with `.agents/skills/onboarding/SKILL.md` before changing anything.

- **Pull requests only.** Never push to `main`. Push a branch and open a PR.
  `scripts/git-hooks/pre-push` refuses a push to `refs/heads/main` once
  `uv run python scripts/setup_git_hooks.py` has been run in the clone. It is a local
  guard: `--no-verify` skips it.
- **One worktree per task** (`git worktree add ../fl.wt/<task> -b <task>`). Do not edit a
  checkout that holds someone else's uncommitted work, and never reset or clean it.
- **Run `make check` before every commit.** CI runs the same command as the `checks` job.
  It skips the spec audit when `latexmk` is missing, so a green run without LaTeX did not
  audit the PDF.
- **ruff and basedpyright decide on style and types.** `make format` tidies the formatting, and
  `make check` stops at any finding in `src/`, `scripts/` or `tests/`. Every function has typed
  arguments and a typed return, and outside `tests/` a docstring. Repair a finding; a
  `# noqa` or `# type: ignore` names its rule and is the exception.
- **One file per commit.** Stage by path, never `git add -A` or `git add .`.
- **Every part has a diagram and a trace entry.** A pull request that adds a part or changes how one
  works also adds or changes its Mermaid diagram and its row in `docs/plan/16-traceability.md`
  ("When something new is built" there has the steps and the style). What neither the thesis nor the
  original plan has is drawn in yellow and gets an entry in `docs/decisions.md` with its reason.
  `tests/test_diagrams.py` checks that every name in a diagram exists.
- **Every experiment ends ready for the report.** One command, `ambagai results report --experiment <name>`, makes
  its tables and figures from its finished runs: figures as PDF and as PNG at 300 dpi, in the shared style, each with
  the runs behind it, and marked as a trial when it is not the full set. The pull request that adds an experiment also
  adds what it gives to `docs/run-experiments.md` and to `docs/plan/16-traceability.md`.
- **Partner data is never committed.** `data/raw/` is git-ignored; keep partner files, station
  names and anything derived from them out of commits, docs and issues.
- **Clear `PYTHONPATH` in an agent shell.** Run commands as
  `env -u PYTHONPATH -u PYTHONHOME uv run ...`; an inherited value can shadow the project
  environment.
- **Notebook autofix commits do not trigger checks.** The notebook workflow pushes its
  `chore: strip notebook outputs` commit with `GITHUB_TOKEN`, and GitHub does not start
  workflows for such pushes. After it lands, push an empty or real commit yourself so
  `checks` runs on the new head.
- **Modular by option.** Every implementation choice the thesis leaves open (selection
  mechanism, model, engine, timing option, availability scenario, label series, feature
  scaling, deadline rule) is a separate module behind its protocol and selected by config
  through a named registry entry. Add or switch an option by adding one module and one
  registry entry, then choosing its config string; do not branch on an option name inside
  data, training, metrics or engine code.
