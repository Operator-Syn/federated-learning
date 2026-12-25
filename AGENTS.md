# Agent rules for fl-thesis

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
- **One file per commit.** Stage by path, never `git add -A` or `git add .`.
- **Partner data is never committed.** `data/raw/` is git-ignored; keep partner files, station
  names and anything derived from them out of commits, docs and issues.
- **Clear `PYTHONPATH` in an agent shell.** Run commands as
  `env -u PYTHONPATH -u PYTHONHOME uv run ...`; an inherited value can shadow the project
  environment.
- **Notebook autofix commits do not trigger checks.** The notebook workflow pushes its
  `chore: strip notebook outputs` commit with `GITHUB_TOKEN`, and GitHub does not start
  workflows for such pushes. After it lands, push an empty or real commit yourself so
  `checks` runs on the new head.
