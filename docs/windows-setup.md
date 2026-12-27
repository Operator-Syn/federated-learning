# Setting up on Windows

From nothing to a first run. Do the steps in order; after step 1, every command goes into **Git Bash**.

Tried on 26 December 2026 on a Windows computer of GitHub, set up like a new one, with made-up workbooks, because
the partner's stay off GitHub. The last section lists what could not be tried there.

## 1. Install Git and uv

Open PowerShell and run:

```powershell
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
```

Close PowerShell and open **Git Bash** from the Start menu. Then install Python with uv:

```bash
uv python install 3.13 --default
uv python update-shell
```

The project's Python comes with step 3 anyway. This one is for the Git hooks, which look for a program
called `python3`; without it every commit stops. uv prints a warning that `--default` is experimental; it can
be ignored. Close Git Bash and open it again, so that it finds the new program. `python3 --version` should answer
`Python 3.13` and a number.

## 2. Clone

```bash
cd ~
git clone -c core.longpaths=true https://github.com/Operator-Syn/federated-learning.git
cd federated-learning
```

Keep the `-c core.longpaths=true`. Windows allows 260 characters for a full path by default, three papers go
past that in a normal user folder, and Git then stops the clone. The setting holds for this clone only.

Run every command below from this `federated-learning` folder.

## 3. Install the environment

```bash
uv sync --locked --extra dev
```

It installs the exact package versions in `uv.lock` into `.venv`. The clone and the environment take about 2 GB
together. Run it again after a `git pull` that changes `uv.lock`.

## 4. Set up the hooks and the notebooks

Once per clone:

```bash
uv run python scripts/setup_git_hooks.py
uv run python scripts/setup_notebook_filters.py
uv run python -m ipykernel install --prefix .venv --name ambagai --display-name "Python (AmbagAI)"
```

The first checks the code at each commit and refuses a push to `main`. The second keeps notebook outputs out of
Git. The third adds the notebook kernel. To open the notebooks:

```bash
uv run jupyter lab --notebook-dir=notebooks
```

Pick the kernel **Python (AmbagAI)**. Ctrl+C in Git Bash stops it.
[`notebooks/README.md`](../notebooks/README.md) says what each notebook needs.

## 5. Add the dataset

The workbooks are partner data and are never committed. Ask the repository owner for the dataset folder, then copy
it in; if it came as a `.zip`, extract that first. Git Bash writes `C:\Users\you\Downloads` as `/c/Users/you/Downloads`:

```bash
mkdir -p data/raw
cp -r "/c/Users/you/Downloads/dataset-folder" data/raw/lrd
uv run ambagai data build
uv run ambagai data report
```

`data build` ends with `checks: 48 passed, 0 failed` and some more counts.

## 6. Run the tests

```bash
uv run pytest
```

Some tests are skipped on Windows, each with its reason; none should fail.

Windows has no `make`. Before a commit, these take the place of `make check`:

```bash
uv run ruff check .
uv run basedpyright
uv run pytest -q
uv run python scripts/selftest_gates.py
uv run python scripts/check_glossary.py
uv run python scripts/check_notebook_outputs.py --stored-form
uv run python scripts/check_literature_method.py
```

`make check` also checks the specification PDF where LaTeX is installed.

## 7. First run

```bash
uv run ambagai run --config configs/experiments/exp1.yaml --seed 0 --set availability.scenario=S2 --set engine.name=native
```

It plays 150 rounds and prints the scores and the run folder.

Always add `--set engine.name=native` on Windows. The default engine, Flower, runs its simulation on a package called
Ray, which has no Windows version for Python 3.13. Both engines give the same results on the same computer. To use
Flower on a Windows computer, install WSL (Linux inside Windows), make a separate clone in it and follow the Linux
steps in the [README](../README.md).

A repeat is exact on the same computer. Another processor can round differently, so the final model's code and the
last digits may differ from someone else's.

## If something goes wrong

| What you see | What to do |
|---|---|
| `Filename too long`, then `Clone succeeded, but checkout failed` | The setting in step 2 was missing. Remove the folder with `rm -rf federated-learning` and clone again with the whole line. |
| `invalid path` and the name of a paper | The clone is from before 26 December 2026. See the next section. |
| `uv: command not found` | Close Git Bash and open it again. If it stays, repeat step 1. |
| `Python was not found; run without arguments to install from the Microsoft Store` at a commit | The two `uv python` lines of step 1 are missing. Run them and open Git Bash again. |
| `Author identity unknown` at a commit | Tell Git who you are, once: `git config --global user.name "Your Name"` and `git config --global user.email "you@example.com"`. |
| `smudge filter nbstripout failed` at a `git pull`, and a notebook is gone | The clone was set up before 27 December 2026. Run the four lines under this table. |
| `make: command not found` | Use the commands in step 6. |
| `Failed to spawn: ambagai` | You are in another folder. Go back with `cd ~/federated-learning`. |
| `31 workbook(s) listed in data/lrd-manifest.json are missing` | The dataset folder is not inside `data/raw/`. Repeat step 5. |
| `two workbooks map to medicine` | The folder was copied twice, one inside the other. Remove the inner copy from `data/raw/lrd/`. |
| `engine.name 'flower' cannot be used here` | Add `--set engine.name=native` to the command. |
| `already holds a run and is never overwritten` | That run is done. Move or remove its folder under `runs/` to play it again. |

The warning `LF will be replaced by CRLF` is harmless.

For a pull that stopped at a notebook, from the `federated-learning` folder:

```bash
cp -r notebooks ../my-notebooks
git config filter.nbstripout.smudge cat
git stash -u
git pull
```

The second line is the missing setting. A clone that was set up before 27 December 2026 needs it once, best before
its next pull; then only the second and the last line are needed.

Keep the copy that the first line makes. `git stash -u` puts away the files the pull had half updated and any work
you had not committed, but it drops the outputs of notebooks for good. Do not run `git stash pop`; it would mix the
old files into the new ones. [`notebooks/README.md`](../notebooks/README.md#when-a-pull-stops-at-a-notebook) says how
to get your own files back.

## Clones from before 26 December 2026

Clone afresh instead of updating. Until that day 57 papers had a colon in their file name, which Windows cannot
store, so older clones on Windows are incomplete or carry special settings. The colon is now ` - `, and a test keeps
such names from coming back. Commit and push your own work first, then:

```bash
cd ~
mv federated-learning old-clone
git clone -c core.longpaths=true https://github.com/Operator-Syn/federated-learning.git
mkdir -p federated-learning/data/raw
mv old-clone/data/raw/lrd federated-learning/data/raw/
```

Go on with step 3. The last line moves the dataset folder, with the corrections recorded in it. Your runs are still in
`old-clone/runs/`; remove `old-clone` once you have what you need from it.

## Not tried yet

- `data build` with the partner's workbooks on Windows. With made-up ones every step of it works.
- Installing Git with winget; the computer already had it.
- Flower inside WSL.
- Opening the three longest papers. Some Windows programs cannot open such long paths; if one refuses, copy the
  PDF to a folder with a short path and give it a short name.
