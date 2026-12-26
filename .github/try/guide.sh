# Runs the guide's commands in Git Bash and prints the exit status of each.
here="$GITHUB_WORKSPACE/.github/try"
links="$(cygpath "$LOCALAPPDATA")/Microsoft/WinGet/Links"
# A groupmate's computer has no Python of its own.
PATH="$links:$(echo "$PATH" | tr ':' '\n' | grep -vi python | paste -sd:)"; export PATH
t() { echo; echo "##### $*"; "$@"; echo "----- exit $?"; }
which -a python3 python uv make
cd ~ || exit
t git clone -c core.longpaths=true https://github.com/Operator-Syn/federated-learning.git
cd federated-learning || exit
t git status --short
t git config --get core.longpaths
t uv sync --locked --extra dev
t uv run python scripts/setup_git_hooks.py
t uv run python scripts/setup_notebook_filters.py
t uv run python -m ipykernel install --prefix .venv --name ambagai --display-name "Python (AmbagAI)"
t uv run jupyter kernelspec list
ls .venv/Scripts/py*
git config user.name try; git config user.email try@example.invalid
echo "# A commit on a computer with no Python"
git switch -q -c try-commit; echo >> docs/mechanism_review.md; git add docs/mechanism_review.md
t git commit -m "try"
t uv run git commit -m "try inside uv run"
git log -1 --oneline
t uv python install 3.13 --default
t uv python update-shell
ls ~/.local/bin
export PATH="$HOME/.local/bin:$PATH"; which -a python3
echo >> docs/mechanism_review.md; git add docs/mechanism_review.md
t git commit -m "try with python3"
t git push --dry-run origin HEAD:refs/heads/main
git log -2 --oneline
echo "# The checks of make check, one by one"
t uv run ruff check .
t uv run basedpyright
t uv run python scripts/selftest_gates.py
t uv run python scripts/check_glossary.py
t uv run python scripts/check_notebook_outputs.py --stored-form
t uv run python scripts/check_literature_method.py
echo "# Before the data is there"
t uv run ambagai data build
t uv run ambagai run --config configs/experiments/exp1.yaml --seed 0 --set availability.scenario=S2 --set engine.name=native
echo "# Made-up data"
uv run python "$here/made_up.py" "$(cygpath -w ~)\\dataset-folder"
t mkdir -p data/raw
t cp -r /c/Users/runneradmin/dataset-folder data/raw/lrd
ls data/raw/lrd
uv run python "$here/made_up_manifest.py"
t uv run ambagai data build --set data.medicine_groups_file=data/raw/groups.csv
uv run python "$here/mark_checks.py"
t uv run ambagai data report --set data.medicine_groups_file=data/raw/groups.csv
t uv run ambagai run --config configs/experiments/exp1.yaml --seed 0 --set availability.scenario=S2 --set data.medicine_groups_file=data/raw/groups.csv
t uv run ambagai run --config configs/experiments/exp1.yaml --seed 0 --set availability.scenario=S2 --set engine.name=native --set data.medicine_groups_file=data/raw/groups.csv
find runs -type f | head -30
t git status --short
echo "# Notebooks"
export MPLBACKEND=Agg
uv run --frozen jupyter nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=ambagai --stdout notebooks/00-workspace-check.ipynb > /dev/null; echo "nbconvert exit $?"
unset MPLBACKEND
uv run jupyter lab --notebook-dir=notebooks --no-browser --port 8899 --IdentityProvider.token=x > ~/lab.log 2>&1 &
for i in $(seq 30); do curl -s "http://localhost:8899/api/kernelspecs?token=x" -o ~/k.json && break; sleep 2; done
head -c 600 ~/k.json; echo; head -20 ~/lab.log
taskkill //F //IM jupyter-lab.exe > /dev/null 2>&1
echo done
