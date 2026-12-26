# Runs the guide's commands in Git Bash, in the guide's order, and prints each exit status.
here="$GITHUB_WORKSPACE/.github/try"
export UV_PYTHON_PREFERENCE=only-managed   # the runner has Pythons that a groupmate's computer has not
t() { echo; echo "##### $*"; "$@"; echo "----- exit $?"; }
# What a newly opened Git Bash gets: Git's own folders, then the computer's Path, then the user's.
reopen() {
  local win
  win=$(powershell -NoProfile -Command "[Environment]::GetEnvironmentVariable('Path','Machine') + ';' + [Environment]::GetEnvironmentVariable('Path','User')" | tr -d '\r')
  PATH="/ucrt64/bin:/usr/bin:$(cygpath -u -p "$win" | tr ':' '\n' | grep -i 'windows/system32\|windowsapps\|winget\|\.local\|Git/' | paste -sd:)"
  export PATH
}
reopen; echo "$PATH"; which -a python3 uv make
t uv python install 3.13 --default
t uv python update-shell
reopen; echo "$PATH"; which -a python3 python
t python3 --version
cd ~ || exit
echo "# A failed plain clone, then the right one"
t git clone -q https://github.com/Operator-Syn/federated-learning.git
t rm -rf federated-learning
t git clone -q -c core.longpaths=true https://github.com/Operator-Syn/federated-learning.git
cd federated-learning || exit
t git status --short
uv sync --locked --extra dev > ~/sync.log 2>&1; echo "sync exit $?"; grep -v "^ + \|Download" ~/sync.log | tail -8
.venv/Scripts/python.exe - <<'P'
import os
paths = [os.path.join(d, f) for d, _, fs in os.walk(os.getcwd()) for f in fs]
print("longest paths:", *sorted(((len(p), p) for p in paths), reverse=True)[:5], sep="\n")
print("inside .venv:", max(len(p) for p in paths if ".venv" in p))
P
t uv run python scripts/setup_git_hooks.py
t uv run python scripts/setup_notebook_filters.py
t uv run python -m ipykernel install --prefix .venv --name ambagai --display-name "Python (AmbagAI)"
echo "# Data"
t uv run ambagai data build
uv run python "$here/made_up.py" "$(cygpath -w ~)\\dataset-folder"
t mkdir -p data/raw
t cp -r /c/Users/runneradmin/dataset-folder data/raw/lrd
t uv run ambagai data build
uv run python "$here/made_up_manifest.py"
groups=(--set data.medicine_groups_file=data/raw/groups.csv)
echo "# Excel has a workbook open"
printf x > 'data/raw/lrd/~$Med A 10mg.xlsx'
t uv run ambagai data build "${groups[@]}" 2>&1 | head -6
rm 'data/raw/lrd/~$Med A 10mg.xlsx'
echo "# The folder copied twice"
cp -r ~/dataset-folder data/raw/lrd
t uv run ambagai data build "${groups[@]}" 2>&1 | head -6
rm -rf data/raw/lrd/dataset-folder
t uv run ambagai data build "${groups[@]}" 2>&1 | head -4
uv run python "$here/mark_checks.py"
t uv run ambagai data report "${groups[@]}"
t uv run ambagai run --config configs/experiments/exp1.yaml --seed 0 --set availability.scenario=S2 "${groups[@]}"
t uv run ambagai run --config configs/experiments/exp1.yaml --seed 0 --set availability.scenario=S2 --set engine.name=native "${groups[@]}"
t uv run ambagai run --config configs/experiments/exp1.yaml --seed 0 --set availability.scenario=S2 --set engine.name=native "${groups[@]}"
cat runs/exp1/*/seed_0/log.txt | head -5
cd ~; t uv run ambagai data build; cd - || exit
git checkout -q data/lrd-manifest.json; rm data/raw/groups.csv
echo "# Tests and checks"
mv data/raw ~/raw-away; uv run pytest -q > ~/pytest.log 2>&1; echo "pytest exit $?"; tail -4 ~/pytest.log; mv ~/raw-away data/raw
t uv run ruff check .
t uv run basedpyright
t uv run python scripts/selftest_gates.py
t uv run python scripts/check_glossary.py
t uv run python scripts/check_notebook_outputs.py --stored-form
uv run python scripts/check_literature_method.py > ~/lit.log 2>&1; echo "literature exit $?"
t make check
echo "# Commit"
git switch -q -c try-commit; echo >> docs/mechanism_review.md; git add docs/mechanism_review.md
t git commit -m "try"
git config --global user.name "Try"; git config --global user.email try@example.invalid
t git commit -m "try"
echo "# The push guard"
echo "refs/heads/x 1 refs/heads/main 2" | python3 scripts/git-hooks/pre-push; echo "exit $?"
echo "# Notebooks"
MPLBACKEND=Agg uv run --frozen jupyter nbconvert --to notebook --execute --stdout notebooks/00-workspace-check.ipynb > /dev/null 2> ~/nb.log; echo "check notebook exit $?"
uv run jupyter nbconvert --to html --execute notebooks/01-lrd-eda.ipynb --output-dir runs/01-lrd-eda > ~/eda.log 2>&1; echo "eda exit $?"; tail -5 ~/eda.log | cut -c1-300
echo "# A fresh clone that keeps the dataset folder"
cd ~; t mv federated-learning old-clone
git clone -q -c core.longpaths=true https://github.com/Operator-Syn/federated-learning.git; mkdir -p federated-learning/data/raw
t mv old-clone/data/raw/lrd federated-learning/data/raw/
ls federated-learning/data/raw/lrd
t rm -rf old-clone; ls -d old-clone
