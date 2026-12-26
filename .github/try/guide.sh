# Measures the size of a set-up clone, and plays the same run twice on this computer.
here="$GITHUB_WORKSPACE/.github/try"
export PATH="$(cygpath "$LOCALAPPDATA")/Microsoft/WinGet/Links:$PATH" UV_PYTHON_PREFERENCE=only-managed
cd ~ && git clone -q -c core.longpaths=true https://github.com/Operator-Syn/federated-learning.git && cd federated-learning || exit
du -sh .git .
uv sync --locked --extra dev > ~/sync.log 2>&1; echo "sync exit $?"
du -sh .venv "$(cygpath "$LOCALAPPDATA")/uv"; df -h .
uv run python "$here/made_up.py" "$(cygpath -w ~)\\dataset-folder"
mkdir -p data/raw && cp -r "/c/Users/runneradmin/dataset-folder" data/raw/lrd
uv run python "$here/made_up_manifest.py"
groups=(--set data.medicine_groups_file=data/raw/groups.csv)
uv run ambagai data build "${groups[@]}" > /dev/null 2>&1; uv run python "$here/mark_checks.py"
run=(uv run ambagai run --config configs/experiments/exp1.yaml --seed 0 --set availability.scenario=S2 --set engine.name=native "${groups[@]}")
powershell -NoProfile -Command "(Get-CimInstance Win32_Processor).Name"
"${run[@]}"; mv runs runs-first; "${run[@]}"; cat runs/*/*/seed_0/provenance.json | head -40
exit 0
