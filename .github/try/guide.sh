# Follows the guide on the hooks branch on a computer without a Python of its own.
export UV_PYTHON_PREFERENCE=only-managed
t() { echo; echo "##### $*"; "$@"; echo "----- exit $?"; }
win=$(powershell -NoProfile -Command "[Environment]::GetEnvironmentVariable('Path','Machine') + ';' + [Environment]::GetEnvironmentVariable('Path','User')" | tr -d '\r')
export PATH="/ucrt64/bin:/usr/bin:$(cygpath -u -p "$win" | tr ':' '\n' | grep -i 'windows/system32\|windowsapps\|winget\|Git/' | paste -sd:)"
which -a python3 python uv
cd ~ && git clone -q -b hooks-python-mb6u8y -c core.longpaths=true https://github.com/Operator-Syn/federated-learning.git && cd federated-learning || exit
sed -n 1,2p scripts/setup_git_hooks.py > /dev/null
git config user.name try; git config user.email try@example.invalid
echo "# Hooks on, environment missing"
git config core.hooksPath scripts/git-hooks
echo 'NAME = "station"' > scripts/try_me.py; git add scripts/try_me.py
t git commit -m "without the environment"
uv sync --locked --extra dev > ~/sync.log 2>&1; echo "sync exit $?"
t uv run python scripts/setup_git_hooks.py
t git commit -m "clean code"
echo 'import os' > scripts/try_me.py; git add scripts/try_me.py
t git commit -m "a lint error"
echo "NAME = 'x'" > scripts/try_me.py; git add scripts/try_me.py
t git commit -m "untidy formatting"
git init -q --bare ~/other
t git push -q ~/other HEAD:refs/heads/main
t git push -q ~/other HEAD:refs/heads/topic
mkdir sub && cd sub && t git commit --allow-empty -m "from a folder inside"; cd ..
echo "# From PowerShell"
powershell -NoProfile -Command "git commit --allow-empty -m powershell; exit \$LASTEXITCODE"; echo "exit $?"
echo "# In a second worktree without an environment of its own"
git worktree add -q ../second; cd ../second; t git commit --allow-empty -m "second worktree"
exit 0
