# Shared by the hooks in this folder: find a Python and run a hook's checks with it.
#
# Git starts every hook with a shell, and Git for Windows brings its own. It brings no Python,
# though, and a new Windows computer has none: its `python3` only opens the Microsoft Store. The
# project's environment always has one, so that one comes first.

# Print the first Python that works: the project's own, then the computer's.
find_python() {
    root=$(git rev-parse --show-toplevel) || return 1
    # .venv/bin is the place on Linux and macOS, .venv/Scripts on Windows
    for candidate in "$root/.venv/bin/python" "$root/.venv/Scripts/python.exe" python3 python; do
        # Run it, because a program with the right name may still not be Python 3. It gets no input:
        # what git sends to the hook is for the checks alone.
        if "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 9))' \
            </dev/null >/dev/null 2>&1; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    return 1
}

# Run a Python file of this folder in place of the hook: run_checks <file> [the hook's arguments]
run_checks() {
    if ! python=$(find_python); then
        echo "git hook BLOCKED: no Python found" >&2
        echo "  run 'uv sync --locked --extra dev' in the repository, then retry" >&2
        exit 1
    fi
    checks=${0%/*}/$1
    shift
    # exec hands over git's input and the exit status
    exec "$python" "$checks" "$@"
}
