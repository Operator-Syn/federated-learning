"""No Python file of the repository escapes ruff or basedpyright without anyone noticing.

Neither tool says anything about a file it leaves out, so a pattern in ``pyproject.toml`` that is
too wide looks like clean code. The pattern "data" once hid ``src/ambagai/data`` that way.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

from tests.test_file_names import committed_files

ROOT = Path(__file__).resolve().parents[1]
# Frozen one-off scripts, kept as evidence and not as maintained code.
FROZEN = ("docs/literature/snapshots/", "docs/plan/")
# basedpyright passes over every folder whose name starts with a dot; ruff does check this one.
HIDDEN = (".agents/",)


def maintained_files(*endings: str) -> set[str]:
    """Return the committed files with one of the endings, without the frozen scripts.

    Args:
        endings: the file endings that count, such as ``.py``.

    Returns:
        The paths from the repository root.
    """
    return {
        path for path in committed_files() if path.endswith(endings) and not path.startswith(FROZEN)
    }


def files_ruff_checks() -> set[str]:
    """Ask ruff which files ``ruff check .`` reads, as paths from the repository root."""
    listed = subprocess.run(
        [sys.executable, "-m", "ruff", "check", ".", "--show-files"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    )
    lines = listed.stdout.decode("utf-8").splitlines()
    return {Path(line).relative_to(ROOT).as_posix() for line in lines if line}


def outside(paths: set[str], folders: list[str]) -> set[str]:
    """Return the paths that are in none of the folders.

    Args:
        paths: paths from the repository root.
        folders: top folders, such as ``src``.
    """
    return {path for path in paths if path.split("/")[0] not in folders}


def test_ruff_checks_every_python_file_and_notebook() -> None:
    """Only the frozen scripts are left out."""
    assert maintained_files(".py", ".pyi", ".ipynb") - files_ruff_checks() == set()


def test_the_formatting_check_covers_every_python_file() -> None:
    """The folders that ``make lint`` gives to ``ruff format`` hold all of them."""
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    folders = re.search(r"^FORMATTED := (.+)$", makefile, re.MULTILINE)
    assert folders is not None
    assert outside(maintained_files(".py", ".pyi"), folders[1].split()) == set()


def test_basedpyright_checks_every_python_file() -> None:
    """Its folders hold all files but the hidden ones, and no setting takes any out again."""
    settings = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    checker = settings["tool"]["basedpyright"]
    missed = outside(maintained_files(".py", ".pyi"), checker["include"])
    assert {path for path in missed if not path.startswith(HIDDEN)} == set()
    assert not {"exclude", "ignore"} & checker.keys()
