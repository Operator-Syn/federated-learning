"""The Git hooks work with the project's own Python, so a computer needs no other.

Each test makes a small repository with the committed hooks and lets the real git start them. Git
finds no Python on its search path there, as on a new Windows computer.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from tests.small_repository import SmallRepository, clean_environment

HOOKS = "scripts/git-hooks"
NO_PYTHON = "no Python found"
TO_MAIN = "refusing to push to main"

# The docstring is one of the project's rules for ruff.
DOCSTRING = '"""A module."""\n\n'
CLEAN = DOCSTRING + 'NAME = "station"\n'
UNUSED_IMPORT = DOCSTRING + "import os\n"
BADLY_FORMATTED = DOCSTRING + "NAME = 'station'\n"


class HookedRepository(SmallRepository):
    """A repository on the branch ``topic`` with the committed hooks, and a place to push to."""

    def __init__(self, folder: Path) -> None:
        """Make the repository.

        Args:
            folder: an empty folder.
        """
        super().__init__(folder / "clone", clean_environment(folder))
        self.programs = folder / "programs"
        self.start("topic")
        # the project's rules for ruff come along; the formatting check looks in src and tests
        self.copy_from_project(HOOKS, "pyproject.toml")
        self.write("src/start.py", CLEAN)
        self.write("tests/start.py", CLEAN)
        self.write(".gitignore", ".venv\n")
        self.commit("start")
        self.must("init", "-q", "--bare", "../remote")
        self.must("config", "core.hooksPath", HOOKS)

    def add_program(self, name: str, *lines: str) -> None:
        """Put a small shell program on the search path.

        Args:
            name: the command.
            *lines: what it runs.
        """
        program = self.programs / name
        program.write_text("\n".join(["#!/bin/sh", *lines, ""]), encoding="utf-8", newline="\n")
        program.chmod(0o755)

    def try_to_commit(self, text: str) -> subprocess.CompletedProcess[str]:
        """Commit a Python file with this text, and return how it went."""
        self.write("src/station.py", text)
        self.must("add", "src/station.py")
        return self.git("commit", "-m", "a change")

    def push(self, refs: str) -> subprocess.CompletedProcess[str]:
        """Push to the other repository, with ``refs`` as in ``git push``."""
        return self.git("push", "../remote", refs)


@pytest.fixture
def bare(tmp_path: Path) -> HookedRepository:
    """Give a repository without the project's environment."""
    return HookedRepository(tmp_path)


@pytest.fixture
def repository(bare: HookedRepository) -> HookedRepository:
    """Give a repository with the project's environment."""
    bare.add_environment()
    return bare


def test_a_clean_commit_goes_through(repository: HookedRepository) -> None:
    """Code without errors can be committed, without a warning."""
    result = repository.try_to_commit(CLEAN)
    assert result.returncode == 0, result.stderr
    assert "WARNING" not in result.stderr


def test_a_lint_error_stops_the_commit(repository: HookedRepository) -> None:
    """An error that ruff finds stops the commit and is shown."""
    result = repository.try_to_commit(UNUSED_IMPORT)
    assert result.returncode != 0
    assert "ruff found errors" in result.stderr and "F401" in result.stderr


def test_formatting_only_warns(repository: HookedRepository) -> None:
    """Untidy formatting is shown and does not stop the commit."""
    result = repository.try_to_commit(BADLY_FORMATTED)
    assert result.returncode == 0, result.stderr
    assert "formatting drift" in result.stderr


@pytest.mark.parametrize("refs", ["topic:main", ":main"], ids=["update", "delete"])
def test_main_cannot_be_pushed(repository: HookedRepository, refs: str) -> None:
    """A push that changes or deletes main is refused."""
    repository.must("push", "--no-verify", "../remote", "topic:main")
    repository.must("commit", "--no-verify", "--allow-empty", "-m", "something new to push")
    result = repository.push(refs)
    assert result.returncode != 0
    assert TO_MAIN in result.stderr


def test_another_branch_can_be_pushed(repository: HookedRepository) -> None:
    """Every other branch can be pushed."""
    result = repository.push("topic:topic")
    assert result.returncode == 0, result.stderr


def test_without_any_python_the_commit_stops(bare: HookedRepository) -> None:
    """A check that cannot run stops the commit and says what to do."""
    result = bare.try_to_commit(CLEAN)
    assert result.returncode != 0
    assert NO_PYTHON in result.stderr and "uv sync" in result.stderr


def test_the_pointer_to_the_store_is_not_taken_for_python(bare: HookedRepository) -> None:
    """The ``python3`` of a new Windows computer, which only names the store, does not count."""
    bare.add_program("python3", "echo 'Python was not found' >&2", "exit 49")
    result = bare.push("topic:topic")
    assert result.returncode != 0
    assert NO_PYTHON in result.stderr


def test_a_push_with_nothing_to_update_goes_through(repository: HookedRepository) -> None:
    """Git sends an empty list when the other side has everything, and that is no error."""
    assert repository.push("topic:topic").returncode == 0
    result = repository.push("topic:topic")
    assert result.returncode == 0, result.stderr


PYTHON = f'"{Path(sys.executable).as_posix()}"'
# Programs named python3 that stand before the real one, as some computers have them
WRAPPERS = {
    "plain": [f'exec {PYTHON} "$@"'],
    "reads the input when tried": ['[ "$1" != -c ] || cat >/dev/null', f'exec {PYTHON} "$@"'],
}


@pytest.mark.parametrize("lines", WRAPPERS.values(), ids=WRAPPERS)
def test_the_python_of_the_computer_is_the_second_choice(
    bare: HookedRepository, lines: list[str]
) -> None:
    """Without the project's environment the computer's own Python runs the checks."""
    bare.add_program("python3", *lines)
    assert TO_MAIN in bare.push("topic:main").stderr
    result = bare.push("topic:topic")
    assert result.returncode == 0, result.stderr


def test_a_lost_list_of_branches_stops_the_push(bare: HookedRepository) -> None:
    """A Python that never passes git's list on cannot let a push to main through."""
    bare.add_program("python3", "cat >/dev/null", f'exec {PYTHON} "$@"')
    result = bare.push("topic:main")
    assert result.returncode != 0
    assert "list of branches did not arrive" in result.stderr
