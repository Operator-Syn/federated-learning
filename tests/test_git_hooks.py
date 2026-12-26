"""The Git hooks work with the project's own Python, so a computer needs no other.

Each test makes a small repository with the committed hooks and lets the real git start them. Git
finds no Python on its search path there, as on a new Windows computer.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HOOKS = Path("scripts/git-hooks")
NO_PYTHON = "no Python found"

CLEAN = 'NAME = "station"\n'
UNUSED_IMPORT = "import os\n"
BADLY_FORMATTED = "NAME = 'station'\n"


def _link_folder(link: Path, target: Path) -> None:
    """Make ``link`` lead to the folder ``target``.

    Args:
        link: where the link goes.
        target: an existing folder.
    """
    if sys.platform == "win32":
        import _winapi

        # Windows lets only administrators make symbolic links, but everyone make junctions
        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def _search_path(programs: Path) -> str:
    """Return a search path with git and no Python.

    Args:
        programs: an empty folder that comes first on the path; a test can add programs to it.

    Returns:
        The value for ``PATH``.
    """
    git = shutil.which("git")
    assert git is not None
    if sys.platform == "win32":
        # git's own folder holds no Python, and git adds the tools of its shell itself
        return os.pathsep.join([str(programs), str(Path(git).parent)])
    # elsewhere git shares its folder with Python, so only git is linked
    (programs / "git").symlink_to(git)
    return str(programs)


class SmallRepository:
    """A repository with the committed hooks, one commit, and a place to push to."""

    def __init__(self, folder: Path) -> None:
        """Make the repository.

        Args:
            folder: an empty folder.
        """
        self.root = folder / "clone"
        self.programs = folder / "programs"
        self.programs.mkdir()
        self.environment = self._environment(folder)
        shutil.copytree(ROOT / HOOKS, self.root / HOOKS)
        shutil.copy(ROOT / "pyproject.toml", self.root)  # the project's rules for ruff
        # the formatting check looks in these folders
        for name in ("src", "tests"):
            (self.root / name).mkdir()
        self.git("init", "-q", "-b", "topic")
        self.git("init", "-q", "--bare", str(folder / "remote"))
        self.git("commit", "-q", "--allow-empty", "-m", "start")
        self.git("config", "core.hooksPath", HOOKS.as_posix())

    def _environment(self, folder: Path) -> Mapping[str, str]:
        """Return the variables git runs with: an author, no personal settings, and no Python."""
        person = {"NAME": "Test", "EMAIL": "test@example.invalid"}
        return {
            **{name: value for name, value in os.environ.items() if not name.startswith("GIT_")},
            **{f"GIT_{role}_{k}": v for role in ("AUTHOR", "COMMITTER") for k, v in person.items()},
            "GIT_CONFIG_GLOBAL": str(folder / "no-settings"),
            "PATH": _search_path(self.programs),
        }

    def git(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        """Run git in the repository and return what it printed and its exit status."""
        return subprocess.run(
            ["git", *arguments],
            cwd=self.root,
            env=self.environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )

    def add_environment(self) -> None:
        """Give the repository the project's environment, as ``uv sync`` does."""
        _link_folder(self.root / ".venv", Path(sys.prefix))

    def add_program(self, name: str, *lines: str) -> None:
        """Put a small shell program on the search path.

        Args:
            name: the command.
            *lines: what it runs.
        """
        program = self.programs / name
        program.write_text("\n".join(["#!/bin/sh", *lines, ""]), newline="\n")
        program.chmod(0o755)

    def commit(self, text: str) -> subprocess.CompletedProcess[str]:
        """Commit a Python file with this text."""
        (self.root / "src" / "station.py").write_text(text, newline="\n")
        self.git("add", "src/station.py")
        return self.git("commit", "-m", "a change")

    def push(self, refs: str) -> subprocess.CompletedProcess[str]:
        """Push to the other repository, with ``refs`` as in ``git push``."""
        return self.git("push", "../remote", refs)


@pytest.fixture
def bare(tmp_path: Path) -> SmallRepository:
    """Give a repository without the project's environment."""
    return SmallRepository(tmp_path)


@pytest.fixture
def repository(bare: SmallRepository) -> SmallRepository:
    """Give a repository with the project's environment."""
    bare.add_environment()
    return bare


def test_a_clean_commit_goes_through(repository: SmallRepository) -> None:
    """Code without errors can be committed, without a warning."""
    result = repository.commit(CLEAN)
    assert result.returncode == 0, result.stderr
    assert "WARNING" not in result.stderr


def test_a_lint_error_stops_the_commit(repository: SmallRepository) -> None:
    """An error that ruff finds stops the commit and is shown."""
    result = repository.commit(UNUSED_IMPORT)
    assert result.returncode != 0
    assert "ruff found errors" in result.stderr and "F401" in result.stderr


def test_formatting_only_warns(repository: SmallRepository) -> None:
    """Untidy formatting is shown and does not stop the commit."""
    result = repository.commit(BADLY_FORMATTED)
    assert result.returncode == 0, result.stderr
    assert "formatting drift" in result.stderr


@pytest.mark.parametrize("refs", ["topic:main", ":main"], ids=["update", "delete"])
def test_main_cannot_be_pushed(repository: SmallRepository, refs: str) -> None:
    """A push that changes or deletes main is refused."""
    repository.git("push", "--no-verify", "../remote", "topic:main")
    repository.git("commit", "--no-verify", "--allow-empty", "-m", "something new to push")
    result = repository.push(refs)
    assert result.returncode != 0
    assert "refusing to push to main" in result.stderr


def test_another_branch_can_be_pushed(repository: SmallRepository) -> None:
    """Every other branch can be pushed."""
    result = repository.push("topic:topic")
    assert result.returncode == 0, result.stderr


def test_without_any_python_the_commit_stops(bare: SmallRepository) -> None:
    """A check that cannot run stops the commit and says what to do."""
    result = bare.commit(CLEAN)
    assert result.returncode != 0
    assert NO_PYTHON in result.stderr and "uv sync" in result.stderr


def test_the_pointer_to_the_store_is_not_taken_for_python(bare: SmallRepository) -> None:
    """The ``python3`` of a new Windows computer, which only names the store, does not count."""
    bare.add_program("python3", "echo 'Python was not found' >&2", "exit 49")
    result = bare.push("topic:topic")
    assert result.returncode != 0
    assert NO_PYTHON in result.stderr


def test_the_python_of_the_computer_is_the_second_choice(bare: SmallRepository) -> None:
    """Without the project's environment the computer's own Python runs the checks."""
    bare.add_program("python3", f'exec "{Path(sys.executable).as_posix()}" "$@"')
    assert "refusing to push to main" in bare.push("topic:main").stderr
    assert bare.push("topic:topic").returncode == 0
