"""Small Git repositories for the tests of the hooks and of the notebook filter.

The real git works in them as on a new computer: no personal settings, and no Python on its search
path. That way a test notices when a hook or a filter needs something that a clean clone lacks.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# the project's Python inside the environment: bin/python, or Scripts/python.exe on Windows
PYTHON_IN_ENVIRONMENT = Path(sys.executable).relative_to(sys.prefix)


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


def _find(program: str) -> Path:
    """Return where a program is on this computer."""
    found = shutil.which(program)
    assert found is not None, f"{program} is not installed"
    return Path(found)


def _search_path(programs: Path) -> str:
    """Return a search path with git and no Python.

    Args:
        programs: an empty folder that comes first on the path; a test can add programs to it.

    Returns:
        The value for ``PATH``.
    """
    if sys.platform == "win32":
        # git's own folder holds no Python, and git adds the tools it brings along itself
        return os.pathsep.join([str(programs), str(_find("git").parent)])
    # elsewhere these share their folder with Python, so they are linked one by one
    for program in ("git", "cat"):
        (programs / program).symlink_to(_find(program))
    return str(programs)


def clean_environment(folder: Path) -> Mapping[str, str]:
    """Return the variables git runs with: an author, no personal settings, and no Python.

    Args:
        folder: an empty folder, which gets a ``programs`` folder for the search path.

    Returns:
        The environment variables.
    """
    programs = folder / "programs"
    programs.mkdir()
    person = {"NAME": "Test", "EMAIL": "test@example.invalid"}
    return {
        **{name: value for name, value in os.environ.items() if not name.startswith("GIT_")},
        **{f"GIT_{role}_{k}": v for role in ("AUTHOR", "COMMITTER") for k, v in person.items()},
        "GIT_CONFIG_GLOBAL": str(folder / "no-settings"),
        "PATH": _search_path(programs),
    }


class SmallRepository:
    """A folder with a Git repository, and the ways a test works in it."""

    def __init__(self, root: Path, environment: Mapping[str, str]) -> None:
        """Take a folder; :meth:`start` or :meth:`clone` makes the repository in it.

        Args:
            root: the repository's folder.
            environment: the variables from :func:`clean_environment`.
        """
        self.root = root
        self.environment = environment

    def run(self, *command: str) -> subprocess.CompletedProcess[str]:
        """Run a command in the repository and return what it printed and its exit status."""
        return subprocess.run(
            command,
            cwd=self.root,
            env=self.environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )

    def git(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        """Run git in the repository, whether it works or not."""
        return self.run("git", *arguments)

    def must(self, *arguments: str) -> str:
        """Run git, fail the test if git fails, and return what it printed."""
        result = self.git(*arguments)
        assert result.returncode == 0, result.stderr
        return result.stdout

    def start(self, branch: str = "main") -> None:
        """Make an empty repository.

        Args:
            branch: the name of its first branch.
        """
        self.root.mkdir(parents=True, exist_ok=True)
        self.must("init", "-q", "-b", branch)

    def clone(self, name: str) -> SmallRepository:
        """Clone this repository into a folder beside it.

        Args:
            name: the new folder's name.

        Returns:
            The clone, which pulls from this repository.
        """
        self.must("clone", "-q", ".", f"../{name}")
        return SmallRepository(self.root.parent / name, self.environment)

    def copy_from_project(self, *paths: str) -> None:
        """Copy committed files or folders of the project to the same place here."""
        for path in paths:
            target = self.root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            if (ROOT / path).is_dir():
                shutil.copytree(ROOT / path, target)
            else:
                shutil.copy(ROOT / path, target)

    def write(self, path: str, text: str) -> None:
        """Write a text file, with the same line ends on every system."""
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")

    def commit(self, message: str = "a change") -> None:
        """Commit everything in the folder."""
        self.must("add", "--all")
        self.must("commit", "-q", "-m", message)

    def add_environment(self) -> None:
        """Give the repository the project's environment, as ``uv sync`` does."""
        _link_folder(self.root / ".venv", Path(sys.prefix))

    def python(self, script: str) -> subprocess.CompletedProcess[str]:
        """Run a script of the repository with the project's Python, as ``uv run python`` does."""
        return self.run(str(self.root / ".venv" / PYTHON_IN_ENVIRONMENT), script)
