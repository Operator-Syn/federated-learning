"""The notebook filter removes outputs on commit and lets every other Git command through.

The clones here are set up with the real ``scripts/setup_notebook_filters.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.small_repository import SmallRepository, clean_environment

NOTEBOOK = "notebooks/00-example.ipynb"
SETUP = "scripts/setup_notebook_filters.py"
OUTPUT = "a printed line"


def notebook(source: str, output: str | None = None) -> str:
    """Return a notebook with one cell.

    Args:
        source: the cell's code.
        output: what the cell printed, if it was run.

    Returns:
        The text of the ``.ipynb`` file.
    """
    printed = {"output_type": "stream", "name": "stdout", "text": [output]}
    cell = {
        "cell_type": "code",
        "id": "0",
        "metadata": {},
        "execution_count": None if output is None else 1,
        "source": [source],
        "outputs": [] if output is None else [printed],
    }
    whole = {"cells": [cell], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    # the form that the filter itself writes, so an unchanged notebook does not look changed
    return json.dumps(whole, indent=1, sort_keys=True) + "\n"


@pytest.fixture
def original(tmp_path: Path) -> SmallRepository:
    """Give the repository that the clones pull from, with one notebook."""
    repository = SmallRepository(tmp_path / "original", clean_environment(tmp_path))
    repository.start()
    repository.copy_from_project(".gitattributes", SETUP, "scripts/nbstripout_safe.py")
    repository.write(".gitignore", ".venv\n")
    # git updates files in the order of their names, so these two come before and after the notebook
    repository.write("a.md", "first\n")
    repository.write("z.md", "first\n")
    repository.write(NOTEBOOK, notebook("1"))
    repository.commit("start")
    return repository


@pytest.fixture
def clone(original: SmallRepository) -> SmallRepository:
    """Give a clone with the project's environment and the filter set up."""
    copy = original.clone("clone")
    copy.add_environment()
    result = copy.python(SETUP)
    assert result.returncode == 0, result.stderr
    return copy


def change_upstream(original: SmallRepository) -> None:
    """Commit a new version of the notebook, and other files around it, for the clone to pull."""
    original.write("a.md", "second\n")
    original.write("b/new.md", "new\n")
    original.write(NOTEBOOK, notebook("2"))
    original.write("z.md", "second\n")
    original.commit("change a notebook")


def assert_up_to_date(clone: SmallRepository) -> None:
    """Check that the clone holds every file of :func:`change_upstream` and nothing is changed."""
    assert (clone.root / NOTEBOOK).read_text(encoding="utf-8") == notebook("2")
    for path, text in (("a.md", "second\n"), ("b/new.md", "new\n"), ("z.md", "second\n")):
        assert (clone.root / path).read_text(encoding="utf-8") == text
    assert clone.must("status", "--porcelain") == ""


def test_a_changed_notebook_can_be_pulled(
    original: SmallRepository, clone: SmallRepository
) -> None:
    """A pull that brings a changed notebook goes through."""
    change_upstream(original)
    result = clone.git("pull", "-q")
    assert result.returncode == 0, result.stderr
    assert_up_to_date(clone)


def test_a_second_worktree_gets_the_notebooks(clone: SmallRepository) -> None:
    """A worktree of the clone holds the notebook."""
    result = clone.git("worktree", "add", "-q", "../second")
    assert result.returncode == 0, result.stderr
    second = clone.root.parent / "second" / NOTEBOOK
    assert second.read_text(encoding="utf-8") == notebook("1")


def test_outputs_stay_out_of_a_commit(clone: SmallRepository) -> None:
    """A commit holds the code without its output, and the file in the folder keeps both."""
    clone.write(NOTEBOOK, notebook("3", OUTPUT))
    clone.commit()
    assert json.loads(clone.must("show", f"HEAD:{NOTEBOOK}")) == json.loads(notebook("3"))
    assert OUTPUT in (clone.root / NOTEBOOK).read_text(encoding="utf-8")


def test_a_stopped_pull_can_be_repaired(original: SmallRepository, clone: SmallRepository) -> None:
    """The commands in the README finish a pull that an older setup stopped, and lose nothing."""
    clone.must("config", "--unset", "filter.nbstripout.smudge")  # as set up before the fix
    clone.write("own.md", "my own work\n")
    change_upstream(original)
    assert "smudge filter nbstripout failed" in clone.git("pull", "-q").stderr
    assert not (clone.root / NOTEBOOK).exists()

    clone.must("config", "filter.nbstripout.smudge", "cat")
    clone.must("stash", "-u")
    clone.must("pull", "-q")
    assert_up_to_date(clone)
    # what was not committed yet is in the stash, new files in its third part
    assert clone.must("show", "stash@{0}^3:own.md") == "my own work\n"
