"""Fixtures shared by several test files."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.small_dataset import build_small_dataset


@pytest.fixture(scope="session")
def small_dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the made-up dataset once for all tests. Read it only; copy it before changing it."""
    root = tmp_path_factory.mktemp("small_dataset")
    build_small_dataset(root)
    return root


@pytest.fixture(scope="session")
def small_experiments(
    small_dataset: Path, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, list[str]]:
    """Run small Experiments 1 and 3 once for all tests. Read them only; copy them to change them.

    Returns:
        The project root with the runs, and the ``--set`` values that both have.
    """
    # Imported here, so that tests without runs do not wait for PyTorch.
    from tests.small_plans import BY_HAND, QUICK, copy_dataset, play, small_overrides

    root = copy_dataset(small_dataset, tmp_path_factory.mktemp("small_experiments") / "project")
    changed = small_overrides(small_dataset, *QUICK)
    play("exp1", root, changed)
    play("exp3", root, [*changed, *BY_HAND])
    return root, changed


@pytest.fixture(scope="session")
def finished_study(
    small_experiments: tuple[Path, list[str]], tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """Make every result of a small study once for all tests. Read it only; copy it to change it.

    Returns:
        The project root with the runs of Experiments 1 to 3, their settings and their results.
    """
    from ambagai.study.remake import remake_study
    from tests.small_study import build_study, enter_study

    root = build_study(small_experiments, tmp_path_factory.mktemp("finished_study") / "project")
    with pytest.MonkeyPatch.context() as patch:
        enter_study(root, patch)
        remake_study(root, root / "results")
    return root
