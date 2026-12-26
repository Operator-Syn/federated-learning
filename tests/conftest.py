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
