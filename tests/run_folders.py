"""Compare two run folders."""

from __future__ import annotations

from pathlib import Path


def differing_files(a: Path, b: Path) -> set[str]:
    """Name every file that is not in both folders with the same bytes.

    Args:
        a: one run folder.
        b: the other.

    Returns:
        The file names.
    """
    names = {path.name for folder in (a, b) for path in folder.iterdir()}
    return {
        name
        for name in names
        if not ((a / name).is_file() and (b / name).is_file())
        or (a / name).read_bytes() != (b / name).read_bytes()
    }
