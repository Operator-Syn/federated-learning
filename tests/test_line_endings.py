"""The committed files behind the data fingerprint have the same bytes on every system.

The name of the feature files comes from the bytes of the data package and of the medicine groups.
Git for Windows changes line endings unless ``.gitattributes`` says otherwise, and then the same
data would get another name there.
"""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FINGERPRINTED = (
    "src/ambagai/data/*.py",
    "src/ambagai/availability/tiers.py",
    "data/reference/*",
    "data/lrd-manifest.json",
)


@pytest.mark.parametrize("pattern", FINGERPRINTED)
def test_fingerprinted_files_keep_their_line_endings(pattern: str) -> None:
    """No file has the two-character line ending of Windows."""
    files = sorted(ROOT.glob(pattern))
    assert files, pattern
    assert [path.name for path in files if b"\r\n" in path.read_bytes()] == []
