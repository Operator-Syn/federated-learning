"""Every committed file has a name that Linux, macOS and Windows can all store.

One name that Windows refuses stops the whole clone there.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESERVED = re.compile(r"(con|prn|aux|nul|com[0-9]|lpt[0-9])(\..*)?", re.IGNORECASE)
FORBIDDEN = re.compile(r'[<>:"|?*\\\x00-\x1f]')


def committed_files() -> list[str]:
    """List every file git knows, as paths from the repository root."""
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True)
    return [path for path in listed.stdout.decode("utf-8").split("\0") if path]


def is_storable(path: str) -> bool:
    """Whether Windows accepts every folder and file name of a path."""
    return not any(
        FORBIDDEN.search(name) or RESERVED.fullmatch(name) or name.endswith((" ", "."))
        for name in path.split("/")
    )


@pytest.mark.parametrize(
    ("path", "fine"),
    [
        ("docs/pdf/Ana2020 - Short - A Longer Part (v1.2).pdf", True),
        ("docs/pdf/Ana2020 - Short: A Longer Part.pdf", False),
        ("docs/what?.md", False),
        ("docs/ends with a dot./notes.md", False),
        ("src/aux.py", False),
        ("src/auxiliary.py", True),
    ],
)
def test_the_rule_itself(path: str, fine: bool) -> None:
    """A colon, a trailing dot and a name kept for devices are refused, and ordinary names pass."""
    assert is_storable(path) == fine


def test_every_committed_name_can_be_stored_on_windows() -> None:
    """In a paper's file name, write the colon of the title as " - "."""
    assert [path for path in committed_files() if not is_storable(path)] == []


def test_no_two_names_differ_only_in_case() -> None:
    """Windows and macOS would keep only one of the two files."""
    counts = Counter(path.casefold() for path in committed_files())
    assert [path for path, count in counts.items() if count > 1] == []
