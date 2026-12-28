"""Files in a run folder are written completely or not at all."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from ambagai.logging import whole_files
from ambagai.logging.whole_files import write_whole


def test_the_file_is_written_and_replaced(tmp_path: Path) -> None:
    """The second write replaces the first, and no temporary file stays behind."""
    path = tmp_path / "record.json"
    write_whole(path, b"first")
    write_whole(path, b"second")
    assert path.read_bytes() == b"second"
    assert list(tmp_path.iterdir()) == [path]


def test_a_stopped_write_keeps_the_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the run stops before the last step, the earlier complete file is still there."""
    path = tmp_path / "record.json"
    write_whole(path, b"complete")

    def stop(*_: object) -> None:
        """Stand in for a computer that switches off at the last step."""
        raise OSError("stopped")

    monkeypatch.setattr(os, "replace", stop)
    with pytest.raises(OSError, match="stopped"):
        write_whole(path, b"half")
    assert path.read_bytes() == b"complete"


def test_a_durable_file_is_on_the_disk_before_it_gets_its_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """First the content, then the name, then the folder's list of names. Else nothing waits."""
    steps: list[str] = []
    real_replace = os.replace

    def replace(source: Path, target: Path) -> None:
        """Note the new name and give it."""
        steps.append("name")
        real_replace(source, target)

    monkeypatch.setattr(whole_files, "flush_file", lambda path: steps.append(path.name))
    monkeypatch.setattr(whole_files, "flush_names", lambda folder: steps.append("names"))
    monkeypatch.setattr(os, "replace", replace)
    write_whole(tmp_path / "point", b"content", durable=True)
    assert steps == ["point.tmp", "name", "names"]
    write_whole(tmp_path / "point", b"content")
    assert steps[3:] == ["name"]
