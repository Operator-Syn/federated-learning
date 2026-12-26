"""The lock that keeps two processes out of one run folder."""

from __future__ import annotations

from pathlib import Path

import pytest

from ambagai.logging import file_lock
from ambagai.logging.file_lock import FileLock, LockTakenError


def test_a_lock_is_held_once_and_can_be_taken_again_after_release(tmp_path: Path) -> None:
    """The second holder has to wait for the first, and nothing is left behind."""
    path = tmp_path / "run.lock"
    first = FileLock(path)
    with pytest.raises(LockTakenError, match="held by another process"):
        FileLock(path)
    first.release()
    assert not path.exists()
    FileLock(path).release()


def test_a_refused_attempt_leaves_the_lock_with_its_holder(tmp_path: Path) -> None:
    """Trying twice does not wear the lock out."""
    path = tmp_path / "run.lock"
    holder = FileLock(path)
    for _ in range(2):
        with pytest.raises(LockTakenError):
            FileLock(path)
    holder.release()


def test_a_lock_file_left_by_a_crash_blocks_nobody(tmp_path: Path) -> None:
    """Only a lock that is held counts, not the file."""
    path = tmp_path / "run.lock"
    path.touch()
    FileLock(path).release()
    assert not path.exists()


def test_releasing_twice_does_not_touch_the_next_holder(tmp_path: Path) -> None:
    """The second release does nothing, so the new lock stays."""
    path = tmp_path / "run.lock"
    first = FileLock(path)
    first.release()
    second = FileLock(path)
    first.release()
    with pytest.raises(LockTakenError):
        FileLock(path)
    second.release()


def test_a_lock_on_a_file_that_was_just_removed_does_not_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The holder before may remove the file between the open and the lock."""
    monkeypatch.setattr(file_lock, "_is_still_at", lambda *_: False)
    with pytest.raises(LockTakenError, match="released just now"):
        FileLock(tmp_path / "run.lock")


def test_a_disk_without_locks_is_not_reported_as_taken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The person has to see the real reason."""

    def refuse(_: int) -> None:
        """Stand in for a network disk that cannot lock."""
        raise OSError("locks are not supported here")

    monkeypatch.setattr(file_lock, "_lock_now", refuse)
    with pytest.raises(OSError, match="not supported"):
        FileLock(tmp_path / "run.lock")
