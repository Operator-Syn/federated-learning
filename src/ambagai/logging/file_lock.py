"""A lock that only one process can hold, on Linux, macOS and Windows.

The lock is a small file. The system releases it by itself when the process that holds it ends for
any reason, so a lock file that is still there after a crash blocks nobody.

Windows locks files with another call than the other systems, and cannot remove a file that is open.
Both differences stay in this module.
"""

from __future__ import annotations

import os
import sys
from contextlib import suppress
from pathlib import Path

if sys.platform == "win32":
    import msvcrt

    def _lock_now(descriptor: int) -> None:
        """Lock the file's first byte, or raise PermissionError at once when it is taken."""
        msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)

else:
    import fcntl

    def _lock_now(descriptor: int) -> None:
        """Lock the file, or raise BlockingIOError at once when it is taken."""
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)


class LockTakenError(RuntimeError):
    """Another process holds the lock."""


def _is_still_at(descriptor: int, path: Path) -> bool:
    """Whether an open file is the one at a path, and not one removed or replaced since."""
    try:
        return os.path.samestat(os.fstat(descriptor), path.stat())
    except FileNotFoundError:
        return False


class FileLock:
    """A lock held from its creation until :meth:`release`."""

    def __init__(self, path: Path) -> None:
        """Take the lock without waiting.

        Args:
            path: the lock file; its folder must exist.

        Raises:
            LockTakenError: when another process holds it.
            OSError: when the file cannot be created or the disk does not support locks.
        """
        self.path = path
        self._descriptor: int | None = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            _lock_now(self._descriptor)
        except (BlockingIOError, PermissionError) as error:
            self._close()
            raise LockTakenError(f"{path} is held by another process") from error
        except OSError:
            self._close()
            raise
        # The holder before us may have removed the file between our open and our lock. A lock on a
        # removed file protects nothing, because the next process would create a new one.
        if not _is_still_at(self._descriptor, path):
            self._close()
            raise LockTakenError(f"{path} was released just now by another process")

    def _close(self) -> None:
        """Close the lock file, which gives the lock up. Safe to call twice."""
        if self._descriptor is not None:
            os.close(self._descriptor)
            self._descriptor = None

    def release(self) -> None:
        """Remove the lock file and give the lock up. Safe to call twice."""
        if self._descriptor is None:
            return
        if sys.platform == "win32":
            # An open file cannot be removed, so it is closed first. When another process has opened
            # it by then, the system refuses the removal and that process keeps its lock.
            self._close()
            with suppress(PermissionError):
                self.path.unlink(missing_ok=True)
            return
        # Removed while the lock is still held, so it is never another process's file.
        try:
            self.path.unlink(missing_ok=True)
        finally:
            self._close()
