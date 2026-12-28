"""Write a file completely or not at all, and make sure that it is on the disk.

Every module that writes into a run folder uses :func:`write_whole`, so a run that is stopped half
way never leaves a cut-off file that a later step could read as complete.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def flush_file(path: Path) -> None:
    """Make the system write a file to the disk now instead of some seconds later."""
    # Opened for writing too, because Windows only flushes a file that can be written.
    descriptor = os.open(path, os.O_RDWR)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def flush_names(folder: Path) -> None:
    """Make the system write a folder's list of names to the disk now.

    Windows cannot open a folder for this and looks after the list itself, so nothing is done there.
    """
    if sys.platform == "win32":
        return
    descriptor = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_whole(path: Path, content: bytes, durable: bool = False) -> None:
    """Write ``content`` to ``path`` in one step, replacing a file that is already there.

    The bytes go to ``<name>.tmp`` first, and the finished file then takes the final name.

    Args:
        path: Final path; its folder must exist.
        content: The file's bytes.
        durable: Also wait until the disk has the file, so that a power cut right afterwards
            cannot take it away. That takes some milliseconds.
    """
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(content)
    if durable:
        flush_file(temporary)
    os.replace(temporary, path)
    if durable:
        flush_names(path.parent)
