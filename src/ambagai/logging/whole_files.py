"""Write a file completely or not at all.

Every module that writes into a run folder uses this one function, so a run that is stopped half way
never leaves a cut-off file that a later step could read as complete.
"""

from __future__ import annotations

import os
from pathlib import Path


def write_whole(path: Path, content: bytes) -> None:
    """Write ``content`` to ``path`` in one step, replacing a file that is already there.

    The bytes go to ``<name>.tmp`` first, and the finished file then takes the final name.

    Args:
        path: Final path; its folder must exist.
        content: The file's bytes.
    """
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(content)
    os.replace(temporary, path)
