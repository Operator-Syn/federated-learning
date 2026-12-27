"""Pre-push hook: refuse any push that updates or deletes ``refs/heads/main``.

Git starts it through ``pre-push`` beside this file. Changes reach main through a pull
request, never a direct push. Git feeds one line per ref on stdin::

    <local ref> <local sha> <remote ref> <remote sha>

The *remote* ref decides: ``git push origin topic:main`` is refused even though the local
branch is not main, and deleting main (``git push origin :main``) arrives as a line with
the same remote ref and is refused too.

This is a local guard, not a server rule: ``git push --no-verify`` skips it, so GitHub
branch protection is still what actually protects main.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

PROTECTED = "refs/heads/main"
TO_MAIN = "refusing to push to main. Push a branch and open a pull request."
NO_LIST = (
    "refusing to push, because git's list of branches did not arrive and nothing was checked.\n"
    "  the python3 of this computer may have read it; run 'uv sync --locked --extra dev' and retry"
)


def reaches_main(line: str) -> bool:
    """Say whether one line of git's list updates or deletes the protected branch."""
    fields = line.split()
    return len(fields) >= 3 and fields[2] == PROTECTED


def reason_to_refuse(lines: Sequence[str]) -> str | None:
    """Return why this push must not go out, or None when it may.

    Args:
        lines: git's list. ``pre-push`` starts this file only when there is one, so an empty list
            means that it got lost.
    """
    if not lines:
        return NO_LIST
    if any(reaches_main(line) for line in lines):
        return TO_MAIN
    return None


def main() -> int:
    """Read git's list from stdin and return the exit status git should honour."""
    reason = reason_to_refuse(sys.stdin.readlines())
    if reason is None:
        return 0
    print(f"pre-push: {reason}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
