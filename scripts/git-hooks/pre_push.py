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

PROTECTED = "refs/heads/main"


def main() -> int:
    """Return 1 when any ref line in stdin targets the protected branch."""
    refused = False
    for line in sys.stdin:
        fields = line.split()
        if len(fields) >= 3 and fields[2] == PROTECTED:
            refused = True
    if refused:
        print(
            "pre-push: refusing to push to main. Push a branch and open a pull request.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
