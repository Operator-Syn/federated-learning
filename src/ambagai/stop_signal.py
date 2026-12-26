"""End a command in good order when the computer asks it to stop.

A shutdown, a job scheduler or ``kill`` send a program the stop signal (SIGTERM). By itself it ends
Python at once: no folder is tidied up and the log does not say why it breaks off. Inside
:func:`stops_in_good_order` it raises :class:`StopSignal` instead, which works like Ctrl+C: every
``finally`` and every log on the way out has its turn, and the program leaves with status 143.

The command line puts it around every command, and the Flower engine around a run of its own.
"""

from __future__ import annotations

import signal
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from types import FrameType


class StopSignal(SystemExit):  # noqa: N818 (like KeyboardInterrupt, it is not an error)
    """The computer asked the program to stop."""

    def __init__(self, number: int) -> None:
        """Set the exit status that shells use for a signal: 128 and its number.

        Args:
            number: the signal, 15 for SIGTERM.
        """
        super().__init__(128 + number)

    def __str__(self) -> str:
        """Say it in words, for the log."""
        return f"the computer asked the program to stop (status {self.code})"


def _leave(number: int, frame: FrameType | None) -> None:
    """Raise :class:`StopSignal`, once.

    Args:
        number: the signal.
        frame: not used; where the program was.

    Raises:
        StopSignal: always.
    """
    # Some programs send the signal again and again. A second one would cut short what is left to
    # do, such as deleting folders and writing the reason in the log.
    signal.signal(number, signal.SIG_IGN)
    raise StopSignal(number)


def in_main_thread() -> bool:
    """Say whether this is the main thread, the only one that may handle signals."""
    return threading.current_thread() is threading.main_thread()


@contextmanager
def stops_in_good_order() -> Iterator[None]:
    """Have the stop signal raise :class:`StopSignal` inside the block.

    Afterwards the signal does what it did before, unless it came: then it stays ignored for good,
    because the program is on its way out. In another thread than the main one nothing changes.

    Raises:
        StopSignal: when the signal comes.
    """
    if not in_main_thread():
        yield
        return
    before = signal.signal(signal.SIGTERM, _leave)
    try:
        yield
    except StopSignal:
        before = signal.SIG_IGN
        raise
    finally:
        signal.signal(signal.SIGTERM, before)
