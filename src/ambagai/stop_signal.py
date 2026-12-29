"""End a command in good order when the computer asks it to stop.

A shutdown, a job scheduler or ``kill`` send a program the stop signal (SIGTERM), and a terminal
that is closed sends SIGHUP. By themselves both end Python at once: no folder is tidied up, the
processes it started may stay, and the log does not say why it breaks off. Inside
:func:`stops_in_good_order` they raise :class:`StopSignal` instead, which works like Ctrl+C: every
``finally`` and every log on the way out has its turn, and the program leaves with status 143 or
129. A program started with ``nohup`` is meant to outlast its terminal, and it does.

The command line puts it around every command, and the Flower engine around a run of its own.
"""

from __future__ import annotations

import signal
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from types import FrameType

_WHAT_HAPPENED = {
    "SIGTERM": "the computer asked the program to stop",
    "SIGHUP": "the terminal was closed",
}


class StopSignal(SystemExit):  # noqa: N818 (like KeyboardInterrupt, it is not an error)
    """The computer asked the program to stop, or its terminal was closed."""

    def __init__(self, number: int) -> None:
        """Set the exit status that shells use for a signal: 128 and its number.

        Args:
            number: the signal, 15 for SIGTERM.
        """
        super().__init__(128 + number)
        self._what_happened = _WHAT_HAPPENED[signal.Signals(number).name]

    def __str__(self) -> str:
        """Say it in words, for the log."""
        return f"{self._what_happened} (status {self.code})"


def _stop_signals() -> list[int]:
    """List the signals that ask a program to stop. Windows has no SIGHUP."""
    return [getattr(signal, name) for name in _WHAT_HAPPENED if hasattr(signal, name)]


def _signals_to_answer() -> list[int]:
    """List the stop signals, without SIGHUP when ``nohup`` has this program ignore it."""
    hangup = getattr(signal, "SIGHUP", None)
    return [
        number
        for number in _stop_signals()
        if number != hangup or signal.getsignal(number) != signal.SIG_IGN
    ]


def ignore_stop_signals() -> None:
    """Take no notice of any stop signal from now on. Only the main thread may call this."""
    for number in _stop_signals():
        signal.signal(number, signal.SIG_IGN)


def _leave(number: int, frame: FrameType | None) -> None:
    """Raise :class:`StopSignal`, once.

    Args:
        number: the signal.
        frame: not used; where the program was.

    Raises:
        StopSignal: always.
    """
    # Some programs send the signal again and again, and a run of a plan gets SIGHUP from the closed
    # terminal and then SIGTERM from the plan. A second one would cut short what is left to do, such
    # as deleting folders and writing the reason in the log.
    ignore_stop_signals()
    raise StopSignal(number)


def in_main_thread() -> bool:
    """Say whether this is the main thread, the only one that may handle signals."""
    return threading.current_thread() is threading.main_thread()


@contextmanager
def stops_in_good_order() -> Iterator[None]:
    """Have the stop signals raise :class:`StopSignal` inside the block.

    Afterwards they do what they did before, unless one came: then they stay ignored for good,
    because the program is on its way out. In another thread than the main one nothing changes.

    Raises:
        StopSignal: when one of them comes.
    """
    if not in_main_thread():
        yield
        return
    numbers = _signals_to_answer()
    before = {number: signal.signal(number, _leave) for number in numbers}
    try:
        yield
    except StopSignal:
        before = dict.fromkeys(numbers, signal.SIG_IGN)
        raise
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)
