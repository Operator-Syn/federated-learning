"""Do several pieces of work side by side, each in a process of its own.

A run gets a whole process because PyTorch then uses one core per run, and because a run that dies
(out of memory, killed by the system) takes nothing else with it. A new process is started for
every task instead of keeping a pool: the start takes about two seconds, and nothing is left over
from one run to the next.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import signal
import sys
import threading
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field
from multiprocessing.connection import wait
from multiprocessing.context import SpawnProcess
from time import monotonic
from typing import Any, Protocol

from ambagai.stop_signal import StopSignal, stops_in_good_order

# Started fresh on every system. A copy of the running program (Linux's default) would copy its
# open log and its threads too.
_CONTEXT = multiprocessing.get_context("spawn")
# How long a process may take to end in good order once it is asked to.
_PATIENCE_SECONDS = 60.0
# How often to look for a process that takes too long.
_LOOK_SECONDS = 5.0


class _Channel(Protocol):
    """One end of the line between two processes. Windows and the other systems have two classes."""

    def send(self, obj: Any, /) -> None:
        """Send one object."""

    def poll(self) -> bool:
        """Say whether something came, or the other end is gone."""
        ...

    def recv(self) -> Any:
        """Read one object."""

    def close(self) -> None:
        """Close this end."""


@dataclass(frozen=True)
class Ended[Task]:
    """How one piece of work ended.

    Attributes:
        task: the task.
        problem: why it did not work, in one line, or None when it did.
        seconds: how long its process ran.
    """

    task: Task
    problem: str | None
    seconds: float


@dataclass
class _Running[Task]:
    """A process at work.

    Attributes:
        task: what it does.
        process: the process.
        messages: where it writes why it failed.
        started: when it began, on this computer's running clock.
        problem: set when it was ended from here.
    """

    task: Task
    process: SpawnProcess
    messages: _Channel
    started: float = field(default_factory=monotonic)
    problem: str | None = None

    @property
    def seconds(self) -> float:
        """How long it has been running."""
        return monotonic() - self.started


# --------------------------------------------------------------------------- inside the new process
def _end_with_parent() -> None:
    """Ask this process to stop when the program that started it is gone.

    Without it the runs of a plan that was killed would go on unseen.
    """
    parent = multiprocessing.parent_process()
    if parent is None:
        return
    wait([parent.sentinel])
    os.kill(os.getpid(), signal.SIGTERM)


def _prepare_process() -> None:
    """Leave Ctrl+C and the screen to the program that started this process."""
    # Ctrl+C reaches every process of a terminal. The parent passes it on as a stop signal, so that
    # each run is asked once and has time to write the reason in its log.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # With an output of its own the package shows no warnings on the screen, where those of several
    # runs would mix. They are in each run's log.
    logging.getLogger().addHandler(logging.NullHandler())
    threading.Thread(target=_end_with_parent, daemon=True).start()


def _work_in_process[Task](work: Callable[[Task], None], task: Task, messages: _Channel) -> None:
    """Do one task and report what went wrong. The start of every new process.

    Args:
        work: what to do.
        task: with what.
        messages: where the reason of a failure goes.

    Raises:
        SystemExit: with 1 after an error, or the status of a stop signal.
    """
    _prepare_process()
    try:
        with stops_in_good_order():
            work(task)
    except StopSignal as stop:
        messages.send(str(stop))
        raise
    except Exception as error:  # noqa: BLE001 - whatever it is, the plan goes on and reports it
        messages.send(f"{type(error).__name__}: {error}")
        sys.exit(1)


# -------------------------------------------------------------------------- in the starting program
def _start[Task](work: Callable[[Task], None], task: Task) -> _Running[Task]:
    """Start one process.

    Args:
        work: what it does.
        task: with what.

    Returns:
        The running process.
    """
    ours, theirs = _CONTEXT.Pipe(duplex=False)
    process = _CONTEXT.Process(target=_work_in_process, args=(work, task, theirs))
    process.start()
    # Only the process itself keeps this end, so that ours reports the end of a killed one.
    theirs.close()
    return _Running(task, process, ours)


def _reason(running: _Running[Any]) -> str | None:
    """Say why a process that ended did not do its work.

    Args:
        running: the process, ended.

    Returns:
        One line, or None when the work was done.
    """
    if running.problem:
        return running.problem
    if running.process.exitcode == 0:
        return None
    try:
        if running.messages.poll():
            return running.messages.recv()
    except (EOFError, OSError):
        # It was killed before it could say anything. Windows reports that as a broken pipe.
        pass
    return f"its process ended without a word (status {running.process.exitcode})"


def _finish[Task](running: _Running[Task]) -> Ended[Task]:
    """Collect a process that ended.

    Args:
        running: the process.

    Returns:
        How it ended.
    """
    running.process.join()
    ended = Ended(running.task, _reason(running), running.seconds)
    running.messages.close()
    running.process.close()
    return ended


def _end_overdue(running: Sequence[_Running[Any]], limit: float) -> None:
    """Kill every process that has been running for too long.

    Args:
        running: the processes at work.
        limit: the longest time allowed, in seconds.
    """
    for one in running:
        if one.seconds > limit and one.problem is None:
            one.problem = f"it was ended after {limit / 60:.0f} minutes without a result"
            one.process.kill()


def _stop_all(running: Sequence[_Running[Any]]) -> None:
    """Ask every process to end, wait for it, and kill the ones that do not.

    Args:
        running: the processes at work.
    """
    for one in running:
        one.process.terminate()
    deadline = monotonic() + _PATIENCE_SECONDS
    for one in running:
        one.process.join(max(0.0, deadline - monotonic()))
        if one.process.is_alive():
            one.process.kill()
            one.process.join()


def work_side_by_side[Task](
    work: Callable[[Task], None], tasks: Sequence[Task], workers: int, limit: float
) -> Generator[Ended[Task]]:
    """Do every task, at most ``workers`` at a time, and report each one as it ends.

    A task that fails never stops the others. When this program stops (an error where the results
    are used, Ctrl+C, a stop signal, a closed terminal), the processes at work are asked to stop
    too, and the call returns only when all of them are gone. Close the iterator when leaving it
    early.

    Args:
        work: a function at the top level of a module, since every process imports it anew.
        tasks: what to do, started in this order.
        workers: how many processes at once.
        limit: the longest time one task may take, in seconds.

    Yields:
        How each task ended, in the order they end.
    """
    waiting, running = list(reversed(tasks)), []
    try:
        while waiting or running:
            while waiting and len(running) < workers:
                running.append(_start(work, waiting.pop()))
            wait([one.process.sentinel for one in running], timeout=_LOOK_SECONDS)
            for one in [one for one in running if not one.process.is_alive()]:
                running.remove(one)
                yield _finish(one)
            _end_overdue(running, limit)
    finally:
        _stop_all(running)
