"""Run Flower's simulation so that it always comes to an end, also when it is interrupted.

Flower closes Ray before it stops its own threads. When Ctrl+C lands inside Flower while a station
is training, one of those threads goes on waiting for a result that a closed Ray never gives, and
the program stays open. Flower ends well when its server finishes first. So Flower runs in a thread
of its own here, and this thread only waits: an interrupt lands here, tells the server to stop, lets
Flower end in its usual order and is raised again afterwards.

A station that never finishes its training would keep Flower waiting too. Its worker process is
killed when Flower has not ended some time after the server did. Ray's own processes can outlive
Flower for a moment and still write files. Those are waited for as well, and killed if need be, so
nothing is left when a run is over.
"""

from __future__ import annotations

import signal
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, suppress
from types import FrameType

import psutil

# Seconds Flower gets to end by itself. The stations that are training finish first, which takes
# milliseconds.
_GRACE_S = 30.0
# Seconds between two attempts after that. Ray starts a killed worker again a few times.
_BETWEEN_KILLS_S = 2.0
# Seconds Ray's own processes get to end once Flower has ended.
_LEAVING_S = 10.0
# Seconds between two looks at the server or at those processes.
_LOOK_EVERY_S = 0.2
# How Ray names its worker processes.
_WORKER_NAME = "ray::"


def _leave(number: int, frame: FrameType | None) -> None:
    """Exit with the status that shells use for a signal, so that the clean-up runs.

    Args:
        number: the signal.
        frame: where the program was; not used.

    Raises:
        SystemExit: always.
    """
    raise SystemExit(128 + number)


@contextmanager
def _sigterm_restored() -> Iterator[None]:
    """Put the program's own handling of the system's stop signal back afterwards."""
    before = signal.getsignal(signal.SIGTERM)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, before)


def _wait_for_the_server(stopped: threading.Event) -> None:
    """Wait until the server has stopped, and leave in good order on the system's stop signal.

    Ray puts its own handler for that signal in place while it starts, some seconds into the run,
    and that one aborts the program. So ours is set again at every look.

    Args:
        stopped: set when the server has stopped.

    Raises:
        KeyboardInterrupt: on Ctrl+C.
        SystemExit: on the stop signal.
    """
    # Python allows handlers in the main thread only. In another one the wait is all there is.
    if threading.current_thread() is not threading.main_thread():
        stopped.wait()
        return
    with _sigterm_restored():
        while not stopped.wait(_LOOK_EVERY_S):
            signal.signal(signal.SIGTERM, _leave)


def _started_processes() -> set[psutil.Process]:
    """List the processes this program started, directly or through another one."""
    return set(psutil.Process().children(recursive=True))


def _is_running(process: psutil.Process) -> bool:
    """Say whether a process still does something.

    Args:
        process: the process.

    Returns:
        False when it has ended, also when its parent has not taken note of that yet.
    """
    try:
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _is_worker(process: psutil.Process) -> bool:
    """Say whether a process is one of the workers that train stations."""
    try:
        return "".join(process.cmdline()[:1]).startswith(_WORKER_NAME)
    except psutil.Error:
        # It has ended.
        return False


def _kill(processes: Iterable[psutil.Process]) -> None:
    """Kill processes, those that have ended in the meantime left aside."""
    for process in processes:
        with suppress(psutil.NoSuchProcess):
            process.kill()


def _wait_until_gone(processes: set[psutil.Process]) -> None:
    """Wait until processes have ended, and kill the ones that take too long.

    Args:
        processes: processes that are on their way out.
    """
    deadline = time.monotonic() + _LEAVING_S
    while running := [process for process in processes if _is_running(process)]:
        if time.monotonic() > deadline:
            _kill(running)
        time.sleep(_LOOK_EVERY_S)


def _wait_for_the_end(thread: threading.Thread) -> None:
    """Wait until Flower has ended, and force it when a station keeps it waiting.

    Args:
        thread: the thread Flower runs in, whose server has stopped.
    """
    thread.join(_GRACE_S)
    while thread.is_alive():
        _kill(filter(_is_worker, _started_processes()))
        thread.join(_BETWEEN_KILLS_S)


def run_to_the_end(simulate: Callable[[], None], stopped: threading.Event) -> None:
    """Run a simulation in a thread of its own and wait for it.

    Args:
        simulate: starts the simulation and returns when it is over.
        stopped: the simulation's server sets this when it is done or has failed. It is set here on
            an interrupt, and the server has to stop when it sees that.

    Raises:
        BaseException: whatever ``simulate`` raised, or the interrupt, once everything has ended.
    """
    others = _started_processes()
    failures: list[BaseException] = []

    def run() -> None:
        """Run the simulation and keep its error for the waiting thread."""
        try:
            simulate()
        except BaseException as error:  # noqa: BLE001
            failures.append(error)
        finally:
            # Flower can fail before its server starts.
            stopped.set()

    thread = threading.Thread(target=run, name="flower-simulation")
    thread.start()
    try:
        _wait_for_the_server(stopped)
    finally:
        stopped.set()
        # Listed before Flower ends, because Ray's processes lose their parent when it closes.
        started = _started_processes() - others
        _wait_for_the_end(thread)
        _wait_until_gone(started | _started_processes() - others)
    if failures:
        raise failures[0]
