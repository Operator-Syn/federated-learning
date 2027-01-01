"""Run Flower's simulation so that it always comes to an end, also when it is interrupted.

Flower closes Ray before it stops its own threads. When Ctrl+C lands inside Flower while a station
is training, one of those threads goes on waiting for a result that a closed Ray never gives, and
the program stays open. Flower ends well when its server finishes first. So Flower runs in a thread
of its own here, and this thread only waits: an interrupt lands here, tells the server to stop, lets
Flower end in its usual order and is raised again afterwards.

A station that never finishes its training would keep Flower waiting too. Ray's workers are killed
when Flower has not ended some time after the server did. Ray's own processes can outlive
Flower for a moment and still write files. Those are waited for as well, and killed if need be, so
nothing is left when a run is over.
"""

from __future__ import annotations

import signal
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, suppress

import psutil

from ambagai.stop_signal import ignore_stop_signals, in_main_thread, stops_in_good_order

# Seconds Flower gets to end by itself. The stations that are training finish first, which takes
# milliseconds.
_GRACE_S = 30.0
# Seconds between two attempts to force it after that.
_BETWEEN_KILLS_S = 2.0
# Seconds Ray's own processes get to end once Flower has ended.
_LEAVING_S = 10.0
# Seconds between two looks at those processes.
_LOOK_EVERY_S = 0.2
# How Ray names a worker process while it trains a station.
_BUSY_WORKER = "ray::ClientAppActor.run"
# How the names of all workers begin, and those of two helpers without which Ray stops altogether.
_WORKER_OR_HELPER = "ray::"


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


def _named(prefix: str) -> list[psutil.Process]:
    """List this program's processes whose name begins in a certain way.

    Args:
        prefix: how the name begins.

    Returns:
        Those that are still there.
    """
    found = []
    for process in _started_processes():
        # One that ends in the meantime has no name any more.
        with suppress(psutil.Error):
            if "".join(process.cmdline()[:1]).startswith(prefix):
                found.append(process)
    return found


def _kill(processes: Iterable[psutil.Process]) -> None:
    """Kill processes, those that have ended in the meantime left aside."""
    for process in processes:
        with suppress(psutil.NoSuchProcess):
            process.kill()


def kill_busy_workers() -> None:
    """Kill the workers that are training. Ray starts new ones, and their stations try again."""
    _kill(_named(_BUSY_WORKER))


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
        # Killing only the busy workers would not do, because Ray starts them again.
        _kill(_named(_WORKER_OR_HELPER))
        thread.join(_BETWEEN_KILLS_S)


@contextmanager
def _deaf_to_more_interrupts() -> Iterator[None]:
    """Take no notice of Ctrl+C, a stop signal or a closed terminal inside the block.

    The run is ending anyway, and that always comes to an end. A second Ctrl+C by someone who does
    not want to wait would leave processes and temporary folders behind.
    """
    if not in_main_thread():
        yield
        return
    # They stay ignored afterwards: stops_in_good_order() puts them back.
    ignore_stop_signals()
    before = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, before)


def _end_everything(
    thread: threading.Thread, stopped: threading.Event, others: set[psutil.Process]
) -> None:
    """Have the server stop, and wait until Flower and all its processes are gone.

    Args:
        thread: the thread Flower runs in.
        stopped: tells the server to stop.
        others: processes that were there before Flower started.
    """
    with _deaf_to_more_interrupts():
        stopped.set()
        # Listed before Flower ends, because Ray's processes lose their parent when it closes.
        started = _started_processes() - others
        _wait_for_the_end(thread)
        _wait_until_gone(started | _started_processes() - others)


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
    with stops_in_good_order():
        thread.start()
        try:
            stopped.wait()
        finally:
            _end_everything(thread, stopped, others)
    if failures:
        raise failures[0]
