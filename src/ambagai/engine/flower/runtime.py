"""Start Flower's simulation on this computer and make sure that it always ends.

Flower runs the server in a thread of this process and the clients in worker processes of Ray. The
workers belong to this run alone: they start with it, never join a Ray that is already running here,
and are gone when it ends, also after an error or Ctrl+C.

``flwr.simulation.run_simulation`` is the only way to start this from Python. Flower 1.47 announces
that it will be removed in favour of its ``flwr run`` command, which needs a packaged app and a
background service. ``pyproject.toml`` therefore keeps Flower at 1.47 until this module is changed.
"""

from __future__ import annotations

import io
import logging
import os
import tempfile
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, redirect_stdout
from pathlib import Path
from threading import Event

from flwr.app import Context
from flwr.clientapp import ClientApp
from flwr.serverapp import Grid, ServerApp
from flwr.simulation import run_simulation

from ambagai.config.schema import ResolvedConfig
from ambagai.engine.flower.attempt_files import give_up_on_open_attempts
from ambagai.engine.flower.ending import kill_busy_workers, run_to_the_end
from ambagai.engine.flower.grid import WaitingGrid
from ambagai.engine.flower.own_group import ray_in_its_own_group
from ambagai.logging.events import log_event

_LOG = logging.getLogger(__name__)

# Room for the messages on their way, in bytes. One model is about 30 kB and Ray accepts no less
# than about 75 MB. Left alone, Ray takes 30% of the memory, which adds up over parallel runs.
_MESSAGE_ROOM = 100 * 1024 * 1024
# How often Ray starts a worker process that died and repeats its order to train: always. The
# station counts its tries and answers that it failed after the last one (attempt_files).
_RESTARTS = -1
# Seconds without any reply before the tries that are going on count as failed. Starting the
# workers takes some seconds on a slow computer and training a station takes milliseconds.
_PATIENCE_S = 600.0
# Where the scratch folder of a run is made; None is the computer's usual place. The path has to be
# short, because Ray puts sockets in it and their names are limited to about 100 characters.
_SCRATCH_PLACE = "/tmp" if Path("/tmp").is_dir() else None


def count_workers(config: ResolvedConfig) -> int:
    """Decide how many worker processes train stations side by side.

    The number changes how long a run takes and nothing else.

    Args:
        config: the resolved config. ``engine.workers`` wins; null means one less than the cores
            this process may use.

    Returns:
        At least 1, and no more than K, because a round never trains more stations.
    """
    wanted = config.engine.workers or (os.process_cpu_count() or 1) - 1
    return max(1, min(wanted, config.fl.K))


def _backend_settings(config: ResolvedConfig, scratch: str) -> dict[str, dict[str, object]]:
    """Write the settings of the worker processes.

    Args:
        config: the resolved config.
        scratch: a folder for Ray's own files.

    Returns:
        Flower's ``backend_config``.
    """
    workers = count_workers(config)
    return {
        "init_args": {
            # Always a new Ray for this run, even when RAY_ADDRESS names another one.
            "address": "local",
            "num_cpus": workers,
            "object_store_memory": _MESSAGE_ROOM,
            "include_dashboard": False,
            # A failure reaches the server as a reply. The rest is Ray's own notices.
            "log_to_driver": False,
            # Its only warning here is that Flower runs in a thread, which is on purpose (ending).
            "logging_level": "ERROR",
            "_temp_dir": scratch,
        },
        "client_resources": {
            "num_cpus": 1,
            # On a GPU the workers share it.
            "num_gpus": 1 / workers if config.train.device == "cuda" else 0,
            "max_restarts": _RESTARTS,
            "max_task_retries": _RESTARTS,
        },
    }


@contextmanager
def _scratch_folder() -> Iterator[str]:
    """Give Ray a folder of its own and delete it afterwards.

    Ray leaves some megabytes of logs per run in /tmp/ray otherwise.

    Yields:
        The folder.
    """
    with tempfile.TemporaryDirectory(
        prefix="ray-", dir=_SCRATCH_PLACE, ignore_cleanup_errors=True
    ) as path:
        yield path


@contextmanager
def _same_environment() -> Iterator[None]:
    """Put the environment variables back afterwards; Flower changes PYTHONPATH for its workers."""
    before = dict(os.environ)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(before)


class _ToTheRunLog(logging.Handler):
    """Hands what Flower says to the run's log, which also shows it on the screen."""

    def emit(self, record: logging.LogRecord) -> None:
        """Log one message of Flower as an event.

        Args:
            record: Flower's record.
        """
        log_event(_LOG, "flower_message", record.getMessage(), level=record.levelno)


@contextmanager
def _errors_of_flower_in_the_log() -> Iterator[None]:
    """Put Flower's errors in the run's log, and leave out its progress lines and its notice about
    ``run_simulation``."""
    logger = logging.getLogger("flwr")
    level, outputs = logger.level, logger.handlers
    logger.setLevel(logging.ERROR)
    logger.handlers = [_ToTheRunLog()]
    try:
        yield
    finally:
        logger.setLevel(level)
        logger.handlers = outputs


def simulate[Result](
    config: ResolvedConfig,
    client_app: ClientApp,
    n_stations: int,
    serve: Callable[[Grid], Result],
    attempts: Path,
) -> Result:
    """Run a server function against simulated clients and return what it returns.

    Args:
        config: the resolved config, for the number of workers and the device.
        client_app: the program of every client.
        n_stations: how many clients there are.
        serve: the server's work. It gets the link to the clients once all are connected.
        attempts: the folder with the notes on the tries that are going on.

    Returns:
        The result of ``serve``.

    Raises:
        StationFailedError: when the stations cannot be reached or their program is broken.
        Exception: whatever ``serve`` raises.
        RuntimeError: when Flower cannot start the worker processes.
    """
    stopped = Event()
    results: list[Result] = []
    server_app = ServerApp()
    after_rounds = ExitStack()

    def replace_workers() -> None:
        """End the tries that never finish."""
        give_up_on_open_attempts(attempts)
        kill_busy_workers()

    @server_app.main()
    def main(grid: Grid, context: Context) -> None:
        """Wait for the clients, then do the server's work."""
        waiting_grid = WaitingGrid(grid, stopped, _PATIENCE_S, replace_workers)
        try:
            waiting_grid.wait_until_connected(n_stations)
            results.append(serve(waiting_grid))
        finally:
            # Stopping the idle workers makes Ray print that each of them "failed". Everything it
            # says before this point, such as a worker killed for lack of memory, stays visible.
            after_rounds.enter_context(redirect_stdout(io.StringIO()))
            stopped.set()

    with (
        _scratch_folder() as scratch,
        _same_environment(),
        _errors_of_flower_in_the_log(),
        ray_in_its_own_group(),
        after_rounds,
    ):
        settings = _backend_settings(config, scratch)
        run_to_the_end(
            lambda: run_simulation(
                server_app,
                client_app,
                num_supernodes=n_stations,
                backend_config=settings,  # type: ignore[arg-type]
            ),
            stopped,
        )
    return results[0]
