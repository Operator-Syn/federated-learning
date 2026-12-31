"""Small experiments on made-up data, for the tests of the planner and the runner.

The tasks for other processes live here and not in a test file, because a new process imports the
module of the function it gets.
"""

from __future__ import annotations

import os
import shutil
import signal
import time
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import pytest

from ambagai.experiments import runner
from ambagai.experiments.catalog import Conclusion
from ambagai.experiments.check1 import run as check1_run
from ambagai.experiments.planner import Condition, Job, list_jobs
from ambagai.experiments.processes import Ended
from ambagai.experiments.runner import Checked, run_one
from tests.small_dataset import data_overrides

ROUNDS = 2

# Experiments 1 and 3 with three scenarios, two seeds and one approach set by hand. The runs of the
# `small_experiments` fixture have these settings.
QUICK = (
    "timing.median_bandwidth=79.1",
    "exp.seeds=[0, 1]",
    "exp3.scenarios=[S0, S2, 'S4@0.1']",
    "model.mlp.hidden=[4, 4]",
)
BY_HAND = ("exp3.adapted.mechanism=f3ast", "exp3.adapted.K=10", "exp3.adapted.rho=0.1")


def copy_dataset(small_dataset: Path, place: Path) -> Path:
    """Copy the made-up dataset, so that a test may add runs and results to it.

    Args:
        small_dataset: the shared dataset.
        place: a folder that does not exist yet.

    Returns:
        The copy, which is a complete project root.
    """
    shutil.copytree(small_dataset, place)
    return place


def small_overrides(small_dataset: Path, *more: str) -> list[str]:
    """Return settings for quick runs on the made-up dataset with the built-in engine.

    Args:
        small_dataset: the shared dataset, whose workbooks the config names.
        *more: further ``key=value`` strings.

    Returns:
        ``--set`` values.
    """
    return [*data_overrides(small_dataset), "engine.name=native", f"fl.T={ROUNDS}", *more]


def small_grid(**changed: str) -> str:
    """Return a tuning grid with two learning rates of the smallest MLP.

    Args:
        **changed: other lists, as YAML text, for example ``lr="[0.1]"``.

    Returns:
        A ``--set`` value.
    """
    grid = {
        "local_epochs": "[1]",
        "lr": "[0.1, 0.01]",
        "mlp_hidden": "[[4, 4]]",
        "lstm_hidden": "[]",
        "input_window": "[3]",
    } | changed
    return f"exp.tuning_grid={{{', '.join(f'{key}: {value}' for key, value in grid.items())}}}"


def small_job(small_dataset: Path, root: Path, seed: int = 0) -> Job:
    """Return one quick run of the baseline.

    Args:
        small_dataset: the shared dataset.
        root: the project root the run goes under.
        seed: its seed.

    Returns:
        The job.
    """
    overrides = small_overrides(small_dataset, "model.mlp.hidden=[4, 4]")
    return list_jobs("tuning", [Condition("small")], [seed], root, overrides)[0]


# -------------------------------------------------------------------------- without other processes
def work_here[Task](
    work: Callable[[Task], None], tasks: Sequence[Task], *_: object, **__: object
) -> Generator[Ended[Task]]:
    """Stand in for `work_side_by_side`: do the tasks one after the other in this process.

    Args:
        work: what is done with each task.
        tasks: the tasks.
        *_: how many at once and the longest time, which have no meaning here.
        **__: the same by name.

    Yields:
        How each task ended.
    """
    for task in tasks:
        work(task)
        yield Ended(task, None, 0.0)


@contextmanager
def in_this_process() -> Iterator[None]:
    """Do all runs and trainings that are started inside the block in this process.

    Starting a process takes far longer than a small run, most of all on Windows. So tests about
    what comes after the runs go this way. A run that fails here fails the test. How runs go in
    processes of their own has its own tests, in `test_experiments_runner.py`.
    """
    with pytest.MonkeyPatch.context() as patch:
        for module in (runner, check1_run):
            patch.setattr(module, "work_side_by_side", work_here)
        yield


def play(name: str, root: Path, overrides: Sequence[str]) -> tuple[Conclusion, Path]:
    """Run a small experiment without other processes.

    Args:
        name: the experiment.
        root: the project root.
        overrides: its ``--set`` values.

    Returns:
        What `run_experiment` returns: the conclusion and the folder of its log.
    """
    with in_this_process():
        return runner.run_experiment(name, root, overrides, workers=1)


# ------------------------------------------------------------------------- work for other processes
def note(folder: Path, name: str) -> int:
    """Leave a mark in a folder and return how many marks with this name were there before."""
    before = len(list(folder.glob(f"{name}.*")))
    (folder / f"{name}.{before}").touch()
    return before


def fail_first_time(checked: Checked, engine_workers: int) -> None:
    """Fail the first try of every run and do the second one."""
    if note(Path(os.environ["AMBAGAI_TEST_MARKS"]), f"seed{checked.job.seed}") == 0:
        raise MemoryError("not enough memory this time")
    run_one(checked, engine_workers)


def always_fail(checked: Checked, engine_workers: int) -> None:
    """Fail every try."""
    note(Path(os.environ["AMBAGAI_TEST_MARKS"]), f"seed{checked.job.seed}")
    raise ValueError("this never works")


def do_task(task: str) -> None:
    """Do what a task's name says: end well, fail, die, or take very long.

    Args:
        task: ``ok``, ``error``, ``die``, ``sleep``, or ``mark <file>``, which sleeps and then
            writes why it was ended into the file.
    """
    what, _, detail = task.partition(" ")
    if what == "error":
        raise ValueError("a clear reason")
    if what == "die":
        os.kill(os.getpid(), getattr(signal, "SIGKILL", signal.SIGTERM))
    if what == "sleep":
        # Longer than any test waits, and short enough that a test notices when nobody ends it.
        time.sleep(120)
    if what == "mark":
        try:
            Path(detail).with_suffix(".started").touch()
            time.sleep(600)
        finally:
            # It gets its name once it is whole, because a test reads it as soon as it is there.
            half = Path(detail).with_suffix(".half")
            half.write_text("ended in good order")
            half.replace(detail)
