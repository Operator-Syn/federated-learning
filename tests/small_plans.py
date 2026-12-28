"""Small experiments on made-up data, for the tests of the planner and the runner.

The tasks for other processes live here and not in a test file, because a new process imports the
module of the function it gets.
"""

from __future__ import annotations

import os
import shutil
import signal
import time
from pathlib import Path

from ambagai.experiments.planner import Condition, Job, list_jobs
from ambagai.experiments.runner import Checked, run_one
from tests.small_dataset import data_overrides

ROUNDS = 2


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
            # Under its own name only once it is whole, because a test reads it as soon as it is there.
            half = Path(detail).with_suffix(".half")
            half.write_text("ended in good order")
            half.replace(detail)
