"""Stop a run at a chosen moment and start it again, for the tests of saved points.

A stop is either in good order, like Ctrl+C, where the program can still save something, or an end
without a warning, like a power cut, where nothing is done any more.
"""

from __future__ import annotations

import os
import signal
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from ambagai.config.schema import ResolvedConfig
from ambagai.engine import round_steps
from ambagai.engine import run as engine_run
from ambagai.engine.native import NativeEngine
from ambagai.logging import run_folder, runlog
from tests.run_folders import differing_files
from tests.small_dataset import small_config

# What may differ between a run that went on and one that was never stopped: the logs, and where
# the run comes from. Everything with a result in it is the same, byte for byte.
HISTORY_FILES = {"earlier_tries", "events.jsonl", "log.txt", "provenance.json"}
ROUNDS = 5
# Both the momentum and the dropout make the training depend on more than the weights.
SETTINGS = (
    "selection.mechanism=baseline_fedavg",
    f"fl.T={ROUNDS}",
    "log.save_every=2",
    "train.momentum=0.9",
    "model.dropout=0.2",
    "model.mlp.hidden=[8, 4]",
)
# The exit status of a program that ended without a warning.
POWER_CUT = 9

# The moments of a run, each as the module and the name of a function that is called there. The
# first four are reached in every round, the others once, after the last one.
MOMENTS: dict[str, tuple[ModuleType, str]] = {
    "selection": (round_steps, "select_stations"),
    "averaging": (round_steps, "check_updates"),
    "scoring": (round_steps, "score_validation"),
    "log": (round_steps, "log_round"),
    "summary": (engine_run, "run_measures"),
    "tables": (runlog, "table_bytes"),
    "model": (engine_run, "write_final_model"),
    "last_step": (run_folder, "_flush_folder"),
}


@contextmanager
def signals_as_in_a_terminal() -> Iterator[None]:
    """Have the programs started inside the block take Ctrl+C and a closed terminal as usual.

    A shell that runs the tests in the background has them ignore Ctrl+C, and ``nohup`` a closed
    terminal. A new process would do the same.
    """
    usual: dict[int, Any] = {signal.SIGINT: signal.default_int_handler}
    if sys.platform != "win32":
        usual[signal.SIGHUP] = signal.SIG_DFL
    before = {number: signal.signal(number, handler) for number, handler in usual.items()}
    try:
        yield
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)


def stoppable_config(root: Path, *overrides: str) -> ResolvedConfig:
    """Return a short run that saves a point after rounds 2, 4 and 5.

    Args:
        root: the made-up dataset.
        *overrides: further ``key=value`` strings, applied last.
    """
    return small_config(root, *SETTINGS, *overrides)


def press_ctrl_c(*_: object, **__: object) -> None:
    """Do what Ctrl+C does."""
    raise KeyboardInterrupt


def cut_the_power(*_: object, **__: object) -> None:
    """End the program on the spot, without any clean-up."""
    os._exit(POWER_CUT)


def stop_at(
    patch: pytest.MonkeyPatch,
    place: ModuleType,
    name: str,
    call: int,
    stop: Callable[[], None] = press_ctrl_c,
) -> None:
    """Stop a run when a function is called for the n-th time from now.

    Args:
        patch: puts the function back afterwards.
        place: the module whose function is watched.
        name: the function.
        call: n, from 1.
        stop: what happens then.
    """
    real, calls = getattr(place, name), 0

    def watched(*arguments: Any, **named: Any) -> Any:
        """Count the calls and stop in time."""
        nonlocal calls
        calls += 1
        if calls == call:
            stop()
        return real(*arguments, **named)

    patch.setattr(place, name, watched)


def rounds_played(patch: pytest.MonkeyPatch) -> list[int]:
    """Return a list that gets the number of every round that is opened from now on."""
    numbers: list[int] = []
    real = round_steps.select_stations

    def noting(simulation: Any, round_number: int, *rest: Any) -> list[int]:
        """Note the round and select as usual."""
        numbers.append(round_number)
        return real(simulation, round_number, *rest)

    patch.setattr(round_steps, "select_stations", noting)
    return numbers


def unfinished(out: Path) -> Path:
    """Return the folder that a stopped run leaves."""
    return out.with_name(f"unfinished_{out.name}")


def points(out: Path) -> list[Path]:
    """List the saved points of a stopped run, the oldest first."""
    return sorted((unfinished(out) / "saved_points").glob("*"))


def assert_same_results(continued: Path, never_stopped: Path) -> None:
    """Check that a run that went on ended like one that was never stopped, and kept no points."""
    assert differing_files(continued, never_stopped) <= HISTORY_FILES
    assert not (continued / "saved_points").exists()


def main() -> None:
    """Play a run in a program of its own and cut its power at a moment (``python -m``).

    The arguments are the dataset, the run folder, the module and the function, and which call.
    """
    root, out, place, name, call = sys.argv[1:]
    with pytest.MonkeyPatch.context() as patch:
        stop_at(patch, sys.modules[place], name, int(call), cut_the_power)
        NativeEngine(Path(root)).run(
            stoppable_config(Path(root), "engine.name=native"), 0, Path(out)
        )


if __name__ == "__main__":
    main()
