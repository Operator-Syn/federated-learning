"""The Flower engine with Flower's own simulation and its worker processes (T-ENG-06, #71).

Each run here starts and stops worker processes, which takes several seconds, so this file holds
only what needs them. The rest is in ``test_engine_flower.py``.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import suppress
from functools import partial
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING

import pandas as pd
import psutil
import pytest

from ambagai.config.schema import ResolvedConfig
from ambagai.engine import updates
from ambagai.engine.flower import ending, runtime
from ambagai.engine.flower.grid import WaitingGrid
from ambagai.engine.flower_adapter import FlowerEngine
from ambagai.engine.native import NativeEngine
from tests.engine_faults import (
    KILL_ONCE_VARIABLE,
    TRAINING_VARIABLE,
    dies_at_bhs05_and_hangs_at_bhs06,
    fails_at_bhs05_and_bhs06,
    is_killed_after_epoch_1_at_bhs05,
    is_killed_once,
)
from tests.needs_ray import WITHOUT_RAY
from tests.run_folders import differing_files
from tests.small_dataset import small_config
from tests.stopped_runs import points, signals_as_in_a_terminal

if TYPE_CHECKING:
    # Imported for real only after ambagai.engine.flower, which switches off Flower's usage reports.
    from flwr.serverapp import Grid

ray = pytest.importorskip("ray", reason=WITHOUT_RAY, exc_type=ModuleNotFoundError)

ENGINE_FILES = {
    "config.resolved.yaml",
    "events.jsonl",
    "log.txt",
    "provenance.json",
    "summary.json",
}
FAILURES_FILE = "training_failures.parquet"


def ten_rounds(root: Path, *overrides: str) -> ResolvedConfig:
    """The 10-round baseline of #71 on the small dataset."""
    return small_config(root, "selection.mechanism=baseline_fedavg", "fl.T=10", *overrides)


def everyone_online(root: Path) -> ResolvedConfig:
    """The same run with every station online, so that round 1 keeps both of two workers busy."""
    return ten_rounds(root, "availability.scenario=S0", "engine.workers=2")


def running_processes() -> set[int]:
    """List the living processes this one started, directly or not."""
    children = psutil.Process().children(recursive=True)
    return {child.pid for child in children if child.status() != psutil.STATUS_ZOMBIE}


@pytest.fixture
def scratch(monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Give the runs of one test a place of their own for scratch folders, so that other runs on
    this computer don't matter. Its path is short, as Ray needs it."""
    with tempfile.TemporaryDirectory(prefix="t", dir=runtime._SCRATCH_PLACE) as place:
        monkeypatch.setattr(runtime, "_SCRATCH_PLACE", place)
        yield Path(place)


@pytest.fixture
def leaves_nothing_behind(scratch: Path) -> Iterator[None]:
    """Check that no process and no scratch folder is left the moment a run is over, and that
    PYTHONPATH is what it was."""
    processes = running_processes()
    python_path = os.environ.get("PYTHONPATH")
    yield
    assert not ray.is_initialized()
    assert running_processes() <= processes
    assert not list(scratch.iterdir())
    assert os.environ.get("PYTHONPATH") == python_path


def test_flower_equals_native_with_any_number_of_workers_and_after_a_kill(
    small_dataset: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    leaves_nothing_behind: None,
) -> None:
    """One worker, and three of which one is killed in the middle of a training: the stations, the
    records and the final model are the native engine's, byte for byte."""
    native, one, three = (tmp_path / name for name in ("native", "one", "three"))
    NativeEngine(small_dataset).run(ten_rounds(small_dataset, "engine.name=native"), 0, native)
    FlowerEngine(small_dataset).run(ten_rounds(small_dataset, "engine.workers=1"), 0, one)
    marker = tmp_path / "killed"
    monkeypatch.setenv(KILL_ONCE_VARIABLE, str(marker))
    three_workers = ten_rounds(small_dataset, "engine.workers=3")
    FlowerEngine(small_dataset, train=is_killed_once).run(three_workers, 0, three)
    assert marker.exists()
    assert differing_files(native, one) <= ENGINE_FILES
    assert differing_files(native, three) <= {*ENGINE_FILES, FAILURES_FILE}
    failures = pd.read_parquet(three / FAILURES_FILE)
    assert failures[["attempt", "kind", "outcome"]].to_numpy().tolist() == [
        [1, "worker_died", "recovered"]
    ]


def test_a_killed_worker_s_station_goes_on_after_its_last_epoch(
    small_dataset: Path, tmp_path: Path, leaves_nothing_behind: None
) -> None:
    """The process is killed after station 4 saved epoch 1 of 3, in both rounds. A new process goes
    on from the file, and the results are those of a run without a failure, byte for byte."""
    settings = ("fl.K=47", "fl.T=2", "availability.scenario=S0", "engine.workers=2")
    settings = (*settings, "train.local_epochs=3", "train.momentum=0.9", "model.dropout=0.2")
    native, killed = tmp_path / "native", tmp_path / "killed"
    config = ten_rounds(small_dataset, *settings, "engine.name=native")
    NativeEngine(small_dataset).run(config, 0, native)
    engine = FlowerEngine(small_dataset, train=is_killed_after_epoch_1_at_bhs05)
    engine.run(ten_rounds(small_dataset, *settings), 0, killed)
    assert differing_files(native, killed) <= {*ENGINE_FILES, FAILURES_FILE}
    failures = pd.read_parquet(killed / FAILURES_FILE)
    assert failures[["round", "station", "kind", "epochs_kept"]].to_numpy().tolist() == [
        [1, 4, "worker_died", 1],
        [2, 4, "worker_died", 1],
    ]


class ShortOfPatienceAtTheEnd(WaitingGrid):
    """Waits for as long as a real run does, except for the one station that never comes back.

    With a short limit for everything, a new worker that starts slowly on a busy computer would be
    taken for a station that hangs.
    """

    def __init__(
        self,
        hanging: Path,
        grid: Grid,
        stopped: Event,
        patience_s: float,
        replace_workers: Callable[[], None],
    ) -> None:
        """Wrap Flower's grid as the engine does.

        Args:
            hanging: the file that the station creates when it starts to hang.
            grid: see :class:`WaitingGrid`, like the others.
            stopped: see there.
            patience_s: see there.
            replace_workers: see there.
        """

        def replace_and_forget() -> None:
            """Replace the workers. A new one says again when the station hangs in it."""
            hanging.unlink(missing_ok=True)
            replace_workers()

        super().__init__(grid, stopped, patience_s, replace_and_forget)
        self._hanging = hanging
        self._usual_patience_s = patience_s

    def _keep_looking(
        self, look: Callable[[], bool], waiting_for: Callable[[], str], replacements: int
    ) -> None:
        """Wait as usual, but only two seconds once nobody but the hanging station is left."""

        def watched() -> str:
            """Say what is missing, and set the patience for it."""
            missing = waiting_for()
            is_alone = missing == "the replies of 1 stations" and self._hanging.exists()
            self._patience_s = 2.0 if is_alone else self._usual_patience_s
            return missing

        super()._keep_looking(look, watched, replacements)


def test_a_station_whose_process_dies_or_never_ends_is_skipped(
    small_dataset: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    leaves_nothing_behind: None,
) -> None:
    """Station 4 kills its worker process at both tries and station 5 never comes back. The round
    goes on without them, with the result of the native engine for two stations that fail."""
    everyone = ("fl.K=47", "fl.T=1", "availability.scenario=S0", "engine.workers=2")
    monkeypatch.setattr(updates, "local_train", fails_at_bhs05_and_bhs06)
    native, flower = tmp_path / "native", tmp_path / "flower"
    config = ten_rounds(small_dataset, *everyone, "engine.name=native")
    NativeEngine(small_dataset).run(config, 0, native)
    hanging = tmp_path / "hanging"
    monkeypatch.setenv(TRAINING_VARIABLE, str(hanging))
    monkeypatch.setattr(runtime, "WaitingGrid", partial(ShortOfPatienceAtTheEnd, hanging))
    engine = FlowerEngine(small_dataset, train=dies_at_bhs05_and_hangs_at_bhs06)
    engine.run(ten_rounds(small_dataset, *everyone), 0, flower)
    assert differing_files(native, flower) <= {*ENGINE_FILES, FAILURES_FILE}
    failures = pd.read_parquet(flower / FAILURES_FILE)
    assert list(zip(failures["station"], failures["kind"], strict=True)) == [
        (4, "worker_died"),
        (4, "worker_died"),
        (5, "no_answer"),
        (5, "no_answer"),
    ]


# Runs the engine in a program of its own, so that a test can stop that program.
RUN_ALONE = """
import sys
from pathlib import Path
from ambagai.engine.flower import ending, runtime
from ambagai.engine.flower.grid import WaitingGrid
from ambagai.engine.flower_adapter import FlowerEngine
from tests import engine_faults
from tests.test_engine_flower_processes import everyone_online

root, out, train = Path(sys.argv[1]), Path(sys.argv[2]), getattr(engine_faults, sys.argv[3])
ending._GRACE_S = float(sys.argv[4])
runtime._SCRATCH_PLACE = sys.argv[5]
FlowerEngine(root, train=train).run(everyone_online(root), 0, out)
"""


def wait_for(ready: Callable[[], bool], program: subprocess.Popen[bytes]) -> None:
    """Wait until a program that is still running has come to a certain point."""
    give_up = time.monotonic() + 90
    while not ready():
        assert program.poll() is None and time.monotonic() < give_up, "never came to this point"
        time.sleep(0.01)


def names_in_the_group_of(program: subprocess.Popen[bytes]) -> set[str]:
    """Name the processes that get a signal sent to the program's group, as in a terminal."""
    names = set()
    for process in psutil.Process(program.pid).children(recursive=True):
        with suppress(psutil.Error, ProcessLookupError):
            if os.getpgid(process.pid) == program.pid:
                names.add(" ".join(process.cmdline()))
    return names


def stop_again_and_again(program: subprocess.Popen[bytes], sent: signal.Signals) -> int:
    """Send a signal to a program and its group twice, the stop signal again and again until the
    program has ended, and return its status."""
    for _ in range(2):
        os.killpg(program.pid, sent)
        time.sleep(0.2)
    give_up = time.monotonic() + 60
    while program.poll() is None:
        assert time.monotonic() < give_up, "the program did not end"
        if sent == signal.SIGTERM:
            program.send_signal(sent)
        time.sleep(0.05)
    return program.returncode


def is_starting_ray(program: subprocess.Popen[bytes]) -> bool:
    """Say whether Ray is just starting its own processes, which come before the workers."""
    with suppress(psutil.Error):
        children = psutil.Process(program.pid).children(recursive=True)
        return any("gcs_server" in "".join(child.cmdline()[:1]) for child in children)
    return False


@pytest.mark.parametrize(
    ("sent", "moment", "train", "grace"),
    [
        (signal.SIGINT, "training", "takes_three_seconds", "30"),
        (signal.SIGTERM, "training", "never_ends", "2"),
        (signal.SIGTERM, "start", "never_ends", "2"),
        (signal.SIGHUP, "training", "takes_three_seconds", "30"),
    ],
    ids=[
        "ctrl_c",
        "stop_signal_and_a_stuck_station",
        "stop_signal_while_ray_starts",
        "closed_terminal",
    ],
)
def test_a_stopped_run_ends_in_good_order_and_leaves_nothing_behind(
    small_dataset: Path,
    tmp_path: Path,
    scratch: Path,
    sent: signal.Signals,
    moment: str,
    train: str,
    grace: str,
) -> None:
    """The stop comes while two stations are training, or while Ray starts and has not let Python
    run for some seconds. As in a terminal it goes to the program's whole group, and it is repeated.
    The program ends by itself with the usual status, even when a station would train forever. Its
    log says why. None of its processes is left at that moment, nor one of its temporary folders."""
    training, out = tmp_path / "training", tmp_path / "run"
    arguments = [str(small_dataset), str(out), train, grace, str(scratch)]
    with signals_as_in_a_terminal():
        program = subprocess.Popen(
            [sys.executable, "-c", RUN_ALONE, *arguments],
            env={**os.environ, TRAINING_VARIABLE: str(training), "TMPDIR": str(scratch)},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            # A group of its own, so that the signal does not reach the tests as well.
            start_new_session=True,
        )
    try:
        if moment == "training":
            wait_for(training.exists, program)
        else:
            wait_for(lambda: is_starting_ray(program), program)
        started = psutil.Process(program.pid).children(recursive=True)
        assert not {name for name in names_in_the_group_of(program) if "ray" in name}
        status = stop_again_and_again(program, sent)
        assert status == (-sent if sent == signal.SIGINT else 128 + sent)
    finally:
        program.kill()
    assert started and not any(ending._is_running(process) for process in started)
    assert not [path for path in scratch.iterdir() if path.name.startswith(("ray-", "attempts-"))]
    assert not out.exists()
    [log] = tmp_path.rglob("log.txt")
    reason = "KeyboardInterrupt" if sent == signal.SIGINT else "StopSignal"
    assert f"stopped: {reason}" in log.read_text()


# One run with one worker, as a plan starts several of them at once.
RUN_ONE_OF_FOUR = """
import sys
from pathlib import Path
from ambagai.engine.flower import runtime
from ambagai.engine.flower_adapter import FlowerEngine
from tests.test_engine_flower_processes import one_of_four

root, out, seed = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
runtime._SCRATCH_PLACE = sys.argv[4]
FlowerEngine(root).run(one_of_four(root), seed, out)
"""
# Long enough that no run is over before all four have been stopped.
MANY_ROUNDS = 40


def one_of_four(root: Path, *overrides: str) -> ResolvedConfig:
    """Forty rounds with one worker and a saved point after every round."""
    return ten_rounds(
        root, f"fl.T={MANY_ROUNDS}", "engine.workers=1", "log.save_every=1", *overrides
    )


def start_four(root: Path, folders: list[Path], scratch: Path) -> list[subprocess.Popen[bytes]]:
    """Start four runs at the same moment, with the seeds 0 to 3."""
    with signals_as_in_a_terminal():
        return [
            subprocess.Popen(
                [sys.executable, "-c", RUN_ONE_OF_FOUR, *map(str, (root, out, seed, scratch))],
                env={**os.environ, "TMPDIR": str(scratch)},
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            for seed, out in enumerate(folders)
        ]


def finished_points(out: Path) -> list[Path]:
    """List the saved points of a run that is going, without one that is being written."""
    return [point for point in points(out) if point.suffix == ".point"]


def cut_the_power(program: subprocess.Popen[bytes]) -> None:
    """Kill a program and every process it started, all without a warning."""
    processes = [*psutil.Process(program.pid).children(recursive=True), program]
    for process in processes:
        with suppress(psutil.Error):
            process.kill()
    program.wait(timeout=60)


def test_four_runs_side_by_side_go_on_and_never_mix_their_points(
    small_dataset: Path, tmp_path: Path, scratch: Path
) -> None:
    """All four are stopped in the middle, two by Ctrl+C and two like a power cut, and are started
    again together. Each ends like a run of its seed that was never stopped, on the native
    engine."""
    # As in a plan: one folder of runs of one condition, one folder per seed.
    folders = [tmp_path / "runs" / f"seed_{seed}" for seed in range(4)]
    programs = start_four(small_dataset, folders, scratch)
    try:
        for program, out in zip(programs, folders, strict=True):
            wait_for(lambda out=out: len(finished_points(out)) >= 2, program)
        for program in programs[:2]:
            program.send_signal(signal.SIGINT)
        for program in programs[2:]:
            cut_the_power(program)
        assert [program.wait(timeout=60) for program in programs[:2]] == [-signal.SIGINT] * 2
        assert not any(out.exists() for out in folders)
        programs = start_four(small_dataset, folders, scratch)
        assert [program.wait(timeout=240) for program in programs] == [0] * 4
    finally:
        for program in programs:
            program.kill()
    for seed, out in enumerate(folders):
        native = tmp_path / "native" / str(seed)
        config = one_of_four(small_dataset, "engine.name=native")
        NativeEngine(small_dataset).run(config, seed, native)
        assert differing_files(native, out) <= {*ENGINE_FILES, "earlier_tries"}
        hashes = [
            json.loads((folder / "summary.json").read_text())["final_model_hash"]
            for folder in (native, out)
        ]
        assert hashes[0] == hashes[1]
        [went_on] = json.loads((out / "provenance.json").read_text())["continued"]
        assert 2 <= went_on["after_round"] < MANY_ROUNDS and went_on["saved_by_try"] == 1
