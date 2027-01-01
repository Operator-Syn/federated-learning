"""A station that fails goes on from its last saved point, on both engines (plan chapter 09)."""

from __future__ import annotations

import errno
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ambagai.checkpoints import point_file
from ambagai.config.schema import ResolvedConfig
from ambagai.engine import flower_adapter, training_points, updates
from ambagai.engine.attempts import AttemptLog, train_station
from ambagai.engine.flower.attempt_files import AttemptFiles
from ambagai.engine.flower.station import TrainStation
from ambagai.engine.flower_adapter import FlowerEngine
from ambagai.engine.native import NativeEngine
from ambagai.engine.training_points import FilePoint
from ambagai.training.local import LocalUpdate, local_train
from ambagai.training.saved_state import TrainingState
from tests.engine_faults import fails_after_epoch_1_at_bhs05
from tests.in_process_grid import InProcessSimulation
from tests.run_folders import differing_files
from tests.small_dataset import small_config

FAILURES_FILE = "training_failures.parquet"
SUMMARY_FILE = "summary.json"
# What a station that recovers may change in a run folder.
ON_RECORD = {FAILURES_FILE, SUMMARY_FILE, "log.txt", "events.jsonl", "provenance.json"}
COUNTS = ("n_failed_attempts", "n_recovered_trainings")


def config_for(root: Path, engine: str) -> ResolvedConfig:
    """Three rounds with every station selected and online, three epochs each, dropout, momentum."""
    return small_config(
        root,
        f"engine.name={engine}",
        "selection.mechanism=baseline_fedavg",
        "availability.scenario=S0",
        "fl.K=47",
        "fl.T=3",
        "train.local_epochs=3",
        "train.momentum=0.9",
        "model.dropout=0.2",
    )


def run(
    engine: str, root: Path, out: Path, train: TrainStation, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Do one run on an engine with a training function, Flower's clients in this process."""
    config = config_for(root, engine)
    with monkeypatch.context() as patch:
        if engine == "native":
            patch.setattr(updates, "local_train", train)
            NativeEngine(root).run(config, 0, out)
        else:
            patch.setattr(flower_adapter, "simulate", InProcessSimulation())
            FlowerEngine(root, train=train).run(config, 0, out)
    return out


def results_of(folder: Path) -> dict[str, object]:
    """The summary without the counts of failed tries."""
    summary = json.loads((folder / SUMMARY_FILE).read_text())
    return {name: value for name, value in summary.items() if name not in COUNTS}


# ------------------------------------------------------------------------------- the whole run
@pytest.mark.parametrize("engine", ["native", "flower"])
def test_a_station_that_goes_on_changes_no_result(
    small_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    """Station 4 fails after epoch 1 in every round. Every table, the model and every score equal
    those of a run without a failure, and the records say where each second try began."""
    if engine == "flower":
        pytest.importorskip("ray", exc_type=ModuleNotFoundError)
    smooth = run(engine, small_dataset, tmp_path / "smooth", local_train, monkeypatch)
    broken = run(
        engine, small_dataset, tmp_path / "broken", fails_after_epoch_1_at_bhs05, monkeypatch
    )
    assert differing_files(smooth, broken) == ON_RECORD
    assert results_of(smooth) == results_of(broken)
    failures = pd.read_parquet(broken / FAILURES_FILE)
    assert failures[["round", "station", "epochs_kept", "outcome"]].to_numpy().tolist() == [
        [number, 4, 1, "recovered"] for number in (1, 2, 3)
    ]
    log = (broken / "log.txt").read_text()
    assert "round 2: station 4, try 1 failed (MemoryError: made up)" in log
    assert log.count("the next try worked (continued after epoch 1)") == 3


# ------------------------------------------------------------------------------- one training
def a_state(key: str, epochs: int) -> TrainingState:
    """A state with nothing in it but its key and its epochs."""
    return TrainingState(key, (0.5,) * epochs, [], [], {}, np.zeros(1, dtype=np.uint8))


def saves_then_fails_once(
    attempts: AttemptLog, seen: list[int], between: Callable[[], None] = lambda: None
) -> Callable[[], LocalUpdate]:
    """A training that saves two epochs and fails at its first call, and works at its second.

    Args:
        attempts: where it saves.
        seen: gets the epoch each call goes on from.
        between: happens just before the failure.

    Returns:
        The training.
    """

    def train() -> LocalUpdate:
        """Try once."""
        state = attempts.resume("key")
        seen.append(state.epochs if state else 0)
        if len(seen) == 1:
            attempts.save(a_state("key", 2))
            between()
            raise ValueError("made up")
        return LocalUpdate([], n_rows=5, mean_loss=0.5)

    return train


def test_nothing_is_left_when_the_training_is_over(tmp_path: Path) -> None:
    """Neither the notes on the tries nor the saved point."""
    attempts, seen = AttemptFiles(tmp_path, 3, 12), []
    training = train_station(saves_then_fails_once(attempts, seen), 5, attempts)
    assert seen == [0, 2] and training.failures[0].epochs_kept == 2
    assert not list(tmp_path.iterdir())


def test_a_point_that_cannot_be_deleted_is_no_error_of_the_station(tmp_path: Path) -> None:
    """The system refuses to delete it, here because a folder has its name."""
    point = FilePoint(tmp_path / "station.point")
    (tmp_path / "station.point").mkdir()
    (tmp_path / "station.point.tmp").write_bytes(b"half")
    point.clear()
    assert [path.name for path in tmp_path.iterdir()] == ["station.point"]


def test_a_damaged_point_is_refused_and_named(tmp_path: Path) -> None:
    """The second try starts from the beginning and the record says why."""

    def damage() -> None:
        """Cut the file off, as a failing disk could."""
        [path] = tmp_path.glob("*.point")
        path.write_bytes(path.read_bytes()[:-5])

    attempts, seen = AttemptFiles(tmp_path, 3, 12), []
    training = train_station(saves_then_fails_once(attempts, seen, damage), 5, attempts)
    [failure] = training.failures
    assert seen == [0, 0] and training.update is not None
    assert failure.epochs_kept == 0 and "damaged" in failure.point_problem


def test_a_disk_that_takes_no_point_does_not_stop_the_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The training goes on without points. After a failure it starts again, and the record says
    why."""

    def full(path: Path, content: point_file.PointContent) -> None:
        """Refuse to write."""
        raise OSError(errno.ENOSPC, "no space left on device")

    monkeypatch.setattr(training_points, "write_point", full)
    attempts, seen = AttemptFiles(tmp_path, 3, 12), []
    training = train_station(saves_then_fails_once(attempts, seen), 5, attempts)
    assert seen == [0, 0] and training.update is not None
    assert training.failures[0].point_problem == "it could not be written (OSError)"


class ProcessDied(BaseException):
    """Stands for the end of a worker process: nothing after it runs."""


def test_what_was_kept_is_known_after_a_second_death(tmp_path: Path) -> None:
    """The first process dies after two epochs, the second goes on from there and dies too."""

    def die() -> None:
        """End the process."""
        raise ProcessDied

    first = AttemptFiles(tmp_path, 3, 12)
    with pytest.raises(ProcessDied):
        train_station(saves_then_fails_once(first, [], die), 5, first)
    second = AttemptFiles(tmp_path, 3, 12)

    def goes_on_and_dies() -> LocalUpdate:
        """Take the point and end."""
        state = second.resume("key")
        assert state is not None and state.epochs == 2
        raise ProcessDied

    with pytest.raises(ProcessDied):
        train_station(goes_on_and_dies, 5, second)
    third = AttemptFiles(tmp_path, 3, 12)
    training = train_station(lambda: pytest.fail("a third try"), 5, third)
    assert [(f.kind, f.epochs_kept) for f in training.failures] == [
        ("worker_died", 2),
        ("worker_died", 0),
    ]


def test_stations_and_rounds_do_not_share_their_points(tmp_path: Path) -> None:
    """Round 3, station 12 is not round 13, station 12, and clearing one leaves the other."""
    one, other = AttemptFiles(tmp_path, 3, 12), AttemptFiles(tmp_path, 13, 12)
    one.save(a_state("one", 1))
    other.save(a_state("other", 2))
    one.close()
    assert [path.name for path in tmp_path.iterdir()] == ["13-12.point"]
