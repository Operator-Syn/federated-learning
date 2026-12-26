"""The second try of a station that fails, and what is kept about the first (plan chapter 09)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path, PureWindowsPath

import pytest

from ambagai.engine.attempts import AttemptLog, StationTraining, train_station
from ambagai.engine.flower.attempt_files import AttemptFiles, give_up_on_open_attempts
from ambagai.logging.training_failures import describe_error, without_folders
from ambagai.training.local import LocalUpdate

UPDATE = LocalUpdate([], n_rows=5, mean_loss=0.5)


def failing(times: int, error: BaseException) -> Callable[[], LocalUpdate]:
    """A training that fails a number of times and then works."""
    left = [error] * times

    def train() -> LocalUpdate:
        """Raise the next error, or return the update."""
        if left:
            raise left.pop()
        return UPDATE

    return train


# ------------------------------------------------------------------------------- the second try
@pytest.mark.parametrize(("times", "works"), [(0, True), (1, True), (2, False), (3, False)])
def test_a_station_gets_two_tries(times: int, works: bool) -> None:
    """One failure is recovered from, two are not, and there is no third try."""
    training = train_station(failing(times, MemoryError("full")), 5)
    assert training.update is (UPDATE if works else None)
    assert [f.attempt for f in training.failures] == list(range(1, min(times, 2) + 1))
    assert all((f.kind, f.error, f.message) == ("error", "MemoryError", "full")
               for f in training.failures)  # fmt: skip


def test_ctrl_c_is_not_a_failure() -> None:
    """It ends the run at once."""
    with pytest.raises(KeyboardInterrupt):
        train_station(failing(1, KeyboardInterrupt()), 5)


def test_an_update_from_other_rows_is_a_failure() -> None:
    """The station says 5 rows and the server counted 6."""
    training = train_station(lambda: UPDATE, 6)
    assert training.update is None and training.failures[1].error == "RowCountError"
    assert "trained on 5 rows instead of 6" in training.failures[1].message


# --------------------------------------------------------------------------- the words on record
@pytest.mark.parametrize(
    ("text", "short"),
    [
        ("No such file: '/home/some one/data set/x.parquet'", "No such file: 'x.parquet'"),
        ("cannot read /mnt/a/b.csv, sorry", "cannot read b.csv, sorry"),
        (r"'C:\\Users\\someone\\x.txt' is missing", "'x.txt' is missing"),
        ("C:\\Users\\someone\\x.txt is missing", "x.txt is missing"),
        ("3 / 4 of n(s)/N(t) and and/or", "3 / 4 of n(s)/N(t) and and/or"),
    ],
)
def test_folder_names_are_left_out(text: str, short: str) -> None:
    """They can name a person or a computer. Other slashes stay."""
    assert without_folders(text) == short


@pytest.mark.parametrize(
    ("text", "short"),
    [
        ("'/home/some one/code/data/x.csv' is missing", "'x.csv' is missing"),
        ("'/home/some one/x.csv' is missing", "'x.csv' is missing"),
        ("cannot open /home/some one/code/x.csv", "cannot open x.csv"),
        ("no room in /home/some one", "no room in ~"),
    ],
)
def test_the_home_folder_is_left_out_too(
    text: str, short: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A clone in the home folder gives the same words as one anywhere else."""
    monkeypatch.setattr(Path, "home", lambda: Path("/home/some one"))
    assert without_folders(text) == short


@pytest.mark.parametrize(
    ("text", "short"),
    [
        (r"cannot open C:\Users\some one\code\x.csv", "cannot open x.csv"),
        ("cannot open C:/Users/some one/code/x.csv", "cannot open x.csv"),
        (r"no room in C:\Users\some one", "no room in ~"),
        (r"no room in 'C:\\Users\\some one'", "no room in '~'"),
    ],
)
def test_the_home_folder_on_windows_is_left_out_too(
    text: str, short: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows has three ways to write the same folder, and each one names the person."""
    monkeypatch.setattr(Path, "home", lambda: PureWindowsPath(r"C:\Users\some one"))
    assert without_folders(text) == short


def test_an_error_keeps_the_errors_that_led_to_it() -> None:
    """The details have both, each with its file and line."""
    try:
        try:
            raise OSError("disk")
        except OSError as cause:
            raise ValueError("rows") from cause
    except ValueError as error:
        details = describe_error(1, error).details
    assert "OSError: disk" in details and "ValueError: rows" in details
    assert details.count('File "test_engine_attempts.py"') == 2


# ------------------------------------------------------------------------- tries across processes
class ProcessDied(BaseException):
    """Stands for the end of a worker process: nothing after it runs."""


def try_until_it_dies(folder: Path) -> None:
    """Begin a try in a process that ends in the middle of it."""
    with pytest.raises(ProcessDied):
        train_station(failing(1, ProcessDied()), 5, AttemptFiles(folder, 3, 12))


def test_a_new_process_knows_of_the_try_before_it(tmp_path: Path) -> None:
    """One death leaves a second try. The answer names the first, and the note is gone."""
    try_until_it_dies(tmp_path)
    training = train_station(lambda: UPDATE, 5, AttemptFiles(tmp_path, 3, 12))
    assert training.update is UPDATE
    assert [(f.attempt, f.kind) for f in training.failures] == [(1, "worker_died")]
    assert list(tmp_path.iterdir()) == []


def test_after_two_deaths_the_station_does_not_train_again(tmp_path: Path) -> None:
    """Otherwise one station could kill its worker for ever."""
    try_until_it_dies(tmp_path)
    try_until_it_dies(tmp_path)
    training = train_station(failing(1, AssertionError()), 5, AttemptFiles(tmp_path, 3, 12))
    assert training.update is None
    assert [f.kind for f in training.failures] == ["worker_died", "worker_died"]


def test_an_error_is_still_known_after_a_death(tmp_path: Path) -> None:
    """The first try raises an error, the second kills the process."""
    errors: list[BaseException] = [ProcessDied(), ValueError("bad")]

    def train() -> LocalUpdate:
        """Raise the next one."""
        raise errors.pop()

    with pytest.raises(ProcessDied):
        train_station(train, 5, AttemptFiles(tmp_path, 3, 12))
    failures = AttemptFiles(tmp_path, 3, 12).failures
    assert [(f.kind, f.message) for f in failures][0] == ("error", "bad")
    assert failures[1].kind == "worker_died" and "ValueError: bad" in failures[0].details


def test_a_try_that_never_ends_is_told_apart_from_a_death(tmp_path: Path) -> None:
    """The server writes it down before it has the process killed."""
    try_until_it_dies(tmp_path)
    give_up_on_open_attempts(tmp_path)
    assert [f.kind for f in AttemptFiles(tmp_path, 3, 12).failures] == ["no_answer"]


def test_stations_and_rounds_do_not_share_their_tries(tmp_path: Path) -> None:
    """Round 3, station 12 has nothing to do with round 31, station 2 or station 1."""
    try_until_it_dies(tmp_path)
    for round_number, station in [(31, 2), (3, 1), (4, 12), (13, 12)]:
        assert AttemptFiles(tmp_path, round_number, station).failures == []


def test_a_training_without_failures_says_so() -> None:
    """The usual case."""
    assert train_station(lambda: UPDATE, 5, AttemptLog()) == StationTraining(UPDATE)
