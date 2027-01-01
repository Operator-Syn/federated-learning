"""Every command ends in good order when the computer or a closed terminal stops it, and says so."""

from __future__ import annotations

import json
import logging
import os
import signal
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest
from typer.testing import CliRunner

from ambagai.cli import app
from ambagai.data import pipeline
from ambagai.engine import native
from ambagai.logging import command_log, run_folder
from ambagai.logging.log_files import EVENTS_FILE, LOG_FILE
from ambagai.logging.outputs import PACKAGE_LOGGER
from ambagai.logging.read_events import read_events
from ambagai.stop_signal import StopSignal, ignore_stop_signals, stops_in_good_order
from tests.small_dataset import data_overrides

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="Windows ends a program without asking it"
)
STOPPED = 128 + signal.SIGTERM
# By name, because Windows has no SIGHUP and reads this file too.
BOTH = ("SIGTERM", "SIGHUP")


@pytest.fixture(autouse=True)
def same_handling_afterwards() -> Iterator[None]:
    """A stopped program ignores the signals until it is gone. The tests go on and set them back.

    Each test begins like a program in a terminal, also when ``nohup`` started the tests.
    """
    before = {name: signal.getsignal(getattr(signal, name)) for name in BOTH}
    signal.signal(signal.SIGHUP, signal.SIG_DFL)
    yield
    for name, handler in before.items():
        signal.signal(getattr(signal, name), handler)


def send(name: str) -> None:
    """Send this program a signal."""
    os.kill(os.getpid(), getattr(signal, name))


def stop_twice(*_: object, **__: object) -> None:
    """Get the stop signal, and once more on the way out, as some schedulers do."""
    try:
        send("SIGTERM")
    finally:
        send("SIGTERM")


def close_the_terminal(*_: object, **__: object) -> None:
    """Get the signal of a closed terminal, and the stop signal of the plan on the way out."""
    try:
        send("SIGHUP")
    finally:
        send("SIGTERM")


def command(root: Path, *arguments: str) -> int:
    """Use ``ambagai`` on the made-up dataset and return its exit status."""
    sets = [part for item in data_overrides(root) for part in ("--set", item)]
    return CliRunner().invoke(app, [*arguments, *sets]).exit_code


def run_arguments(root: Path, out: Path) -> list[str]:
    """The arguments of a run of five rounds on the native engine."""
    config = root / "stopped.yaml"
    config.write_text(
        "fl: {T: 5}\nengine: {name: native}\nselection: {mechanism: baseline_fedavg}\n"
    )
    return ["run", "-c", str(config), "--seed", "0", "--out-dir", str(out)]


def test_a_stopped_run_keeps_its_rounds_and_says_why(
    small_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The folder keeps its unfinished name, and the run can be started again."""
    monkeypatch.chdir(small_dataset)
    real_round = native.play_round

    def stopped_in_round_three(*arguments: object) -> object:
        """Play two rounds and get the signal in the third."""
        if arguments[1] == 3:
            stop_twice()
        return real_round(*arguments)  # type: ignore[arg-type]

    out = tmp_path / "seed_0"
    monkeypatch.setattr(native, "play_round", stopped_in_round_three)
    assert command(small_dataset, *run_arguments(small_dataset, out)) == STOPPED
    assert not out.exists()
    events = read_events(tmp_path / "unfinished_seed_0" / EVENTS_FILE)
    assert len([event for event in events if event["event"] == "round_finished"]) == 2
    assert (events[-1]["event"], events[-1]["error"]["type"]) == ("stopped", "StopSignal")
    assert "the computer asked the program to stop" in events[-1]["message"]
    monkeypatch.setattr(native, "play_round", real_round)
    assert command(small_dataset, *run_arguments(small_dataset, out)) == 0
    assert (out / "earlier_tries/1" / LOG_FILE).is_file()


def test_a_run_whose_terminal_is_closed_says_so_and_goes_on_when_started_again(
    small_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It ends like a run that is stopped with Ctrl+C: a saved point and the reason in the log."""
    monkeypatch.chdir(small_dataset)
    real_round = native.play_round

    def closed_in_round_three(*arguments: object) -> object:
        """Play two rounds and lose the terminal in the third."""
        if arguments[1] == 3:
            close_the_terminal()
        return real_round(*arguments)  # type: ignore[arg-type]

    out = tmp_path / "seed_0"
    with monkeypatch.context() as patched:
        patched.setattr(native, "play_round", closed_in_round_three)
        assert command(small_dataset, *run_arguments(small_dataset, out)) == 128 + signal.SIGHUP
    events = read_events(tmp_path / "unfinished_seed_0" / EVENTS_FILE)
    assert (events[-1]["event"], events[-1]["error"]["type"]) == ("stopped", "StopSignal")
    assert "the terminal was closed" in events[-1]["message"]
    assert command(small_dataset, *run_arguments(small_dataset, out)) == 0
    [went_on] = json.loads((out / "provenance.json").read_text())["continued"]
    assert went_on["after_round"] == 2


def test_a_run_stopped_in_its_first_moment_says_why(
    small_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its log is open by then, but the run has not begun. The next try finds the folder free."""
    monkeypatch.chdir(small_dataset)
    out = tmp_path / "seed_0"
    with monkeypatch.context() as patched:
        patched.setattr(run_folder, "log_command_start", stop_twice)
        assert command(small_dataset, *run_arguments(small_dataset, out)) == STOPPED
    [stopped] = read_events(tmp_path / "unfinished_seed_0" / EVENTS_FILE)
    assert (stopped["event"], stopped["error"]["type"]) == ("stopped", "StopSignal")
    assert command(small_dataset, *run_arguments(small_dataset, out)) == 0


def test_a_run_stopped_during_its_last_step_says_why(
    small_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its log is closed by then, because the folder is about to get its final name."""
    monkeypatch.chdir(small_dataset)
    monkeypatch.setattr(run_folder, "_flush_folder", stop_twice)
    out = tmp_path / "seed_0"
    assert command(small_dataset, *run_arguments(small_dataset, out)) == STOPPED
    assert not out.exists()
    log = (tmp_path / "unfinished_seed_0" / LOG_FILE).read_text()
    assert log.index("finished run") < log.index("stopped: StopSignal")


@pytest.mark.parametrize(
    ("place", "step"), [(command_log, "log_command_start"), (pipeline, "build")]
)
def test_a_stopped_data_command_says_why(
    small_dataset: Path, monkeypatch: pytest.MonkeyPatch, place: ModuleType, step: str
) -> None:
    """Such as a build on a computer that shuts down, also in the first moment of its log."""
    monkeypatch.chdir(small_dataset)
    monkeypatch.setattr(place, step, stop_twice)
    assert command(small_dataset, "data", "build") == STOPPED
    folder = max((small_dataset / "data/processed/logs").iterdir(), key=lambda path: path.name)
    assert "stopped: StopSignal" in (folder / LOG_FILE).read_text()


@pytest.mark.parametrize("name", BOTH)
def test_the_signal_does_what_it_did_before_once_a_command_is_over(name: str) -> None:
    """Also when an error ended the command."""
    number = getattr(signal, name)
    before = signal.getsignal(number)
    with stops_in_good_order():
        assert signal.getsignal(number) is not before
    assert signal.getsignal(number) is before
    with pytest.raises(ValueError), stops_in_good_order():
        raise ValueError
    assert signal.getsignal(number) is before


def test_a_command_started_with_nohup_outlasts_its_terminal() -> None:
    """``nohup`` has the program ignore a closed terminal. The stop signal still ends it."""
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    done = []
    with pytest.raises(StopSignal) as stopped, stops_in_good_order():
        send("SIGHUP")
        done.append("work after the terminal was closed")
        send("SIGTERM")
    assert done and stopped.value.code == STOPPED
    assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN


def test_a_system_without_sighup_has_the_stop_signal_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows has none, and the commands work there too."""
    with monkeypatch.context() as patched:
        patched.delattr(signal, "SIGHUP")
        with pytest.raises(StopSignal) as stopped, stops_in_good_order():
            send("SIGTERM")
        ignore_stop_signals()
    assert stopped.value.code == STOPPED
    assert signal.getsignal(signal.SIGHUP) is signal.SIG_DFL


def test_a_signal_inside_two_blocks_stays_ignored() -> None:
    """The Flower engine has a block of its own inside the command's."""
    with pytest.raises(StopSignal) as stopped, stops_in_good_order(), stops_in_good_order():
        stop_twice()
    assert stopped.value.code == STOPPED
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_IGN


@pytest.mark.parametrize("second", BOTH)
@pytest.mark.parametrize("first", BOTH)
def test_a_second_signal_does_not_cut_the_way_out_short(first: str, second: str) -> None:
    """What is left to do, such as writing the reason in the log, is done to the end. A run of a
    plan gets both signals when the terminal is closed: one from there and one from the plan."""
    done = []
    with pytest.raises(StopSignal) as stopped, stops_in_good_order():
        try:
            send(first)
        finally:
            send(second)
            done.append("the last words")
    assert done == ["the last words"]
    assert stopped.value.code == 128 + getattr(signal, first)


def test_another_thread_leaves_the_signal_alone() -> None:
    """Only the main thread may handle signals, so a run in another one goes on without this."""
    seen: list[object] = []

    def work() -> None:
        """Note what the signal does inside the block."""
        with stops_in_good_order():
            seen.append(signal.getsignal(signal.SIGTERM))

    before = signal.getsignal(signal.SIGTERM)
    thread = threading.Thread(target=work)
    thread.start()
    thread.join()
    assert seen == [before]
    assert not logging.getLogger(PACKAGE_LOGGER).handlers
