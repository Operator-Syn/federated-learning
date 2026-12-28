"""The log files of a command: what they hold, when, and what they leave behind."""

from __future__ import annotations

import logging
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import pytest

from ambagai.logging import outputs
from ambagai.logging.events import log_event
from ambagai.logging.log_files import EVENTS_FILE, LOG_FILE, LogFiles
from ambagai.logging.outputs import ScreenHandler, quiet_screen, show_on_screen
from ambagai.logging.read_events import read_events

LOGGER = logging.getLogger("ambagai.some.module")


def events_of(folder: Path) -> list[str]:
    """The event names of a log, in order."""
    return [event["event"] for event in read_events(folder / EVENTS_FILE)]


def test_both_files_get_every_event_of_the_package(tmp_path: Path) -> None:
    """Whatever module logs it; another program's lines stay out."""
    with LogFiles(tmp_path):
        log_event(LOGGER, "first", "one")
        log_event(LOGGER, "detail", "too fine", level=logging.DEBUG)
        logging.getLogger("other.library").warning("not ours")
        log_event(LOGGER, "second", "two")
    log_event(LOGGER, "late", "after the end")
    assert events_of(tmp_path) == ["first", "second"]
    lines = (tmp_path / LOG_FILE).read_text().splitlines()
    assert [line.split(" ", 2)[1:] for line in lines] == [["INFO", "one"], ["INFO", "two"]]


@pytest.mark.parametrize(
    ("level", "kept"), [("DEBUG", ["a", "b", "c"]), ("INFO", ["b", "c"]), ("WARNING", ["c"])]
)
def test_the_level_decides_what_is_kept(tmp_path: Path, level: str, kept: list[str]) -> None:
    """``log.level``."""
    with LogFiles(tmp_path, level):
        log_event(LOGGER, "a", "detail", level=logging.DEBUG)
        log_event(LOGGER, "b", "fact")
        log_event(LOGGER, "c", "problem", level=logging.WARNING)
    assert events_of(tmp_path) == kept


def test_warnings_of_libraries_are_kept(tmp_path: Path) -> None:
    """NumPy, pandas and torch warn through Python; the file names the place."""
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        with LogFiles(tmp_path):
            warnings.warn("divide by zero", RuntimeWarning, stacklevel=1)
    [event] = read_events(tmp_path / EVENTS_FILE)
    assert (event["event"], event["level"]) == ("python_warning", "WARNING")
    assert "RuntimeWarning: divide by zero" in event["message"]


@pytest.mark.parametrize("error", [ValueError("bad row"), KeyboardInterrupt(), SystemExit(143)])
def test_what_stopped_the_command_is_the_last_event(tmp_path: Path, error: BaseException) -> None:
    """The error goes on to the caller afterwards."""
    with pytest.raises(type(error)), LogFiles(tmp_path):
        log_event(LOGGER, "working", "busy")
        raise error
    *_, last = read_events(tmp_path / EVENTS_FILE)
    assert last["event"] == "stopped" and last["error"]["type"] == type(error).__name__
    assert "Traceback" in (tmp_path / LOG_FILE).read_text()


def test_closing_leaves_no_trace(tmp_path: Path) -> None:
    """The next command in the same process starts from a clean state."""
    logger = logging.getLogger(outputs.PACKAGE_LOGGER)
    before = (list(logger.handlers), logger.level, warnings.showwarning)
    log = LogFiles(tmp_path)
    log.open()
    log.close()
    log.close()
    assert (list(logger.handlers), logger.level, warnings.showwarning) == before


def test_reopening_continues_the_files(tmp_path: Path) -> None:
    """A run closes its log to move its folder, and opens it again when that fails."""
    log = LogFiles(tmp_path)
    for name in ("before", "after"):
        log.open()
        log_event(LOGGER, name, name)
        log.close()
    assert events_of(tmp_path) == ["before", "after"]


@pytest.mark.parametrize("cut", [b'{"event": "half", "da', '{"message": "ñ'.encode()[:-1]])
def test_a_log_that_was_cut_off_can_be_continued(tmp_path: Path, cut: bytes) -> None:
    """The next event gets a line of its own, and only the half one is lost."""
    for name in (LOG_FILE, EVENTS_FILE):
        (tmp_path / name).write_bytes(cut)
    with LogFiles(tmp_path):
        log_event(LOGGER, "first", "one")
        log_event(LOGGER, "second", "two")
    assert events_of(tmp_path) == ["first", "second"]
    assert (tmp_path / LOG_FILE).read_bytes().count(b"\n") == 3


@pytest.mark.parametrize("text", ["a\u2028b", "a\x85b", "Niño", "broken \ud800 text"])
def test_any_text_can_be_logged(tmp_path: Path, text: str) -> None:
    """Characters that some programs take for a line break, and text that is not valid Unicode."""
    with LogFiles(tmp_path):
        log_event(LOGGER, "odd", f"got {text}", text=text)
        log_event(LOGGER, "next", "next")
    odd, _ = read_events(tmp_path / EVENTS_FILE)
    assert odd["data"]["text"] == text and odd["message"] == f"got {text}"
    assert (tmp_path / LOG_FILE).read_bytes().count(b"\n") == 2


@pytest.mark.skipif(not Path("/dev/full").exists(), reason="needs a disk that is always full")
def test_a_full_disk_does_not_fail_a_finished_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Closing writes what is left. The screen says so, and nothing stays connected."""
    before = list(logging.getLogger(outputs.PACKAGE_LOGGER).handlers)
    for name in (LOG_FILE, EVENTS_FILE):
        (tmp_path / name).symlink_to("/dev/full")
    with LogFiles(tmp_path):
        log_event(LOGGER, "work", "done")
    assert capsys.readouterr().err.count("the log is not complete") == 2
    assert logging.getLogger(outputs.PACKAGE_LOGGER).handlers == before


def test_a_value_that_cannot_be_written_does_not_stop_the_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Python reports the problem on the screen and the work goes on."""

    class Unprintable:
        """Fails when it is turned into text."""

        def __str__(self) -> str:
            """Fail."""
            raise RuntimeError("no text")

    with LogFiles(tmp_path):
        log_event(LOGGER, "odd", "odd", value=Unprintable())
        log_event(LOGGER, "next", "next")
    assert events_of(tmp_path) == ["next"]
    assert "Logging error" in capsys.readouterr().err


def test_a_folder_that_is_missing_stops_the_command_before_it_starts(tmp_path: Path) -> None:
    """Nothing runs without a log, and nothing stays connected."""
    with pytest.raises(OSError, match="nowhere"), LogFiles(tmp_path / "nowhere"):
        pass
    (tmp_path / EVENTS_FILE).mkdir()
    with pytest.raises(OSError), LogFiles(tmp_path):
        pass
    assert not [
        handler
        for handler in logging.getLogger(outputs.PACKAGE_LOGGER).handlers
        if isinstance(handler, logging.FileHandler)
    ]


# ------------------------------------------------------------------------------------- the screen
def run_python(code: str) -> subprocess.CompletedProcess[str]:
    """Run code in a process of its own, where no test tool listens to the logging."""
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, check=False
    )


def test_warnings_stay_visible_while_a_log_is_open(tmp_path: Path) -> None:
    """Without the package's own screen output, Python shows nothing once a file is connected."""
    done = run_python(f"""
        import logging
        from pathlib import Path
        from ambagai.logging.events import log_event
        from ambagai.logging.log_files import LogFiles
        with LogFiles(Path({str(tmp_path)!r})):
            log_event(logging.getLogger("ambagai.x"), "a", "quiet")
            log_event(logging.getLogger("ambagai.x"), "b", "loud", level=logging.WARNING)
    """)
    assert (done.stderr, done.stdout) == ("ambagai: warning: loud\n", "")


def test_the_screen_can_follow_the_work(capsys: pytest.CaptureFixture[str]) -> None:
    """Calling it again changes the level instead of printing twice."""
    try:
        show_on_screen(logging.INFO)
        log_event(LOGGER, "a", "working")
        show_on_screen(logging.WARNING)
        log_event(LOGGER, "a", "still working")
    finally:
        for handler in list(logging.getLogger(outputs.PACKAGE_LOGGER).handlers):
            if isinstance(handler, ScreenHandler):
                outputs.detach(handler)
    assert capsys.readouterr().err == "ambagai: working\n"


def test_a_quiet_screen_shows_warnings_only_and_the_files_get_everything(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An error inside brings the screen back too."""
    screen = show_on_screen(logging.INFO)
    try:
        with LogFiles(tmp_path):
            with pytest.raises(ValueError, match="made up"), quiet_screen():
                log_event(LOGGER, "round", "one of many")
                log_event(LOGGER, "odd", "look at this", level=logging.WARNING)
                raise ValueError("made up")
            log_event(LOGGER, "after", "working")
    finally:
        outputs.detach(screen)
    assert capsys.readouterr().err == "ambagai: warning: look at this\nambagai: working\n"
    assert events_of(tmp_path) == ["round", "odd", "after"]


def test_a_killed_process_leaves_every_line_it_logged(tmp_path: Path) -> None:
    """Nothing waits in memory for the end."""
    done = run_python(f"""
        import logging, os, signal
        from pathlib import Path
        from ambagai.logging.events import log_event
        from ambagai.logging.log_files import LogFiles
        with LogFiles(Path({str(tmp_path)!r})):
            for number in range(100):
                log_event(logging.getLogger("ambagai.x"), "step", str(number), number=number)
            os.kill(os.getpid(), getattr(signal, "SIGKILL", signal.SIGTERM))
    """)
    assert done.returncode != 0
    assert [e["data"]["number"] for e in read_events(tmp_path / EVENTS_FILE)] == list(range(100))
