"""An event's values, its two written forms and the reader (plan chapter 12, "Event log")."""

from __future__ import annotations

import json
import logging
import time
import warnings
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np
import pandas as pd
import pytest

from ambagai.logging import plain_values
from ambagai.logging.events import log_event, log_stop
from ambagai.logging.fingerprint import fingerprint
from ambagai.logging.formats import JsonLineFormat, ScreenFormat, TextFormat
from ambagai.logging.plain_values import hide_home, plain
from ambagai.logging.read_events import read_events, without_clock

LOGGER = logging.getLogger("ambagai.test")


def record_of(caplog: pytest.LogCaptureFixture) -> logging.LogRecord:
    """The newest record."""
    return caplog.records[-1]


# ------------------------------------------------------------------------------------------ values
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (np.int64(3), 3),
        (np.bool_(True), True),
        (np.array([[1, 2], [3, 4]]), [[1, 2], [3, 4]]),
        (0.123456789123, 0.12345679),
        (float("nan"), "nan"),
        (np.float32("-inf"), "-inf"),
        ({3: (1, None)}, {"3": [1, None]}),
        (set("hgfedcba"), list("abcdefgh")),
        (Path("data/raw"), "data/raw"),
    ],
)
def test_values_become_plain_json(value: object, expected: object) -> None:
    """NumPy types, numbers JSON cannot hold, sets and paths."""
    assert plain(value) == expected
    json.dumps(plain(value), allow_nan=False)


def test_a_value_of_an_unknown_type_becomes_text() -> None:
    """A log line is never the reason that a run fails."""
    assert plain(object()).startswith("<object object")  # type: ignore[union-attr]


@pytest.fixture
def ann(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the user a home folder with a person's name."""
    monkeypatch.setattr(plain_values, "_home", lambda: PurePosixPath("/home/ann"))


@pytest.mark.usefixtures("ann")
@pytest.mark.parametrize(
    ("text", "hidden"),
    [
        ("read /home/ann/repo/a.py", "read ~/repo/a.py"),
        ("no space in /home/ann", "no space in ~"),
        ("nothing at /home/ann.", "nothing at ~."),
        ("/home/anna/a.py", "/home/anna/a.py"),
        ("/home/ann-lee/a.py", "/home/ann-lee/a.py"),
        ("/home/ann.lee/a.py", "/home/ann.lee/a.py"),
    ],
)
def test_the_home_folder_is_hidden(text: str, hidden: str) -> None:
    """It is often a person's name; a longer folder name that starts alike is left alone."""
    assert hide_home(text) == hidden


@pytest.mark.parametrize(
    "text", [r"C:\Users\Ann\a.py", r"C:\\Users\\Ann\\a.py", "C:/Users/Ann/a.py"]
)
def test_a_windows_home_is_hidden_in_every_form(monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    """Python doubles the backslashes inside error texts."""
    monkeypatch.setattr(plain_values, "_home", lambda: PureWindowsPath(r"C:\Users\Ann"))
    assert "Ann" not in hide_home(text) and hide_home(text).startswith("~")


@pytest.mark.usefixtures("ann")
def test_no_part_of_a_line_shows_the_home_folder(caplog: pytest.LogCaptureFixture) -> None:
    """Message, values, error text and traceback, in both forms."""
    try:
        raise OSError("cannot read /home/ann/x")
    except OSError as error:
        log_event(LOGGER, "a", "at /home/ann/x", error=error, place=Path("/home/ann/x"))
        log_stop(LOGGER, error)
    for record in caplog.records:
        for form in (TextFormat(), JsonLineFormat()):
            assert "ann" not in form.format(record).replace("cannot", "")


def test_a_home_at_the_top_of_the_disk_hides_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """A service account can have ``/`` as its home."""
    monkeypatch.setattr(Path, "home", lambda: Path(Path.cwd().anchor))
    assert hide_home("/data/raw") == "/data/raw"


# ------------------------------------------------------------------------------------------- forms
def test_one_event_in_both_forms(caplog: pytest.LogCaptureFixture) -> None:
    """The text line has the sentence; the JSON line has the name, the values and the clock."""
    with caplog.at_level(logging.INFO):
        log_event(LOGGER, "deadline_set", "deadline 412.5", clock={"seconds": 0.2}, late=[3, 17])
    text = TextFormat().format(record_of(caplog))
    assert text.endswith("Z INFO deadline 412.5") and "T" in text.split(" ")[0]
    line = json.loads(JsonLineFormat().format(record_of(caplog)))
    assert list(line) == ["time", "level", "source", "event", "message", "data", "clock"]
    assert (line["source"], line["event"]) == ("ambagai.test", "deadline_set")
    assert line["data"] == {"late": [3, 17]} and line["clock"] == {"seconds": 0.2}
    assert line["time"].endswith("Z") and pd.Timestamp(line["time"]).tz is not None


def test_a_percent_sign_in_a_message_is_only_text(caplog: pytest.LogCaptureFixture) -> None:
    """The message is not a format string."""
    with caplog.at_level(logging.INFO):
        log_event(LOGGER, "share", "29% late %s")
    assert record_of(caplog).getMessage() == "29% late %s"


def test_a_stop_says_where_it_happened(caplog: pytest.LogCaptureFixture) -> None:
    """Both forms have the traceback; the screen has one line."""
    try:
        raise ValueError("no rows")
    except ValueError as error:
        log_stop(LOGGER, error)
    record = record_of(caplog)
    text = TextFormat().format(record)
    assert "ERROR stopped: ValueError: no rows\n    Traceback" in text
    assert "test_a_stop_says" in text
    failure = json.loads(JsonLineFormat().format(record))["error"]
    assert (failure["type"], failure["message"]) == ("ValueError", "no rows")
    assert "test_a_stop_says" in failure["traceback"]
    assert ScreenFormat().format(record) == "ambagai: error: stopped: ValueError: no rows"


def test_a_line_from_plain_logging_is_kept_too(caplog: pytest.LogCaptureFixture) -> None:
    """A library or a forgotten call has no event name."""
    LOGGER.warning("careful")
    line = json.loads(JsonLineFormat().format(record_of(caplog)))
    assert (line["event"], line["message"], line["data"]) == ("message", "careful", {})


def test_only_an_event_starts_at_the_left_edge(caplog: pytest.LogCaptureFixture) -> None:
    """A message with a line break cannot look like two events."""
    LOGGER.warning("two things:\n2026-01-01T00:00:00Z INFO not an event")
    lines = TextFormat().format(record_of(caplog)).split("\n")
    assert len(lines) == 2 and lines[1].startswith("    2026")


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="the time zone is fixed on this system")
def test_times_are_in_utc(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Whatever the computer's own time zone."""
    LOGGER.warning("now")
    record = record_of(caplog)
    record.created = 0.25
    monkeypatch.setenv("TZ", "Asia/Manila")
    time.tzset()
    try:
        assert TextFormat().format(record).startswith("1970-01-01T00:00:00Z ")
        assert json.loads(JsonLineFormat().format(record))["time"] == "1970-01-01T00:00:00.250Z"
    finally:
        monkeypatch.undo()
        time.tzset()


# ------------------------------------------------------------------------------------------ reading
@pytest.mark.parametrize(
    ("content", "names", "damaged"),
    [
        (b'{"event": "a"}\n{"event": "b", "da', ["a"], "[2]"),
        (b'{"event": "a"}\n{"ev\n{"event": "c"}\n', ["a", "c"], "[2]"),
        (b'{"event": "a", "x": "\xc3\n12\n{"event": "d"}\r\n', ["d"], "[1, 2]"),
    ],
)
def test_a_damaged_line_hides_no_other(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    content: bytes,
    names: list[str],
    damaged: str,
) -> None:
    """A power cut can leave half a line, also inside a letter; the reader names it."""
    path = tmp_path / "events.jsonl"
    path.write_bytes(content)
    assert [event["event"] for event in read_events(path)] == names
    assert f"passed over damaged lines {damaged}" in caplog.text


def test_the_clock_and_library_warnings_are_left_out_of_a_comparison() -> None:
    """Both differ between two equal runs."""
    events = [
        {"event": "a", "time": "x", "clock": {"seconds": 1}, "data": {}},
        {"event": "python_warning", "message": "/some/place.py:3: careful"},
    ]
    assert without_clock(events) == [{"event": "a", "data": {}}]


# ------------------------------------------------------------------------------- nothing is changed
def test_a_fingerprint_shows_one_changed_value() -> None:
    """It covers the values, the shape and the type."""
    values = np.arange(6.0)
    changed = values.copy()
    changed[5] += 1e-12
    codes = [values, changed, values.reshape(2, 3), values.astype(np.float32)]
    assert len({fingerprint(array) for array in codes}) == 4
    assert fingerprint(values) == fingerprint(np.arange(6.0)) and len(fingerprint(values)) == 12


def test_a_column_of_text_has_no_fingerprint() -> None:
    """It holds places in memory, so the same words would get another code every time."""
    with pytest.raises(TypeError, match="Python objects"):
        fingerprint(np.array(["a", "b"], dtype=object))


def test_logging_draws_no_random_number(caplog: pytest.LogCaptureFixture) -> None:
    """A generator that is logged and fingerprinted next to its draws goes on as if it were not."""
    logged, plainly = np.random.default_rng(1), np.random.default_rng(1)
    with caplog.at_level(logging.DEBUG), warnings.catch_warnings():
        draws = logged.random(5)
        log_event(LOGGER, "drawn", "five numbers", draws=draws, code=fingerprint(draws))
    plainly.random(5)
    assert logged.random() == plainly.random()
