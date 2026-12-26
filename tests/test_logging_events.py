"""An event's values, its two written forms and the reader (plan chapter 12, "Event log")."""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path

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
        ({"b", "a"}, ["a", "b"]),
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


def test_the_home_folder_is_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    """It is often a person's name; a longer folder name that starts alike is left alone."""
    monkeypatch.setattr(plain_values, "_home", lambda: "/home/ann")
    assert hide_home("read /home/ann/repo/a.py") == "read ~/repo/a.py"
    assert hide_home("/home/anna/a.py") == "/home/anna/a.py"


def test_a_home_at_the_top_of_the_disk_hides_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """A service account can have ``/`` as its home."""
    plain_values._home.cache_clear()
    monkeypatch.setattr(Path, "home", lambda: Path("/"))
    try:
        assert hide_home("/data/raw") == "/data/raw"
    finally:
        plain_values._home.cache_clear()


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
    assert "ERROR stopped: ValueError: no rows\nTraceback" in text and "test_a_stop_says" in text
    failure = json.loads(JsonLineFormat().format(record))["error"]
    assert (failure["type"], failure["message"]) == ("ValueError", "no rows")
    assert "test_a_stop_says" in failure["traceback"]
    assert ScreenFormat().format(record) == "ambagai: error: stopped: ValueError: no rows"


def test_a_line_from_plain_logging_is_kept_too(caplog: pytest.LogCaptureFixture) -> None:
    """A library or a forgotten call has no event name."""
    LOGGER.warning("careful")
    line = json.loads(JsonLineFormat().format(record_of(caplog)))
    assert (line["event"], line["message"], line["data"]) == ("message", "careful", {})


# ------------------------------------------------------------------------------------------ reading
def test_reading_leaves_out_a_line_that_was_cut_off(tmp_path: Path) -> None:
    """A power cut can leave half a last line; everything before it counts."""
    path = tmp_path / "events.jsonl"
    path.write_text('{"event": "a", "time": "x", "clock": {"seconds": 1}}\n{"event": "b", "da')
    events = read_events(path)
    assert [event["event"] for event in events] == ["a"]
    assert without_clock(events) == [{"event": "a"}]


def test_a_damaged_line_in_the_middle_is_an_error(tmp_path: Path) -> None:
    """That is not a power cut, so it is not passed over."""
    path = tmp_path / "events.jsonl"
    path.write_text('{"event": "a"}\n{"ev\n{"event": "c"}\n')
    with pytest.raises(ValueError, match="line 2"):
        read_events(path)


# ------------------------------------------------------------------------------- nothing is changed
def test_a_fingerprint_shows_one_changed_value() -> None:
    """It covers the values, the shape and the type."""
    values = np.arange(6.0)
    changed = values.copy()
    changed[5] += 1e-12
    codes = [values, changed, values.reshape(2, 3), values.astype(np.float32)]
    assert len({fingerprint(array) for array in codes}) == 4
    assert fingerprint(values) == fingerprint(np.arange(6.0)) and len(fingerprint(values)) == 12


def test_logging_draws_no_random_number(caplog: pytest.LogCaptureFixture) -> None:
    """A generator that is logged and fingerprinted next to its draws goes on as if it were not."""
    logged, plainly = np.random.default_rng(1), np.random.default_rng(1)
    with caplog.at_level(logging.DEBUG), warnings.catch_warnings():
        draws = logged.random(5)
        log_event(LOGGER, "drawn", "five numbers", draws=draws, code=fingerprint(draws))
    plainly.random(5)
    assert logged.random() == plainly.random()
