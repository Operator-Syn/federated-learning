"""``ambagai results archive`` and ``ambagai results trace``: what they print, log and exit with."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from click import unstyle
from click.testing import Result
from typer.testing import CliRunner

from ambagai.cli import app
from ambagai.logging.read_events import Event, read_events
from tests.small_archive import GUIDE, add_table, named_run, small_project


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A small project, entered as the current folder."""
    monkeypatch.chdir(tmp_path)
    return small_project(tmp_path)


def results(*arguments: str) -> Result:
    """Give a command of ``ambagai results``."""
    return CliRunner().invoke(app, ["results", *arguments])


def events_of(root: Path, command: str) -> dict[str, Event]:
    """The log of the only run of a command, by event."""
    [log] = (root / "results/logs").glob(f"{command}_*")
    return {event["event"]: event for event in read_events(log / "events.jsonl")}


def test_archive_then_trace(project: Path) -> None:
    """Both say what they did and log it."""
    archived = results("archive")
    assert archived.exit_code == 0, archived.output
    assert "exp1: 1 runs archived" in archived.output
    assert "wrote results/run-summaries/exp1.csv" in archived.output
    assert events_of(project, "results-archive")["runs_archived"]["data"]["runs"] == 1
    traced = results("trace")
    assert traced.exit_code == 0, traced.output
    assert "passed: every table and figure leads back to its runs" in traced.output
    logged = events_of(project, "results-trace")
    assert logged["output_traced"]["data"]["question"] == "RQ3: how the baseline does"
    assert logged["results_traced"]["data"]["passed"]


def test_a_lost_run_fails_both(project: Path) -> None:
    """Unfinished for the archive, and not passed for the check."""
    shutil.rmtree(project / "runs")
    assert results("archive").exit_code == 5
    traced = results("trace")
    assert traced.exit_code == 4 and "did NOT pass" in traced.output
    assert events_of(project, "results-archive")["runs_not_found"]["level"] == "WARNING"


def test_a_missing_output_is_unfinished(project: Path) -> None:
    row = "| `F-1` | `exp1/figures` | a | b | c | `ambagai results report` |\n"
    (project / "results/README.md").write_text(GUIDE + row, encoding="utf-8")
    assert results("trace").exit_code == 5


def test_the_numbers_of_a_text_are_followed(project: Path) -> None:
    text = project / "chapter.txt"
    text.write_text("The baseline reached 0.704.", encoding="utf-8")
    found = results("trace", "--chapter", str(text))
    assert found.exit_code == 0, found.output
    assert "line 1, 0.704: exp1/tables/T-exp1.csv: row 1 (S0), Test BA" in found.output
    logged = events_of(project, "results-trace")
    assert logged["number_traced"]["data"]["places"] and logged["chapter_traced"]["data"]["found"]


def test_a_number_without_a_result_fails_the_check(project: Path) -> None:
    text = project / "chapter.txt"
    text.write_text("The baseline reached 0.740.", encoding="utf-8")
    found = results("trace", "--chapter", str(text))
    assert found.exit_code == 4 and "1 numbers are in NO result" in found.output


def test_a_text_is_held_against_one_table(project: Path) -> None:
    """An unknown name is an error with the page that has the names."""
    text = project / "chapter.txt"
    text.write_text("The baseline reached 0.704.", encoding="utf-8")
    assert results("trace", "--chapter", str(text), "--table", "T-exp1").exit_code == 0
    wrong = results("trace", "--chapter", str(text), "--table", "T-exp7")
    assert wrong.exit_code == 3 and "no output is called T-exp7" in wrong.output


@pytest.mark.parametrize("broken", ["results/README.md", "results/exp1/tables/T-exp1.csv"])
def test_a_file_that_cannot_be_read_is_a_data_error(project: Path, broken: str) -> None:
    """The screen gets one line with the file, and no traceback."""
    (project / broken).write_bytes(b"\xff\xfe\x00")
    text = project / "chapter.txt"
    text.write_text("It reached 0.704.", encoding="utf-8")
    result = results("trace", "--chapter", str(text))
    assert result.exit_code == 3, result.output
    assert Path(broken).name in result.output and "Traceback" not in result.output


def test_trials_are_looked_at_only_when_asked(project: Path) -> None:
    add_table(project, named_run(seed=9), folder="exp1/trial/tables", trial=True)
    assert results("trace").exit_code == 0
    assert results("trace", "--trial").exit_code == 4


def test_a_table_without_a_text_is_an_error(project: Path) -> None:
    """It would change nothing, and nobody should think that it did."""
    result = results("trace", "--table", "T-exp1")
    # Where the output has colours, as on GitHub, they stand between the dashes and the name.
    assert result.exit_code == 2 and "--chapter" in unstyle(result.output)
