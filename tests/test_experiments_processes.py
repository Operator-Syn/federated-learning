"""Work side by side in processes of its own: it ends, fails, dies and is stopped."""

from __future__ import annotations

import multiprocessing
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

import pytest

from ambagai.experiments.processes import work_side_by_side
from tests.small_plans import do_task

LONG = 300.0
# The class of a line between two processes on this system.
PipeConnection = type(multiprocessing.Pipe()[0])


def results(tasks: list[str], workers: int = 2, limit: float = LONG) -> dict[str, str | None]:
    """Do some tasks and return what went wrong with each."""
    return {one.task: one.problem for one in work_side_by_side(do_task, tasks, workers, limit)}


def wait_for(path: Path, seconds: float = 30.0) -> None:
    """Wait until a file is there."""
    end = time.monotonic() + seconds
    while not path.exists():
        assert time.monotonic() < end, f"{path.name} never came"
        time.sleep(0.05)


def test_one_failure_and_one_death_stop_nobody_else() -> None:
    ended = results(["error", "die", "ok"])
    assert ended["ok"] is None
    assert ended["error"] == "ValueError: a clear reason"
    assert ended["die"] is not None and "status" in ended["die"]


def test_a_line_that_broke_is_a_death_without_a_word(monkeypatch: pytest.MonkeyPatch) -> None:
    # What Windows reports when the process at the other end was killed.
    def broken(*_: object) -> bool:
        raise BrokenPipeError(109, "The pipe has been ended")

    monkeypatch.setattr(PipeConnection, "poll", broken)
    ended = results(["die", "ok"])
    assert ended["ok"] is None
    assert ended["die"] is not None and "without a word" in ended["die"]


def test_nothing_to_do_ends_at_once() -> None:
    assert results([]) == {}


def test_a_task_that_hangs_is_ended(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ambagai.experiments.processes._LOOK_SECONDS", 0.2)
    began = time.monotonic()
    ended = results(["sleep", "ok"], limit=8.0)
    assert time.monotonic() - began < 60, "nobody ended it"
    assert ended["ok"] is None and "without a result" in str(ended["sleep"])


@pytest.mark.skipif(sys.platform == "win32", reason="Windows ends a process without asking it")
def test_leaving_early_ends_the_others_in_good_order(tmp_path: Path) -> None:
    mark = tmp_path / "mark.txt"
    with closing(work_side_by_side(do_task, [f"mark {mark}", "ok"], 2, LONG)) as ended:
        next(ended)
        wait_for(mark.with_suffix(".started"))
    assert mark.read_text() == "ended in good order"


PARENT = """
import sys
from ambagai.experiments.processes import work_side_by_side
from tests.small_plans import do_task

if __name__ == "__main__":
    list(work_side_by_side(do_task, [f"mark {sys.argv[1]}"], 1, 600.0))
"""


@pytest.mark.skipif(sys.platform == "win32", reason="Windows ends a process without asking it")
def test_the_work_ends_when_the_program_that_started_it_is_killed(tmp_path: Path) -> None:
    mark, script = tmp_path / "mark.txt", tmp_path / "parent.py"
    script.write_text(PARENT)
    root = Path(__file__).resolve().parents[1]
    parent = subprocess.Popen(
        [sys.executable, str(script), str(mark)], env={"PYTHONPATH": str(root)}
    )
    wait_for(mark.with_suffix(".started"))
    parent.kill()
    parent.wait()
    wait_for(mark)
    assert mark.read_text() == "ended in good order"
