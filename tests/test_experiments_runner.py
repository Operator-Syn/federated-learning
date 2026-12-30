"""A whole plan on made-up data: it stops, goes on, repeats what failed and mixes nothing."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Generator, Sequence
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
import yaml

from ambagai.config.loader import load_config, load_resolved_config
from ambagai.config.schema import ResolvedConfig
from ambagai.engine import round_steps
from ambagai.engine.native import NativeEngine
from ambagai.experiments import runner
from ambagai.experiments.capacity import Computer
from ambagai.experiments.planner import PlanError, experiment_folder
from ambagai.experiments.processes import Ended
from ambagai.experiments.run_state import RunState, RunVerdict
from ambagai.experiments.runner import Checked, PlanIncompleteError, run_experiment, why_trial
from ambagai.logging.file_lock import FileLock
from ambagai.logging.read_events import Event, read_events
from tests.small_plans import (
    always_fail,
    copy_dataset,
    fail_first_time,
    small_grid,
    small_job,
    small_overrides,
)
from tests.stopped_runs import signals_as_in_a_terminal, stop_at


@pytest.fixture
def root(small_dataset: Path, tmp_path: Path) -> Path:
    """A project root of the test's own."""
    return copy_dataset(small_dataset, tmp_path / "project")


@pytest.fixture
def overrides(small_dataset: Path) -> list[str]:
    """Two learning rates and two seeds: four quick runs."""
    return small_overrides(small_dataset, small_grid(), "exp.tuning_seeds=[0, 1]")


@pytest.fixture
def marks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A folder in which the processes of a test note what they did."""
    folder = tmp_path / "marks"
    folder.mkdir()
    monkeypatch.setenv("AMBAGAI_TEST_MARKS", str(folder))
    return folder


def finished_folders(root: Path) -> list[Path]:
    """Return every finished run folder of the tuning plan."""
    return sorted((root / "runs/tuning").glob("*/seed_*[0-9]"))


def last_log(root: Path) -> list[Event]:
    """Read the log of the last plan."""
    folder = max((root / "runs/tuning/logs").iterdir(), key=lambda path: path.stat().st_mtime_ns)
    return read_events(folder / "events.jsonl")


def names(events: list[Event]) -> Counter[str]:
    """Count the events of a log by name."""
    return Counter(event["event"] for event in events)


def test_a_plan_runs_once_and_the_second_time_only_reads(root: Path, overrides: list[str]) -> None:
    first, _ = run_experiment("tuning", root, overrides, workers=2)
    folders = finished_folders(root)
    written = [(folder / "summary.json").stat().st_mtime_ns for folder in folders]
    assert len(folders) == 4 and names(last_log(root))["run_finished"] == 4
    again, _ = run_experiment("tuning", root, overrides, workers=2)
    assert [(folder / "summary.json").stat().st_mtime_ns for folder in folders] == written
    assert again.lines == first.lines and names(last_log(root))["run_finished"] == 0


def test_the_log_says_what_was_planned_and_why_the_choice_was_made(
    root: Path, overrides: list[str]
) -> None:
    run_experiment("tuning", root, overrides, workers=2)
    events = last_log(root)
    found = names(events)
    assert found["setting_scored"] == 2 and found["setting_chosen"] == found["plan_made"] == 1
    assert events[-1]["event"] == "command_finished"
    text = json.dumps(events)
    assert "test_ba" not in text and "BHS" not in text
    tables = (root / "results/tuning/trial/tables").iterdir()
    assert not [path.name for path in tables if "test_ba" in path.read_text()]


def test_only_the_missing_and_the_damaged_run_are_done_again(
    root: Path, overrides: list[str]
) -> None:
    run_experiment("tuning", root, overrides, workers=2)
    gone, damaged, *kept = finished_folders(root)
    before = [(folder / "summary.json").stat().st_mtime_ns for folder in kept]
    hashes = json.loads((damaged / "summary.json").read_text())["final_model_hash"]
    shutil.rmtree(gone)
    (damaged / "rounds.parquet").write_bytes(b"cut off")
    run_experiment("tuning", root, overrides, workers=2)
    assert names(last_log(root))["run_finished"] == 2 and gone.is_dir()
    assert [(folder / "summary.json").stat().st_mtime_ns for folder in kept] == before
    assert json.loads((damaged / "summary.json").read_text())["final_model_hash"] == hashes
    assert (damaged.with_name(f"damaged_{damaged.name}_1") / "summary.json").is_file()


def test_a_damaged_run_is_logged_with_its_file_and_done_again(
    root: Path, overrides: list[str]
) -> None:
    run_experiment("tuning", root, overrides, workers=2)
    settings, model, *_ = finished_folders(root)
    (settings / "config.resolved.yaml").write_text("fl: {K: 10,")
    (model / "final_model.pt").write_bytes(b"cut off")
    run_experiment("tuning", root, overrides, workers=2)
    events = last_log(root)
    reasons = [event["data"]["reason"] for event in events if event["event"] == "run_set_aside"]
    assert len(reasons) == 2 and names(events)["run_finished"] == 2
    assert reasons[0].startswith("config.resolved.yaml") and reasons[1].startswith("final_model.pt")


def test_a_run_from_before_the_saved_points_still_counts(root: Path, overrides: list[str]) -> None:
    """Such a run has no ``log.save_every``, no ``continued`` and no ``epochs_kept``. Someone who
    updates the code in the middle of an experiment keeps all finished runs."""
    run_experiment("tuning", root, overrides, workers=2)
    for folder in finished_folders(root):
        settings = yaml.safe_load((folder / "config.resolved.yaml").read_text())
        del settings["log"]["save_every"]
        (folder / "config.resolved.yaml").write_text(yaml.safe_dump(settings))
        record = json.loads((folder / "provenance.json").read_text())
        del record["continued"]
        (folder / "provenance.json").write_text(json.dumps(record))
        failures = pd.read_parquet(folder / "training_failures.parquet")
        failures.drop(columns="epochs_kept").to_parquet(folder / "training_failures.parquet")
    before = finished_folders(root)
    run_experiment("tuning", root, overrides, workers=2)
    assert names(last_log(root))["run_finished"] == 0 and finished_folders(root) == before


def test_a_run_stopped_in_the_middle_goes_on_and_counts_like_any_other(
    root: Path, overrides: list[str]
) -> None:
    """The plan goes on from its saved point, and later finds nothing wrong with its folder."""
    run_experiment("tuning", root, overrides, workers=2)
    chosen, *others = finished_folders(root)
    summary = (chosen / "summary.json").read_bytes()
    config, seed = load_resolved_config(chosen / "config.resolved.yaml"), int(chosen.name[-1])
    shutil.rmtree(chosen)
    with pytest.MonkeyPatch.context() as patch:
        stop_at(patch, round_steps, "check_updates", 2)
        with pytest.raises(KeyboardInterrupt):
            NativeEngine(root).run(config, seed, chosen)
    for _ in range(2):
        run_experiment("tuning", root, overrides, workers=2)
    assert names(last_log(root))["run_finished"] == 0, "the second time every run counts as done"
    assert finished_folders(root) == [chosen, *others]
    assert (chosen / "summary.json").read_bytes() == summary
    [went_on] = json.loads((chosen / "provenance.json").read_text())["continued"]
    assert went_on["after_round"] == 1


def test_a_failed_run_gets_one_more_try(
    root: Path, overrides: list[str], marks: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "run_one", fail_first_time)
    one_rate = [*overrides, small_grid(lr="[0.1]")]
    run_experiment("tuning", root, one_rate, workers=2)
    found = names(last_log(root))
    assert found["run_failed"] == 2 and found["run_finished"] == 2
    assert len(finished_folders(root)) == 2


def test_a_run_that_fails_twice_leaves_the_experiment_open(
    root: Path, overrides: list[str], marks: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "run_one", always_fail)
    with pytest.raises(PlanIncompleteError, match="2 of 2 runs are not finished.*seed 0"):
        run_experiment("tuning", root, [*overrides, small_grid(lr="[0.1]")], workers=2)
    assert len(list(marks.iterdir())) == 4, "two tries for each of two runs"
    assert not (root / "results/tuning").exists(), "no table without every run"
    events = last_log(root)
    assert events[-1]["event"] == "stopped"
    assert "ValueError: this never works" in json.dumps(events)


def test_many_failures_in_a_row_stop_the_plan(
    root: Path, overrides: list[str], marks: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "run_one", always_fail)
    monkeypatch.setattr(runner, "MAX_FAILURES_IN_A_ROW", 2)
    with pytest.raises(PlanError, match="2 runs in a row failed.*never works"):
        run_experiment("tuning", root, overrides, workers=1)
    assert len(list(marks.iterdir())) == 2


def test_a_nearly_full_disk_stops_the_plan_before_a_run(
    root: Path, overrides: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "MIN_FREE_BYTES", 1 << 62)
    with pytest.raises(PlanError, match="MB are free"):
        run_experiment("tuning", root, overrides)
    assert not finished_folders(root)


def test_a_second_plan_for_the_same_experiment_is_refused(root: Path, overrides: list[str]) -> None:
    folder = experiment_folder(load_config("tuning", overrides=overrides), "tuning", root)
    folder.mkdir(parents=True)
    lock = FileLock(folder / "plan.lock")
    with pytest.raises(PlanError, match="another plan"):
        run_experiment("tuning", root, overrides)
    lock.release()


def test_runs_on_other_data_stop_the_plan_and_stay(root: Path, overrides: list[str]) -> None:
    run_experiment("tuning", root, overrides, workers=2)
    path = finished_folders(root)[0] / "provenance.json"
    record = json.loads(path.read_text())
    record["data_manifests"]["raw"] = "of other workbooks"
    path.write_text(json.dumps(record))
    with pytest.raises(PlanError, match="another build of the prepared data"):
        run_experiment("tuning", root, overrides)
    assert len(finished_folders(root)) == 4


def test_only_a_changed_setting_makes_a_trial() -> None:
    """The engine, the log and a setting's own value change nothing."""
    assert why_trial("exp1", ["engine.name=native", "engine.workers=2", "log.level=DEBUG"]) == []
    assert why_trial("exp1", ["fl.T=150"]) == []
    [reason] = why_trial("exp1", ["engine.name=native", "fl.T=5"])
    assert reason == "fl.T is 5, and the experiment's own setting is 150"


TEN = "[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]"


@pytest.mark.parametrize(
    ("name", "own", "others"),
    [
        ("exp1", TEN, ("[0, 1]", "[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]", f"{TEN[:-1]}, 10]")),
        # The tuning has three seeds of its own, so the ten of the experiments are too many there.
        ("tuning", "[0, 1, 2]", ("[0, 1]", TEN, "[0, 1, 2, 3]")),
    ],
)
def test_only_an_experiments_own_seeds_give_a_result(
    name: str, own: str, others: tuple[str, ...]
) -> None:
    """Fewer, others and more: seeds that are added after a look can turn a p value."""
    assert why_trial(name, [f"exp.seeds={own}"]) == []
    assert why_trial(name, [f"exp.seeds={json.loads(own)[::-1]}"]) == [], "the order is no change"
    for seeds in others:
        [reason] = why_trial(name, [f"exp.seeds={seeds}"])
        assert reason == f"exp.seeds is {seeds}, and the experiment's own setting is {own}"


def test_a_trial_cannot_be_frozen(root: Path, overrides: list[str]) -> None:
    with pytest.raises(PlanError, match="trial"):
        run_experiment("tuning", root, overrides, freeze_choice=True)
    assert not finished_folders(root)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no such signals")
@pytest.mark.parametrize(
    ("name", "status"), [("SIGINT", 130), ("SIGTERM", 143), ("SIGHUP", 129), ("SIGKILL", -9)]
)
def test_a_stopped_plan_goes_on_where_it_was(
    root: Path, small_dataset: Path, name: str, status: int
) -> None:
    # Long enough to be stopped in the middle of the second pair of runs.
    changed = small_overrides(
        small_dataset, small_grid(lr="[0.1]"), "exp.tuning_seeds=[0, 1, 2]", "fl.T=40"
    )
    command = [sys.executable, "-m", "ambagai.cli", "exp", "tuning", "--workers", "1"]
    command += [part for text in changed for part in ("--set", text)]
    with signals_as_in_a_terminal():
        plan = subprocess.Popen(command, cwd=root, stderr=subprocess.DEVNULL)
    end = time.monotonic() + 60
    while not finished_folders(root):
        assert plan.poll() is None and time.monotonic() < end
        time.sleep(0.05)
    os.kill(plan.pid, getattr(signal, name))
    assert plan.wait(timeout=60) == status
    done = finished_folders(root)
    written = [(folder / "summary.json").stat().st_mtime_ns for folder in done]
    assert 1 <= len(done) < 3
    run_until_free(root, changed)
    assert len(finished_folders(root)) == 3
    assert [(folder / "summary.json").stat().st_mtime_ns for folder in done] == written


def run_until_free(root: Path, changed: list[str]) -> None:
    """Start a plan again, also while the last run of a killed one is still ending."""
    end = time.monotonic() + 60
    while True:
        try:
            run_experiment("tuning", root, changed, workers=2)
            return
        except PlanError:
            assert time.monotonic() < end
            time.sleep(0.5)


@pytest.mark.parametrize(("side_by_side", "own", "used"), [(2, None, 1), (1, None, 2), (2, 3, 3)])
def test_a_run_gets_the_workers_that_were_decided(
    root: Path, monkeypatch: pytest.MonkeyPatch, side_by_side: int, own: int | None, used: int
) -> None:
    """One worker each side by side, two for a single run, and always the config's own number."""
    seen: list[int | None] = []

    class Engine:
        """Notes the workers it is given and runs nothing."""

        def run(self, config: ResolvedConfig, *_: object) -> None:
            seen.append(config.engine.workers)

    def here(
        work: Callable[[Checked], None], tasks: Sequence[Checked], *_: object
    ) -> Generator[Ended]:
        """Do the tasks in this process, where the engine above is known."""
        for task in tasks:
            work(task)
            yield Ended(task, None, 0.0)

    monkeypatch.setattr(runner, "build_engine", lambda *_: Engine())
    monkeypatch.setattr(runner, "work_side_by_side", here)
    monkeypatch.setattr("ambagai.experiments.capacity.this_computer", lambda: Computer(8, 11.0))
    monkeypatch.setattr(runner.events, "log_run_finished", lambda *_: None)
    job = small_job(root, root)
    engine = job.config.engine.model_copy(update={"workers": own})
    job = replace(job, config=job.config.model_copy(update={"engine": engine}))
    checked = Checked(job, root, RunVerdict(RunState.missing, "not there"))
    runner.run_all([checked], side_by_side, done=0, total=1)
    assert seen == [used]
