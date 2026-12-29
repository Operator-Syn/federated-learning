"""A run folder is complete or it does not have its name (plan chapter 12, T-LOG-01)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from ambagai.config.loader import load_resolved_config
from ambagai.config.schema import ResolvedConfig
from ambagai.logging import run_folder
from ambagai.logging.file_lock import FileLock
from ambagai.logging.final_model import read_final_model
from ambagai.logging.log_files import LogFiles
from ambagai.logging.provenance import ProvenanceError
from ambagai.logging.read_events import read_events, without_clock
from ambagai.logging.run_folder import (
    RunFolderError,
    earlier_tries,
    expected_files,
    log_of_stopped_run,
    missing_files,
    run_folder_path,
    start_run,
)
from tests.made_up_run import baseline_config, do_run, fill_folder, noisy_config

ROOT = Path(__file__).resolve().parents[1]


def names(folder: Path) -> list[str]:
    """The names in a folder, sorted."""
    return sorted(path.name for path in folder.iterdir())


def snapshot(folder: Path) -> dict[str, bytes]:
    """Every file of a folder with its bytes."""
    return {path.name: path.read_bytes() for path in folder.iterdir()}


# ------------------------------------------------------------------------------ a complete run
def test_a_finished_run_has_every_file_of_the_plan(tmp_path: Path) -> None:
    """The list of plan chapter 12, and nothing else beside the folder."""
    out_dir = tmp_path / "seed_0"
    config = baseline_config()
    assert do_run(out_dir, config) == out_dir
    assert names(tmp_path) == ["seed_0"]
    assert names(out_dir) == [
        "availability.npy", "config.resolved.yaml", "events.jsonl", "final_model.pt", "log.txt",
        "mechanism_state.parquet", "provenance.json", "rounds.parquet", "station_rounds.parquet",
        "summary.json", "tiers.json", "timing.json", "training_failures.parquet",
    ]  # fmt: skip
    assert load_resolved_config(out_dir / "config.resolved.yaml") == config
    # The hash leaves the model size out, so the folder has to show it: 7,555 x 4 bytes.
    assert json.loads((out_dir / "timing.json").read_text())["B"] == 30_220
    assert set(read_final_model(out_dir)) == {"0", "1"}
    log = (out_dir / "log.txt").read_text()
    assert "INFO started run baseline_fedavg_S2_K10_" in log and "INFO finished run" in log


def test_a_noise_run_also_has_the_noise_files(tmp_path: Path) -> None:
    """They are expected exactly when the noise is on."""
    folder = do_run(tmp_path / "seed_0", noisy_config(0.2))
    assert {"round_times.npy", "round_noise.json"} <= set(names(folder))
    assert "round_times.npy" not in expected_files(baseline_config())


def test_two_runs_differ_only_in_their_times(tmp_path: Path) -> None:
    """The same seed gives the same bytes in every file but the provenance and the log, and the
    same events once the times are left out."""
    folders = [do_run(tmp_path / name, baseline_config()) for name in "ab"]
    first, second = map(snapshot, folders)
    different = {name for name in first if first[name] != second[name]}
    assert different <= {"provenance.json", "log.txt", "events.jsonl"}
    events = [without_clock(read_events(folder / "events.jsonl")) for folder in folders]
    assert events[0] == events[1]


def test_switched_off_files_are_not_expected() -> None:
    """``log.save_final_model: false`` and ``log.round_level: summary``."""
    data = baseline_config().to_dict()
    data["log"] |= {"save_final_model": False, "round_level": "summary"}
    files = expected_files(ResolvedConfig.model_validate(data))
    assert not {"final_model.pt", "station_rounds.parquet", "mechanism_state.parquet"} & set(files)
    assert {"rounds.parquet", "training_failures.parquet"} <= set(files)


# --------------------------------------------------------------------------------- stopped runs
@pytest.mark.parametrize("error", [ValueError("no more"), KeyboardInterrupt()])
def test_a_stopped_run_does_not_get_the_final_name(tmp_path: Path, error: BaseException) -> None:
    """The folder stays unfinished, its log says why, and the error goes on."""
    with pytest.raises(type(error)), start_run(tmp_path / "seed_0", baseline_config(), 0):
        raise error
    assert names(tmp_path) == ["unfinished_seed_0"]
    log = (tmp_path / "unfinished_seed_0" / "log.txt").read_text()
    assert f"ERROR stopped: {type(error).__name__}" in log


def test_a_restarted_run_keeps_only_the_log_of_the_stopped_one(tmp_path: Path) -> None:
    """A stopped run with other settings in the same place leaves no result in the new run."""
    out_dir = tmp_path / "seed_0"
    with pytest.raises(ValueError), start_run(out_dir, noisy_config(0.5), 7) as run:
        fill_folder(run, noisy_config(0.5), 7)
        raise ValueError("stopped after everything but the summary")
    do_run(out_dir, baseline_config())
    clean = do_run(tmp_path / "other" / "seed_0", baseline_config())
    assert names(out_dir) == sorted([*names(clean), "earlier_tries"])
    [earlier] = earlier_tries(out_dir)
    assert "stopped after everything" in (earlier / "log.txt").read_text()
    assert "stopped" not in (out_dir / "log.txt").read_text()
    timed = ("provenance.json", "log.txt", "events.jsonl")
    assert all(
        (out_dir / n).read_bytes() == (clean / n).read_bytes()
        for n in names(clean)
        if n not in timed
    )
    assert "unfinished_seed_0" not in names(tmp_path)


def test_saved_points_outlast_a_stop_and_go_when_the_run_is_finished(tmp_path: Path) -> None:
    """Every other file of the stopped try is deleted. The record says where the run went on."""
    out_dir, config = tmp_path / "seed_0", baseline_config()
    with pytest.raises(KeyboardInterrupt), start_run(out_dir, config, 0) as run:
        assert (run.try_number, run.points_folder.exists()) == (1, False)
        run.points_folder.mkdir()
        (run.points_folder / "round_00010.point").write_bytes(b"a point")
        (run.path / "half_a_table.parquet").write_bytes(b"")
        raise KeyboardInterrupt
    went_on = {"after_round": 10, "saved_by_try": 1, "saved_at": "2026-12-27T06:00:00Z"}
    with start_run(out_dir, config, 0) as run:
        assert run.try_number == 2 and not (run.path / "half_a_table.parquet").exists()
        assert (run.points_folder / "round_00010.point").read_bytes() == b"a point"
        summary = fill_folder(run, config, 0)
        run.note_continued([went_on])
        run.finish(summary)
    assert "saved_points" not in names(out_dir)
    assert json.loads((out_dir / "provenance.json").read_text())["continued"] == [went_on]


def test_a_killed_process_leaves_an_unfinished_run_that_can_restart(tmp_path: Path) -> None:
    """A kill gives the program no chance to clean up. The lock goes with the process."""
    code = (
        "import sys, time; from pathlib import Path;"
        "from ambagai.logging.run_folder import start_run;"
        "from tests.made_up_run import baseline_config, fill_folder;"
        "run = start_run(Path(sys.argv[1]), baseline_config(), 0);"
        "fill_folder(run, baseline_config(), 0);"
        "print('at work', flush=True); time.sleep(60)"
    )
    out_dir = tmp_path / "seed_0"
    command = [sys.executable, "-c", code, str(out_dir)]
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, text=True) as process:
        assert process.stdout is not None
        assert process.stdout.readline() == "at work\n"
        # The lock works between processes too, not only inside this one.
        with pytest.raises(RunFolderError, match="another process"):
            start_run(out_dir, baseline_config(), 0)
        process.kill()
    assert process.returncode != 0
    assert names(tmp_path) == ["unfinished_seed_0", "unfinished_seed_0.lock"]
    do_run(out_dir, baseline_config())
    assert names(tmp_path) == ["seed_0"]


def test_a_stop_at_the_very_last_step_is_still_unfinished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every file is there, but the folder never got its name."""

    def stop(*_: object) -> None:
        """Stand in for a computer that switches off before the rename."""
        raise OSError("stopped")

    monkeypatch.setattr(run_folder.os, "rename", stop)
    with pytest.raises(RunFolderError, match="could not move"):
        do_run(tmp_path / "seed_0", baseline_config())
    assert names(tmp_path) == ["unfinished_seed_0"]
    # The log is closed before the rename, and still has to say why the run ended.
    assert "ERROR stopped: RunFolderError" in (tmp_path / "unfinished_seed_0/log.txt").read_text()


# ---------------------------------------------------------------------------- the same place twice
@pytest.mark.parametrize("second", [baseline_config(), baseline_config(K=5)])
def test_a_finished_run_is_never_overwritten(tmp_path: Path, second: ResolvedConfig) -> None:
    """Neither by the same settings nor by others; not one byte changes."""
    out_dir = do_run(tmp_path / "seed_0", baseline_config())
    before = snapshot(out_dir)
    with pytest.raises(RunFolderError, match="never overwritten"):
        start_run(out_dir, second, 0)
    assert snapshot(out_dir) == before
    assert names(tmp_path) == ["seed_0"]


def test_a_start_that_waited_for_the_last_step_of_another_run_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other run finishes after the first look and before the lock. The late start stops at once
    and not after a whole run, and leaves nothing behind."""
    out_dir, config = tmp_path / "seed_0", baseline_config()
    real_lock = run_folder._lock_working_folder

    def lock_after_the_other_run(working: Path) -> FileLock:
        """Let the other run start and finish first."""
        monkeypatch.setattr(run_folder, "_lock_working_folder", real_lock)
        do_run(out_dir, config)
        return real_lock(working)

    monkeypatch.setattr(run_folder, "_lock_working_folder", lock_after_the_other_run)
    with pytest.raises(RunFolderError, match="never overwritten"):
        start_run(out_dir, config, 0)
    assert names(tmp_path) == ["seed_0"]


def test_only_an_empty_folder_is_removed(tmp_path: Path) -> None:
    """The step before the rename cannot delete anyone's files."""
    folder = tmp_path / "seed_0"
    folder.mkdir()
    (folder / "notes.txt").write_text("mine")
    with pytest.raises(OSError):
        run_folder._remove_empty_folder(folder)
    assert names(folder) == ["notes.txt"]


def test_an_empty_output_folder_can_be_used(tmp_path: Path) -> None:
    """Someone may make the folder first. Windows does not rename onto it, even when empty."""
    out_dir = tmp_path / "seed_0"
    out_dir.mkdir()
    assert do_run(out_dir, baseline_config()) == out_dir
    assert missing_files(out_dir, baseline_config()) == []
    assert names(tmp_path) == ["seed_0"]


def test_a_folder_with_other_content_is_left_alone(tmp_path: Path) -> None:
    """Something else in the final place is not this program's to remove."""
    (tmp_path / "seed_0").mkdir()
    (tmp_path / "seed_0" / "notes.txt").write_text("mine")
    with pytest.raises(RunFolderError):
        start_run(tmp_path / "seed_0", baseline_config(), 0)
    assert names(tmp_path / "seed_0") == ["notes.txt"]


def test_two_runs_cannot_work_in_one_folder(tmp_path: Path) -> None:
    """The second start is refused while the first is at work, and the first can finish."""
    config, out_dir = baseline_config(), tmp_path / "seed_0"
    with start_run(out_dir, config, 0) as run:
        with pytest.raises(RunFolderError, match="another process"):
            start_run(out_dir, config, 0)
        run.finish(fill_folder(run, config, 0))
    assert missing_files(out_dir, config) == []


# ------------------------------------------------------------------------------- incomplete runs
@pytest.mark.parametrize("name", ["rounds.parquet", "timing.json", "final_model.pt"])
@pytest.mark.parametrize("how", ["missing", "empty"])
def test_a_run_without_one_of_its_files_cannot_finish(tmp_path: Path, name: str, how: str) -> None:
    """The message names the file."""
    config = baseline_config()
    with (
        pytest.raises(RunFolderError, match=f"incomplete, missing: {name}"),
        start_run(tmp_path / "seed_0", config, 0) as run,
    ):
        summary = fill_folder(run, config, 0)
        (run.path / name).unlink()
        if how == "empty":
            (run.path / name).touch()
        run.finish(summary)
    assert names(tmp_path) == ["unfinished_seed_0"]


@pytest.mark.parametrize("change", [{"seed": 1}, {"T": 11}, {"config_hash": "0" * 64}])
def test_the_summary_of_another_run_is_refused(tmp_path: Path, change: dict[str, object]) -> None:
    """Seed, rounds and settings must be this run's."""
    config = baseline_config()
    with (
        pytest.raises(RunFolderError, match="do not match the run"),
        start_run(tmp_path / "seed_0", config, 0) as run,
    ):
        run.finish(replace(fill_folder(run, config, 0), **change))  # type: ignore[arg-type]
    assert "summary.json" not in names(tmp_path / "unfinished_seed_0")


def test_forgetting_to_finish_is_an_error(tmp_path: Path) -> None:
    """Otherwise a loop that returns early would look like a success."""
    with (
        pytest.raises(RunFolderError, match="without finish"),
        start_run(tmp_path / "seed_0", baseline_config(), 0),
    ):
        pass


def test_a_run_that_cannot_start_leaves_a_log_that_says_why(tmp_path: Path) -> None:
    """Here a data manifest is missing. Without the log only the screen would have said so."""
    with (
        pytest.raises(ProvenanceError, match="clients"),
        start_run(tmp_path / "seed_0", baseline_config(), 0) as run,
    ):
        run.describe(baseline_config(), {"clients": tmp_path / "manifest.json"})
    log = log_of_stopped_run(tmp_path / "seed_0")
    assert log is not None and "stopped: ProvenanceError" in log.read_text()


def test_a_run_without_its_settings_cannot_finish(tmp_path: Path) -> None:
    """The folder would not say what was run."""
    config = baseline_config()
    with (
        pytest.raises(RunFolderError, match="describe"),
        start_run(tmp_path / "seed_0", config, 0) as run,
    ):
        summary = fill_folder(run, config, 0)
        run._config = None
        run.finish(summary)


def test_every_stopped_try_keeps_its_own_log(tmp_path: Path) -> None:
    """In the order they happened, through more tries than one digit can count."""
    out_dir = tmp_path / "seed_0"
    for number in range(1, 12):
        with pytest.raises(ValueError), start_run(out_dir, baseline_config(), 0):
            raise ValueError(f"try number {number}.")
    finished = do_run(out_dir, baseline_config())
    logs = [(folder / "log.txt").read_text() for folder in earlier_tries(finished)]
    assert len(logs) == 11
    assert all(f"try number {number}." in log for number, log in enumerate(logs, start=1))
    [start] = [e for e in read_events(finished / "events.jsonl") if e["event"] == "command_started"]
    assert start["data"]["options"]["try"] == 12


def test_a_run_without_a_log_does_not_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nobody could explain its results. The place is free again afterwards."""

    def refuse(self: LogFiles) -> None:
        """The disk is full."""
        raise OSError("no space left")

    monkeypatch.setattr(LogFiles, "open", refuse)
    with pytest.raises(RunFolderError, match="could not open the log"):
        start_run(tmp_path / "seed_0", baseline_config(), 0)
    monkeypatch.undo()
    do_run(tmp_path / "seed_0", baseline_config())


# ----------------------------------------------------------------------------------------- paths
def test_the_path_names_the_experiment_the_condition_and_the_seed(tmp_path: Path) -> None:
    """``<runs>/<experiment>/<condition_id>/seed_<k>``, before and after the model is built."""
    config = ResolvedConfig()
    path = run_folder_path(tmp_path, "exp1", config, 3)
    assert path == tmp_path / "exp1" / config.condition_id() / "seed_3"
    assert run_folder_path(tmp_path, "exp1", config.with_model_size(7_555), 3) == path


@pytest.mark.parametrize("experiment", ["", "../elsewhere", "a/b", ".hidden", "name with space"])
def test_an_experiment_name_cannot_lead_elsewhere(tmp_path: Path, experiment: str) -> None:
    """Only simple names are accepted."""
    with pytest.raises(RunFolderError, match="experiment name"):
        run_folder_path(tmp_path, experiment, ResolvedConfig(), 0)


def test_a_negative_seed_is_refused(tmp_path: Path) -> None:
    """It could not have made streams either."""
    with pytest.raises(RunFolderError, match="seed"):
        run_folder_path(tmp_path, "exp1", ResolvedConfig(), -1)


def test_the_run_folder_is_written_to_the_disk_before_it_gets_its_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every file is flushed first, so a power cut cannot leave the name on empty files."""
    events: list[str] = []
    real_flush, real_rename = run_folder.flush_file, os.rename

    def flush(path: Path) -> None:
        """Note the flush and do it."""
        events.append(path.name)
        real_flush(path)

    def rename(source: Path, target: Path) -> None:
        """Note the rename and do it."""
        events.append("rename")
        real_rename(source, target)

    monkeypatch.setattr(run_folder, "flush_file", flush)
    monkeypatch.setattr(run_folder.os, "rename", rename)
    folder = do_run(tmp_path / "seed_0", baseline_config())
    assert set(names(folder)) <= set(events[: events.index("rename")])


def test_provenance_in_the_folder_has_both_times(tmp_path: Path) -> None:
    """The end time is there once the run is finished, and was empty while it ran."""
    config = baseline_config()
    with start_run(tmp_path / "seed_0", config, 0) as run:
        run.describe(config, {})
        started = json.loads((run.path / "provenance.json").read_text())
        folder = run.finish(fill_folder(run, config, 0))
    ended = json.loads((folder / "provenance.json").read_text())
    assert started["ended_at"] is None and ended["ended_at"] >= ended["started_at"]
    assert {**ended, "ended_at": None} == started
