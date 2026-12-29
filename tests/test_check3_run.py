"""Validation check 3 from the runs to its report, on made-up data (T-EXP-06).

A check is only worth something when it can fail, so most tests here break a record or the floor.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from ambagai.cli import EXIT_CHECK_FAILED, EXIT_DATA, EXIT_UNFINISHED, EXIT_USAGE, app
from ambagai.config.schema import ResolvedConfig
from ambagai.engine.seeds import derive_streams
from ambagai.experiments.check3 import run as check3_run
from ambagai.experiments.check3.audit import Audit, Record, audit, online_lists, read_record
from ambagai.experiments.check3.rules import record_rules, wrong_rule
from ambagai.experiments.check3.run import EXPERIMENT, NoFloorError, run_check3
from ambagai.experiments.check3.wrong import (
    judge_right_floor,
    judge_wrong_floors,
    no_floor,
    replay,
    right_floor,
)
from ambagai.experiments.validation import CheckResult, validation_folder
from ambagai.logging.file_lock import FileLock
from ambagai.logging.finished_run import FinishedRun, find_runs
from ambagai.logging.log_files import EVENTS_FILE
from ambagai.logging.read_events import read_events
from ambagai.selection import floor as floor_module
from tests.small_dataset import data_overrides, small_config

SMALL = ("fl.T=4", "engine.name=native")


def config_for(root: Path, *overrides: str) -> ResolvedConfig:
    """The check's own config on the made-up data, with four rounds."""
    return small_config(root, *SMALL, *overrides, experiment=EXPERIMENT)


@pytest.fixture(scope="module")
def finished(small_dataset: Path) -> CheckResult:
    """One whole check with two seeds; the tests of this file use its runs again."""
    return run_check3(config_for(small_dataset), [0, 1], small_dataset, 2)


@pytest.fixture(scope="module")
def record(finished: CheckResult, small_dataset: Path) -> Record:
    """What the run of seed 0 wrote down."""
    assert finished.files
    return read_record(find_runs(small_dataset / "runs" / EXPERIMENT)[0])


# --------------------------------------------------------------------------------- the whole check
def test_the_real_floor_passes_every_rule(finished: CheckResult) -> None:
    assert finished.passed, [rule for rule in finished.rules if not rule.passed]
    assert len(finished.rules) == 6
    assert finished.rules[2].found == "0 of 8 rounds"


def test_the_report_has_every_number_and_no_station_id(finished: CheckResult) -> None:
    text = finished.files[0].read_text(encoding="utf-8")
    assert "This is a trial" in text and "**Result: passed.**" in text
    assert "More than K behind" in text and "Places through the floor" in text
    assert "0.1 x 40 = 4" in text
    assert "BHS" not in text and "{" not in text


def test_the_files_name_the_runs_and_are_a_trial(finished: CheckResult) -> None:
    assert [path.name for path in finished.files] == [
        "check3_trial.md", "check3_trial.csv", "check3_trial.png",
    ]  # fmt: skip
    folder = finished.files[0].parent
    origin = json.loads((folder / "check3_trial.meta.json").read_text(encoding="utf-8"))
    assert [run["seed"] for run in origin["runs"]] == [0, 1]
    table = pd.read_csv(finished.files[1])
    assert len(table) == 2 * 4 and table["left_out"].isna().all()
    assert (table["behind"] >= table["selected_from_behind"]).all()


def test_a_run_reports_its_own_violations(finished: CheckResult, small_dataset: Path) -> None:
    """Every run with a floor counts them for its summary, in every experiment."""
    assert finished.files
    for run in find_runs(small_dataset / "runs" / EXPERIMENT):
        assert run.summary["floor_violations"] == 0


# ------------------------------------------------------------------------------ what it must reject
@pytest.mark.parametrize("share_online", [1.0, 0.75, 0.4, 0.1])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_every_wrong_floor_is_rejected_whoever_is_online(share_online: float, seed: int) -> None:
    """Also when everybody is online, and when only five of the 47 stations usually are."""
    drawn = derive_streams(seed).availability.random((150, 47)) < share_online
    some_run = Record(seed, 10, 0.10, drawn, online_lists(drawn), [], [])
    assert judge_right_floor(some_run).accepted
    accepted = [name for name, one in judge_wrong_floors(some_run).items() if one.accepted]
    assert not accepted


def test_the_order_can_only_be_tested_after_an_outage(record: Record) -> None:
    """Why the replay has a power cut: there the waiting stations are not all equally far behind."""
    assert judge_right_floor(record).order_mattered


def _with_selected(record: Record, t: int, selected: Sequence[int]) -> Record:
    """Write other stations into the round table for one round."""
    rounds = [list(stations) for stations in record.selected]
    rounds[t - 1] = list(selected)
    return replace(record, selected=rounds)


@pytest.mark.parametrize(
    ("spoil", "broken"),
    [
        (lambda one: _with_selected(one, 60, [*one.selected[59], 46, 45]), 1),
        (lambda one: _with_selected(one, 60, one.selected[59][:-1]), 1),
        (lambda one: _with_selected(one, 60, [one.selected[59][0]] * 10), 1),
        (lambda one: replace(one, online=[[], *one.online[1:]]), 0),
    ],
)  # fmt: skip
def test_a_spoiled_table_breaks_its_rule(
    record: Record, spoil: Callable[[Record], Record], broken: int
) -> None:
    """Too many, too few or repeated stations, and another list of who was online."""
    spoiled = audit(spoil(replay(record, right_floor)))
    rules = record_rules([spoiled])
    assert not rules[broken].passed and "seed 0 from round" in rules[broken].found


def test_a_mistake_in_a_later_seed_fails_the_check(
    finished: CheckResult, small_dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every seed is judged and not only the first: here seed 1 played without a floor."""
    assert finished.passed

    def without_a_floor_in_seed_1(run: FinishedRun) -> Record:
        """Read seed 0 as it is and seed 1 as if nobody had looked at the floor."""
        written = read_record(run)
        return written if run.seed == 0 else replay(written, no_floor)

    monkeypatch.setattr(check3_run, "read_record", without_a_floor_in_seed_1)
    result = run_check3(config_for(small_dataset), [0, 1], small_dataset, 1)
    passed_over = result.rules[3]
    assert not result.passed and not passed_over.passed
    assert "seed 1 from round" in passed_over.found and "seed 0" not in passed_over.found


def test_an_accepted_mistake_or_a_rejected_right_floor_fails_the_check(record: Record) -> None:
    good, bad = audit(replay(record, right_floor)), audit(replay(record, no_floor))
    assert wrong_rule(good, {"a mistake": bad}).passed
    assert "accepted: a mistake" in wrong_rule(good, {"a mistake": good}).found
    assert "right floor was rejected" in wrong_rule(bad, {"a mistake": bad}).found


def test_a_broken_floor_in_the_code_fails_the_check(
    finished: CheckResult, small_dataset: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A mistake in the real floor: nobody is ever behind. The floor's log agrees with itself."""
    assert finished.passed
    monkeypatch.setattr(floor_module, "stations_behind", lambda *_: [])
    # Runs in this process, so that they see the broken floor. Another folder keeps them apart.
    monkeypatch.setattr(check3_run, "finish_jobs", _run_here(small_dataset))
    config = config_for(small_dataset, f"log.dir={tmp_path / 'runs'}")
    result = run_check3(config, [0], small_dataset, 1)
    assert not result.passed
    failed = [rule.name for rule in result.rules if not rule.passed]
    assert "What the floor logs about itself is what the tables give" in failed
    [event] = [
        event
        for event in read_events(next((tmp_path / "runs").glob(f"{EXPERIMENT}/*/*/{EVENTS_FILE}")))
        if event["event"] == "run_measured"
    ]
    assert event


def _run_here(root: Path) -> Callable[..., None]:
    """Make a stand-in for the function that starts runs in processes of their own."""
    from ambagai.engine.native import NativeEngine

    def finish(jobs: Sequence[check3_run.Job], *_: object) -> None:
        """Do every run in this process."""
        for job in jobs:
            NativeEngine(root).run(job.config, job.seed, job.folder)

    return finish


# ------------------------------------------------------------------------------------- the command
def _command(root: Path, *more: str) -> list[str]:
    """The command on the made-up data."""
    sets = [word for value in (*data_overrides(root), *SMALL) for word in ("--set", value)]
    return ["validate", "check3", "--seed", "0", "--workers", "1", *sets, *more]


def test_the_command_prints_every_rule_and_logs_every_verdict(
    finished: CheckResult, small_dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert finished.passed
    monkeypatch.chdir(small_dataset)
    done = CliRunner().invoke(app, _command(small_dataset))
    assert done.exit_code == 0, done.output
    assert done.output.count("passed: ") == 6 and "check3 passed" in done.output
    log = max((validation_folder(small_dataset) / "logs").glob("validate-check3_*"))
    events = [event["event"] for event in read_events(log / EVENTS_FILE)]
    assert events.count("floor_audited") == 1 and events.count("wrong_floor_checked") == 12


def test_a_failed_check_has_an_exit_status_of_its_own(
    finished: CheckResult, small_dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert finished.passed
    monkeypatch.chdir(small_dataset)

    def nothing_is_wrong(record: Record) -> dict[str, Audit]:
        """Judge a right floor as if it had a mistake, so that one is accepted."""
        return {"a mistake that nobody sees": judge_right_floor(record)}

    monkeypatch.setattr(check3_run, "judge_wrong_floors", nothing_is_wrong)
    done = CliRunner().invoke(app, _command(small_dataset))
    assert done.exit_code == EXIT_CHECK_FAILED, done.output
    assert "check3 FAILED" in done.output and "Traceback" not in done.output


@pytest.mark.parametrize(
    "setting", ["selection.floor.rho=0", "selection.mechanism=baseline_fedavg"]
)
def test_without_a_floor_there_is_nothing_to_check(
    setting: str, small_dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(small_dataset)
    done = CliRunner().invoke(app, _command(small_dataset, "--set", setting))
    assert done.exit_code == EXIT_USAGE, done.output
    assert "needs a participation floor" in done.output and "Traceback" not in done.output
    with pytest.raises(NoFloorError):
        run_check3(config_for(small_dataset, "selection.floor.rho=0"), [0], small_dataset)


def test_a_second_check_waits_for_the_first(
    finished: CheckResult, small_dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert finished.passed
    monkeypatch.chdir(small_dataset)
    lock = FileLock(small_dataset / "runs" / EXPERIMENT / "plan.lock")
    try:
        done = CliRunner().invoke(app, _command(small_dataset))
    finally:
        lock.release()
    assert done.exit_code == EXIT_UNFINISHED, done.output
    assert "already running" in done.output


def test_without_data_the_command_ends_with_a_data_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    done = CliRunner().invoke(app, ["validate", "check3", "--seed", "0"])
    assert done.exit_code == EXIT_DATA, done.output
    assert "not found" in done.output and "Traceback" not in done.output


def test_the_rates_of_an_audit_by_hand() -> None:
    """Station 0 in both rounds and station 1 in one of two; one of three places went to F(t)."""
    drawn = np.ones((2, 3), dtype=bool)
    record = Record(0, 2, 0.5, drawn, online_lists(drawn), [[0, 1], [0]], [])
    found = audit(record)
    assert found.selection_rates.tolist() == [1.0, 0.5, 0.0]
    # Round 1: 0.5 selections are due and both selected stations are behind. Round 2: 1 is due, and
    # only station 2 is behind, which is left out.
    assert found.floor_share == pytest.approx(2 / 3) and found.left_out == [2]
