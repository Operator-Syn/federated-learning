"""Validation check 1 from the trainings to its report, on made-up data (T-EXP-04)."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from typer.testing import CliRunner

from ambagai.cli import EXIT_CHECK_FAILED, EXIT_DATA, EXIT_UNFINISHED, app
from ambagai.config.schema import ResolvedConfig
from ambagai.engine.simulation import load_simulation
from ambagai.experiments.check1 import pooled
from ambagai.experiments.check1 import run as check1_run
from ambagai.experiments.check1.exact import ExactCase
from ambagai.experiments.check1.pooled import RESULT_FILE, PooledJob, train_pooled
from ambagai.experiments.check1.run import EXPERIMENT, LOCK_FILE, run_check1
from ambagai.experiments.planner import PlanError
from ambagai.experiments.processes import Ended
from ambagai.experiments.validation import CheckResult, validation_folder
from ambagai.logging.file_lock import FileLock
from ambagai.logging.log_files import EVENTS_FILE
from ambagai.logging.outputs import PACKAGE_LOGGER
from ambagai.logging.read_events import read_events
from ambagai.models.params import Params, params_hash
from ambagai.training.sgd import TrainingError
from tests.small_dataset import data_overrides, small_config
from tests.small_plans import in_this_process

SMALL = ("fl.T=4", "engine.name=native")


def config_for(root: Path, *overrides: str) -> ResolvedConfig:
    """The check's own config on the made-up data, with four rounds."""
    return small_config(root, *SMALL, *overrides, experiment=EXPERIMENT)


def pooled_files(root: Path) -> list[Path]:
    """Every pooled result of the check, in seed order."""
    return sorted((root / "runs" / EXPERIMENT).glob(f"*/pooled_seed_*/{RESULT_FILE}"))


@pytest.fixture(scope="module")
def exact_cases() -> list[Any]:
    """What the exact case found, once a check has worked it out."""
    return []


@pytest.fixture(scope="module")
def finished(small_dataset: Path, exact_cases: list[Any]) -> CheckResult:
    """One whole check with two seeds; the tests of this file use its trainings again."""
    real = check1_run.run_exact_case

    def note(*arguments: Any) -> Any:
        """Work out the exact case and keep what it found."""
        exact_cases.append(real(*arguments))
        return exact_cases[-1]

    with in_this_process(), pytest.MonkeyPatch.context() as patch:
        patch.setattr(check1_run, "run_exact_case", note)
        return run_check1(config_for(small_dataset), [0, 1], small_dataset, 2)


@pytest.fixture(autouse=True)
def exact_case_once(
    finished: CheckResult, exact_cases: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Take the exact case from the first check. It takes seconds and is the same every time."""
    monkeypatch.setattr(check1_run, "run_exact_case", lambda *_: exact_cases[0])


@pytest.fixture
def no_new_training(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail as soon as anything is trained again."""

    def refuse(_: object, tasks: Sequence[object], *__: object, **___: object) -> Iterator[None]:
        """Stand in for the function that starts trainings: fine only without a task."""
        assert not tasks, "a finished training was started again"
        yield from ()

    monkeypatch.setattr(check1_run, "work_side_by_side", refuse)
    monkeypatch.setattr("ambagai.experiments.runner.work_side_by_side", refuse)


# ---------------------------------------------------------------------------------------- the files
def test_the_report_has_both_comparisons_and_says_which_decides(finished: CheckResult) -> None:
    assert [rule.passed for rule in finished.rules][:3] == [True, True, True]
    text = finished.files[0].read_text(encoding="utf-8")
    assert "This is a trial" in text and "In this check **equal steps** decide" in text
    assert "equal passes" in text and "highest in validation" in text
    assert "BHS" not in text and "{" not in text  # no station, and every number is filled in


def test_every_rule_is_judged_and_in_the_report(finished: CheckResult) -> None:
    """A rule that got lost would let the check pass without looking."""
    text = finished.files[0].read_text(encoding="utf-8")
    expected = ["averaged model is the pooled one", "wrong on purpose", "All 47", "are close"]
    assert len(finished.rules) == len(expected)
    for rule, words in zip(finished.rules, expected, strict=True):
        assert words in rule.name and rule.name in text


def test_the_pooled_model_starts_from_the_first_weights_of_the_federated_run(
    small_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """From other weights a gap could come from the start and not from the averaging."""
    started: list[Params] = []

    def stop(_: object, start: Params, *__: object) -> None:
        """Stand in for the training: keep the first weights and go no further."""
        started.append([values.copy() for values in start])
        raise TrainingError("far enough")

    monkeypatch.setattr(pooled, "train_centralized", stop)
    config = config_for(small_dataset)
    with pytest.raises(TrainingError, match="far enough"):
        train_pooled(PooledJob(config, 1, small_dataset, tmp_path / "pooled_seed_1"))
    federated = load_simulation(config, 1, small_dataset).first_params
    assert [params_hash(one) for one in started] == [params_hash(federated)]


def test_other_seeds_and_settings_give_a_trial(finished: CheckResult) -> None:
    """So a quick look never replaces the real report. The file beside it names the runs."""
    names = [path.name for path in finished.files]
    assert names == [
        "check1_trial.md", "check1_trial.csv", "check1_trial_curves.csv", "check1_trial.png",
        "check1_trial_training.png",
    ]  # fmt: skip
    folder = finished.files[0].parent
    assert not (folder / "check1.md").exists()
    origin = json.loads((folder / "check1_trial.meta.json").read_text(encoding="utf-8"))
    assert [run["seed"] for run in origin["runs"]] == [0, 1]
    assert {"seeds", "fl.T"} <= set(origin["why_trial"])


def test_the_curves_hold_both_trainings_of_every_seed(finished: CheckResult) -> None:
    """Four rounds of two local passes against eight pooled passes."""
    rows = pd.read_csv(finished.files[2])
    lengths = rows.groupby(["seed", "side"]).size().to_dict()
    assert lengths == {(0, "federated"): 4, (0, "pooled"): 8, (1, "federated"): 4, (1, "pooled"): 8}
    scores = pd.read_csv(finished.files[1])
    last = rows[(rows["side"] == "pooled") & (rows["passes"] == 8)]["val_ba"]
    assert scores["pooled_equal_passes"].tolist() == pytest.approx(last.tolist())


# --------------------------------------------------------------------------------------- once more
def test_finished_trainings_are_used_again(
    finished: CheckResult, small_dataset: Path, no_new_training: None
) -> None:
    """Also when only the limits change, because they are not part of a run."""
    before = finished.files[2].read_bytes()
    judged = config_for(small_dataset, "validation.check1_judged=equal_passes")
    again = run_check1(judged, [0, 1], small_dataset, 2)
    assert "with equal passes; for information" in again.rules[-1].found
    assert again.files[2].read_bytes() == before


@pytest.mark.parametrize(
    "spoil",
    [
        lambda path: path.write_text('{"seed": 0, "curve": ['),
        lambda path: path.write_text(path.read_text().replace("train_ba", "other")),
        lambda path: path.write_text(
            json.dumps(json.loads(path.read_text()) | {"data_manifests": {"labelled": "other"}})
        ),
    ],
    ids=["cut_off", "older_version", "other_data"],
)
def test_an_unusable_pooled_training_is_done_again(
    finished: CheckResult, small_dataset: Path, spoil: Callable[[Path], None]
) -> None:
    first = pooled_files(small_dataset)[0]
    before = json.loads(first.read_text())
    spoil(first)
    with in_this_process():
        run_check1(config_for(small_dataset), [0, 1], small_dataset, 1)
    after = json.loads(first.read_text())
    assert after["final_model_hash"] == before["final_model_hash"]
    assert after["curve"] == before["curve"]
    assert after["data_manifests"] == before["data_manifests"]


def test_a_pooled_training_gives_the_same_in_a_process_of_its_own(
    finished: CheckResult, small_dataset: Path
) -> None:
    """As in a real check. It also shows that a missing training is done."""
    first = pooled_files(small_dataset)[0]
    before = json.loads(first.read_text())
    first.unlink()
    run_check1(config_for(small_dataset), [0, 1], small_dataset, 1)
    after = json.loads(first.read_text())
    assert after["final_model_hash"] == before["final_model_hash"]
    assert after["curve"] == before["curve"]


def test_a_training_that_fails_twice_ends_the_check_and_keeps_the_others(
    finished: CheckResult, small_dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The command says which seed is missing, and has a status of its own for it."""
    monkeypatch.chdir(small_dataset)
    first, second = pooled_files(small_dataset)[:2]
    kept, lost = second.read_bytes(), first.read_bytes()
    first.unlink()
    monkeypatch.setattr(check1_run, "work_side_by_side", _nothing_works)
    done = CliRunner().invoke(app, _command(small_dataset))
    assert done.exit_code == EXIT_UNFINISHED, done.output
    assert "seed 0 failed twice" in done.output and "Traceback" not in done.output
    assert second.read_bytes() == kept
    first.write_bytes(lost)


def _nothing_works(
    _: object, tasks: Sequence[PooledJob], *__: object
) -> Iterator[Ended[PooledJob]]:
    """Stand in for the processes: every training ends with a problem."""
    for task in tasks:
        yield Ended(task, "TrainingError: made up", 0.1)


def test_a_second_check_at_the_same_time_is_refused(
    finished: CheckResult, small_dataset: Path
) -> None:
    lock = FileLock(small_dataset / "runs" / EXPERIMENT / LOCK_FILE)
    try:
        with pytest.raises(PlanError, match="already running"):
            run_check1(config_for(small_dataset), [0, 1], small_dataset, 1)
    finally:
        lock.release()


# ------------------------------------------------------------------------------------ the command
def _command(root: Path, *extra: str) -> list[str]:
    """The check as typed, for one seed on the made-up data."""
    settings = [part for one in (*data_overrides(root), *SMALL) for part in ("--set", one)]
    return ["validate", "check1", "--seed", "0", "--workers", "1", *settings, *extra]


def test_the_command_tells_the_result_and_logs_it(
    finished: CheckResult, small_dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(small_dataset)
    wide = "validation.check1_ba_tolerance=0.99"
    done = CliRunner().invoke(app, _command(small_dataset, "--set", wide))
    assert done.exit_code == 0, done.output
    assert "check1 passed" in done.output and "BHS" not in done.output
    logs = validation_folder(small_dataset) / "logs"
    newest = max(logs.glob("*check1*"), key=lambda folder: folder.stat().st_mtime_ns)
    events = {event["event"]: event["data"] for event in read_events(newest / EVENTS_FILE)}
    assert events["validation_started"]["limits"]["check1_judged"] == "equal_steps"
    assert events["exact_case_checked"]["passed"] is True
    assert events["pooled_trainings_found"]["missing"] == 0
    assert set(events["trainings_compared"]["gaps"]) == {"equal_passes", "equal_steps"}
    assert len(events["overfitting_looked_for"]["curve"]["train_ba"]) == 8
    assert events["validation_finished"]["passed"] is True
    assert "BHS" not in (newest / EVENTS_FILE).read_text(encoding="utf-8")


def test_a_check_that_fails_has_an_exit_status_of_its_own(
    finished: CheckResult, small_dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A wrong average fails the check, however small the gap between the scores is."""
    monkeypatch.chdir(small_dataset)
    broken = ExactCase(rounds=20, moved=1.0, apart=0.1)
    monkeypatch.setattr(check1_run, "run_exact_case", lambda *_: (broken, {}))
    done = CliRunner().invoke(
        app, _command(small_dataset, "--set", "validation.check1_ba_tolerance=0.99")
    )
    assert done.exit_code == EXIT_CHECK_FAILED, done.output
    assert "check1 FAILED" in done.output and "Traceback" not in done.output


def test_without_data_the_command_ends_with_a_data_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The progress on the screen ends with the command, also after an error."""
    monkeypatch.chdir(tmp_path)
    before = list(logging.getLogger(PACKAGE_LOGGER).handlers)
    done = CliRunner().invoke(app, ["validate", "check1", "--seed", "0"])
    assert done.exit_code == EXIT_DATA, done.output
    assert "not found" in done.output and "Traceback" not in done.output
    assert logging.getLogger(PACKAGE_LOGGER).handlers == before
