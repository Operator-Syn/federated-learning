"""Reading finished run folders back, and refusing those that are not."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from ambagai.logging.finished_run import (
    FinishedRunError,
    find_runs,
    open_run,
    require_fields,
)
from ambagai.logging.summary import METRIC_FIELDS, RUN_FIELDS
from tests.made_up_run import STATIONS, baseline_config, do_run


@pytest.fixture(scope="module")
def experiment(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Two conditions, one with seeds 2 and 10 and one with seed 0."""
    folder = tmp_path_factory.mktemp("runs") / "exp1"
    for config, seed in (
        (baseline_config(), 10),
        (baseline_config(), 2),
        (baseline_config(K=5), 0),
    ):
        do_run(folder / config.condition_id() / f"seed_{seed}", config, seed)
    return folder


def test_a_run_reads_back_what_was_written(experiment: Path) -> None:
    """The summary, the settings, the rounds and the tiers by position."""
    config = baseline_config()
    run = open_run(experiment / config.condition_id() / "seed_2")
    assert set(run.summary) == {*RUN_FIELDS, *METRIC_FIELDS}
    assert (run.seed, run.condition_id) == (2, config.condition_id())
    assert run.config == config and run.config_hash == config.config_hash()
    assert run.rounds()["round"].tolist() == list(range(1, 13))
    assert list(run.rounds(["round", "duration"])) == ["round", "duration"]
    assert run.rounds()["cum_time"].iloc[-1] == run.summary["total_time"]
    assert len(run.tiers) == STATIONS and run.tiers.count("medium") == 15


def test_all_runs_of_an_experiment_are_found_in_order(experiment: Path) -> None:
    """Seed 2 comes before seed 10, which is not the order of the names."""
    runs = find_runs(experiment)
    seeds = {run.condition_id: [] for run in runs}
    for run in runs:
        seeds[run.condition_id].append(run.seed)
    assert seeds == {
        baseline_config().condition_id(): [2, 10],
        baseline_config(K=5).condition_id(): [0],
    }
    assert find_runs(experiment.parent / "nothing_yet") == []


def test_unfinished_runs_are_left_out_and_named(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The mean of an experiment would otherwise be over fewer seeds without a word."""
    config = baseline_config()
    do_run(tmp_path / "exp1" / config.condition_id() / "seed_0", config, 0)
    stopped = tmp_path / "exp1" / config.condition_id() / "unfinished_seed_1"
    stopped.mkdir()
    # The lock file of a killed run and other files are no runs.
    stopped.with_name("unfinished_seed_1.lock").touch()
    with caplog.at_level(logging.INFO, "ambagai"):
        assert [run.seed for run in find_runs(tmp_path / "exp1")] == [0]
    [record] = [r for r in caplog.records if "finished runs" in r.getMessage()]
    assert record.levelno == logging.WARNING and "left out 1" in record.getMessage()
    with pytest.raises(FinishedRunError, match="stopped or is still going"):
        open_run(stopped)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda summary: summary.pop("seed"), "damaged, it lacks seed"),
        (lambda summary: summary.update(typo=1), "unknown summary fields \\['typo'\\]"),
    ],
)
def test_a_broken_summary_is_refused(tmp_path: Path, change: object, message: str) -> None:
    """One that does not say which run it is, and one with a field nobody knows."""
    folder = do_run(tmp_path / "exp1/c/seed_0", baseline_config())
    path = folder / "summary.json"
    summary = json.loads(path.read_text())
    change(summary)  # type: ignore[operator]
    path.write_text(json.dumps(summary))
    with pytest.raises(FinishedRunError, match=message):
        find_runs(tmp_path / "exp1")


def test_a_folder_that_changed_after_the_run_is_refused(tmp_path: Path) -> None:
    """No summary, a cut-off one, fewer rounds than T, and settings of another run."""
    folder = do_run(tmp_path / "exp1/c/seed_0", baseline_config())
    summary = folder / "summary.json"
    text = summary.read_text()
    summary.write_text(json.dumps(json.loads(text) | {"T": 13}))
    with pytest.raises(FinishedRunError, match="12 rounds, but the summary says 13"):
        open_run(folder).rounds()
    summary.write_text(json.dumps(json.loads(text) | {"config_hash": "0" * 64}))
    with pytest.raises(FinishedRunError, match="config hash"):
        _ = open_run(folder).config
    summary.write_text(text[:100])
    with pytest.raises(FinishedRunError, match="not valid JSON"):
        open_run(folder)
    summary.unlink()
    with pytest.raises(FinishedRunError, match="not a finished run"):
        open_run(folder)


def test_a_run_of_an_older_version_stays_readable(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Fields that came later read as not computed and are named; what needs one stops."""
    config = baseline_config()
    for seed in (0, 1):
        do_run(tmp_path / "exp1/c" / f"seed_{seed}", config, seed)
    path = tmp_path / "exp1/c/seed_1/summary.json"
    old = {
        k: v for k, v in json.loads(path.read_text()).items() if k not in ("min_u", "total_time")
    }
    path.write_text(json.dumps(old))
    with caplog.at_level(logging.INFO, "ambagai"):
        runs = find_runs(tmp_path / "exp1")
    [message] = [r.getMessage() for r in caplog.records if "is from before" in r.getMessage()]
    who = f"{config.condition_id()}/seed_1"
    assert who in message and "min_u, total_time" in message
    assert runs[1].summary["min_u"] is None and runs[1].summary["T"] == 12
    require_fields(runs, ["T", "D"])
    with pytest.raises(FinishedRunError, match=f"total_time in {who}. Do them again"):
        require_fields(runs, ["T", "total_time"])
