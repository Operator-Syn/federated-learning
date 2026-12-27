"""Reading finished run folders back, and refusing those that are not."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml

from ambagai.config.schema import settings_hash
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


@pytest.fixture
def run_folder(tmp_path: Path) -> Path:
    """The folder of one finished run, in its place under ``exp1``."""
    config = baseline_config()
    return do_run(tmp_path / "exp1" / config.condition_id() / "seed_0", config)


def set_field(folder: Path, **values: object) -> None:
    """Change fields of a run's summary; None takes the field out."""
    path = folder / "summary.json"
    summary = json.loads(path.read_text()) | values
    path.write_text(json.dumps({k: v for k, v in summary.items() if v is not None}))


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"seed": None}, "damaged, it lacks seed"),
        ({"typo": 1}, r"unknown summary fields \['typo'\]"),
        ({"T": 13}, "12 rounds, but the summary says 13"),
        ({"config_hash": "0" * 64}, "config hash"),
        ({"min_u": float("nan")}, "NaN is not a number"),
    ],
)
def test_a_broken_summary_is_refused(
    run_folder: Path, values: dict[str, object], message: str
) -> None:
    """It does not say which run it is, holds what no run writes, or fits other files."""
    set_field(run_folder, **values)
    with pytest.raises(FinishedRunError, match=message):
        find_runs(run_folder.parents[1])


def cut(path: Path) -> None:
    """Keep the first half of a file, as after a copy that broke off."""
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])


def edit(path: Path) -> None:
    """Change the learning rate in a run's settings."""
    text = path.read_text()
    assert "lr: 0.01" in text
    path.write_text(text.replace("lr: 0.01", "lr: 0.1"))


@pytest.mark.parametrize(
    ("name", "damage", "message"),
    [
        ("summary.json", Path.unlink, "not a finished run"),
        ("summary.json", cut, "not valid JSON"),
        ("rounds.parquet", Path.unlink, "rounds.parquet is missing or damaged"),
        ("rounds.parquet", cut, "rounds.parquet is missing or damaged"),
        ("config.resolved.yaml", Path.unlink, "config file not found"),
        ("config.resolved.yaml", cut, "not (a complete config|valid YAML)"),
        ("config.resolved.yaml", edit, "one of the two was changed after the run"),
    ],
)
def test_damage_is_noticed_when_only_a_score_is_read(
    run_folder: Path, name: str, damage: object, message: str
) -> None:
    """Tuning reads nothing but the summary, so opening the run has to look at the other files."""
    damage(run_folder / name)  # type: ignore[operator]
    with pytest.raises(FinishedRunError, match=message) as caught:
        find_runs(run_folder.parents[1])
    assert "seed_0" in str(caught.value)


def test_a_run_in_the_folder_of_another_is_refused(run_folder: Path) -> None:
    """A copy as another seed, or below another condition, would count the same run twice."""
    copy = run_folder.with_name("seed_1")
    shutil.copytree(run_folder, copy)
    with pytest.raises(FinishedRunError, match="seed_1 holds the run .*/seed_0, so it was copied"):
        find_runs(run_folder.parents[1])
    other = run_folder.parents[1] / "baseline_fedavg_S0_K10_00000000/seed_0"
    other.parent.mkdir()
    copy.rename(other)
    with pytest.raises(FinishedRunError, match="S0_K10_00000000/seed_0 holds the run baseline"):
        find_runs(run_folder.parents[1])
    # A folder that was chosen by hand has a name of its own.
    assert open_run(other).seed == 0


@pytest.mark.parametrize("order", [[*range(11), 0], [*range(11, -1, -1)]])
def test_rounds_out_of_order_are_refused(run_folder: Path, order: list[int]) -> None:
    """One round twice and one missing, or all in reverse: the count is right, the times are not."""
    path = run_folder / "rounds.parquet"
    pd.read_parquet(path).iloc[order].to_parquet(path)
    with pytest.raises(FinishedRunError, match="does not hold the rounds 1 to 12"):
        open_run(run_folder).rounds(["duration"])


def test_settings_from_before_the_newest_keys_are_still_checked(run_folder: Path) -> None:
    """The hash comes from the file, so a run stays usable when the schema grows."""
    path = run_folder / "config.resolved.yaml"
    settings = yaml.safe_load(path.read_text())
    del settings["stats"]["alpha"]
    path.write_text(yaml.safe_dump(settings))
    set_field(run_folder, config_hash=settings_hash(settings))
    run = open_run(run_folder)
    assert run.config.stats.alpha == 0.05 and run.config.config_hash() != run.config_hash


def test_a_run_of_an_older_version_stays_readable(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Fields that came later read as not computed and are named; what needs one stops."""
    config = baseline_config()
    for seed in (0, 1):
        do_run(tmp_path / "exp1" / config.condition_id() / f"seed_{seed}", config, seed)
    path = tmp_path / "exp1" / config.condition_id() / "seed_1/summary.json"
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
