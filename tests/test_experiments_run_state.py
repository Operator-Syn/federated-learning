"""Which run folders a plan may count as finished."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from ambagai.engine.launch import build_engine
from ambagai.experiments.planner import Condition, Job, list_jobs
from ambagai.experiments.run_state import RunState, inspect_run, set_aside
from ambagai.logging.provenance import data_manifests, manifest_hashes
from tests.small_plans import small_job, small_overrides


@pytest.fixture(scope="module")
def finished(small_dataset: Path, tmp_path_factory: pytest.TempPathFactory) -> Job:
    """Do one quick run. Copy its folder before changing it."""
    job = small_job(small_dataset, tmp_path_factory.mktemp("finished"))
    build_engine(job.config, small_dataset).run(job.config, job.seed, job.folder)
    return job


@pytest.fixture(scope="module")
def other(small_dataset: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Do a run with another seed, scenario and size, in which a station failed once."""
    changed = ["availability.scenario=S2", "model.mlp.hidden=[5, 4]", "train.local_epochs=2"]
    overrides = small_overrides(small_dataset, *changed)
    [job] = list_jobs(
        "tuning", [Condition("other")], [1], tmp_path_factory.mktemp("other"), overrides
    )
    build_engine(job.config, small_dataset).run(job.config, job.seed, job.folder)
    failure = {"round": 1, "station": 0, "attempt": 1}
    path = job.folder / "training_failures.parquet"
    table = pd.read_parquet(path)
    pd.DataFrame([failure], columns=table.columns).to_parquet(path)
    return job.folder


@pytest.fixture
def copied(finished: Job, small_dataset: Path, tmp_path: Path) -> Job:
    """The same run in a folder of the test's own."""
    job = small_job(small_dataset, tmp_path)
    shutil.copytree(finished.folder, job.folder)
    return job


@pytest.fixture
def hashes(small_dataset: Path) -> dict[str, str]:
    """The hashes of the data the run read."""
    return manifest_hashes(data_manifests(small_dataset))


def change_summary(job: Job, **values: object) -> None:
    """Overwrite fields of a run's summary."""
    path = job.folder / "summary.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | values))


def test_a_finished_run_counts(copied: Job, hashes: dict[str, str]) -> None:
    assert inspect_run(copied, hashes).state is RunState.finished


def test_no_folder_and_an_empty_one_are_missing(
    small_dataset: Path, tmp_path: Path, hashes: dict[str, str]
) -> None:
    job = small_job(small_dataset, tmp_path)
    assert inspect_run(job, hashes).state is RunState.missing
    job.folder.mkdir(parents=True)
    assert inspect_run(job, hashes).state is RunState.missing


def cut(name: str) -> Callable[[Job], None]:
    """Keep only the first half of a file."""

    def damage(job: Job) -> None:
        content = (job.folder / name).read_bytes()
        (job.folder / name).write_bytes(content[: len(content) // 2])

    return damage


def put_a_file_in_its_place(job: Job) -> None:
    """Replace the run folder by a file with the same name."""
    shutil.rmtree(job.folder)
    job.folder.write_text("x")


DAMAGES: dict[str, tuple[Callable[[Job], object], str]] = {
    "a missing file": (lambda job: (job.folder / "tiers.json").unlink(), "tiers.json"),
    "an empty file": (lambda job: (job.folder / "final_model.pt").write_bytes(b""), "final_model"),
    # The run logged at INFO, so its log cannot be empty.
    "an empty log": (lambda job: (job.folder / "log.txt").write_bytes(b""), "log.txt"),
    "another seed": (lambda job: change_summary(job, seed=9), "seed"),
    "other settings": (lambda job: change_summary(job, config_hash="0" * 64), "config_hash"),
    "another score": (lambda job: change_summary(job, overall_val_ba_final=0.99), "last score"),
    "a file instead of a folder": (put_a_file_in_its_place, "a file has the name"),
}


@pytest.mark.parametrize("name", list(DAMAGES))
def test_a_damaged_run_never_counts(copied: Job, hashes: dict[str, str], name: str) -> None:
    damage, reason = DAMAGES[name]
    damage(copied)
    verdict = inspect_run(copied, hashes)
    assert verdict.state is RunState.damaged and reason in verdict.reason


FILES = [
    "config.resolved.yaml",
    "provenance.json",
    "availability.npy",
    "tiers.json",
    "timing.json",
    "rounds.parquet",
    "station_rounds.parquet",
    "mechanism_state.parquet",
    "training_failures.parquet",
    "final_model.pt",
    "summary.json",
    "log.txt",
    "events.jsonl",
]


def test_the_list_of_files_is_complete(finished: Job) -> None:
    assert sorted(FILES) == sorted(path.name for path in finished.folder.iterdir())


@pytest.mark.parametrize("name", FILES)
def test_a_cut_off_file_is_named(copied: Job, hashes: dict[str, str], name: str) -> None:
    cut(name)(copied)
    verdict = inspect_run(copied, hashes)
    assert verdict.state is RunState.damaged and verdict.reason.startswith(name)


# The log files and the mechanism's state have nothing in them that another file repeats. Under S0
# the tiers and the availability are the same in every run, and so is an empty list of failures.
@pytest.mark.parametrize(
    "name",
    [
        "config.resolved.yaml",
        "provenance.json",
        "timing.json",
        "rounds.parquet",
        "station_rounds.parquet",
        "final_model.pt",
        "summary.json",
        "availability.npy",
        "tiers.json",
        "training_failures.parquet",
    ],
)
def test_a_file_of_another_run_is_noticed(
    copied: Job, other: Path, hashes: dict[str, str], name: str
) -> None:
    shutil.copy(other / name, copied.folder / name)
    assert inspect_run(copied, hashes).state is RunState.damaged


def test_a_run_that_had_nothing_to_warn_of_is_finished(
    small_dataset: Path, tmp_path: Path, hashes: dict[str, str]
) -> None:
    quiet = ["log.level=WARNING", "timing.median_bandwidth=80", "model.mlp.hidden=[4, 4]"]
    [job] = list_jobs(
        "tuning", [Condition("quiet")], [0], tmp_path, small_overrides(small_dataset, *quiet)
    )
    build_engine(job.config, small_dataset).run(job.config, job.seed, job.folder)
    assert (job.folder / "events.jsonl").read_bytes() == b""
    assert inspect_run(job, hashes).state is RunState.finished
    # The level is not part of the id, so a plan that logs more finds the same run.
    louder = job.config.log.model_copy(update={"level": "INFO"})
    plan = replace(job, config=job.config.model_copy(update={"log": louder}))
    assert inspect_run(plan, hashes).state is RunState.finished
    (job.folder / "events.jsonl").unlink()
    assert "events.jsonl" in inspect_run(plan, hashes).reason


def test_a_run_that_skipped_a_station_is_repeated(copied: Job, hashes: dict[str, str]) -> None:
    change_summary(copied, n_skipped_trainings=2)
    verdict = inspect_run(copied, hashes)
    assert verdict.state is RunState.skipped_station and "2 trainings" in verdict.reason


def test_a_run_on_other_data_is_told_apart(copied: Job, hashes: dict[str, str]) -> None:
    assert inspect_run(copied, hashes | {"raw": "other"}).state is RunState.other_data


def test_what_cannot_be_used_is_kept_under_another_name(
    copied: Job, finished: Job, hashes: dict[str, str]
) -> None:
    change_summary(copied, seed=9)
    first = set_aside(copied, inspect_run(copied, hashes))
    assert first.name == "damaged_seed_0_1" and (first / "summary.json").is_file()
    assert inspect_run(copied, hashes).state is RunState.missing
    shutil.copytree(finished.folder, copied.folder)
    change_summary(copied, seed=9)
    assert set_aside(copied, inspect_run(copied, hashes)).name == "damaged_seed_0_2"
