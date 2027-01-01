"""The list of runs of an experiment (T-EXP-01)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ambagai.config.loader import ConfigError, load_config
from ambagai.experiments.planner import (
    Condition,
    PlanError,
    as_overrides,
    experiment_folder,
    list_jobs,
)
from ambagai.experiments.runner import plan_jobs

ROOT = Path(__file__).parents[1]
TWO = [Condition("slow", {"train.lr": 0.001}), Condition("fast", {"train.lr": 0.1})]


def test_settings_survive_the_way_through_text() -> None:
    settings = {
        "model.mlp.hidden": [64, 32],
        "train.lr": 0.001,
        "availability.S4_low_tier_p": None,
        "timing.timeout_reachable": True,
        "availability.scenario": "S2",
    }
    config = load_config(overrides=as_overrides(settings))
    assert config.model.mlp.hidden == [64, 32] and config.train.lr == 0.001
    assert config.availability.S4_low_tier_p is None and config.timing.timeout_reachable is True


def test_every_condition_gets_every_seed_and_the_seeds_go_first(tmp_path: Path) -> None:
    jobs = list_jobs("tuning", TWO, [0, 1], tmp_path)
    assert [job.name for job in jobs] == [
        "slow, seed 0", "fast, seed 0", "slow, seed 1", "fast, seed 1",
    ]  # fmt: skip


@pytest.mark.parametrize("name", ["exp1", "exp2"])
def test_a_run_has_one_folder_whichever_list_of_seeds_it_was_started_from(
    name: str, tmp_path: Path
) -> None:
    """Seeds 0, 1 and 2 are also the tuning's. The full set finds these runs and repeats none."""
    few = plan_jobs(name, tmp_path, ["exp.seeds=[0, 1, 2]"])
    full = plan_jobs(name, tmp_path, [])
    assert {job.folder for job in few} == {job.folder for job in full if job.seed < 3}
    assert len(few) * 10 == len(full) * 3


def test_every_finished_tuning_run_keeps_its_id() -> None:
    """All 324, against the list that was written when they were made."""
    listed = json.loads((ROOT / "results/tuning/tables/T-tune.meta.json").read_text())["runs"]
    planned = plan_jobs("tuning", ROOT, [])
    assert {(job.config.config_hash(), job.seed) for job in planned} == {
        (run["config_hash"], run["seed"]) for run in listed
    }
    assert len(planned) == len(listed) == 324


def test_a_job_knows_its_folder_and_no_two_share_one(tmp_path: Path) -> None:
    jobs = list_jobs("tuning", TWO, [0, 1], tmp_path)
    assert len({job.folder for job in jobs}) == 4
    first = jobs[0]
    assert first.folder == tmp_path / "runs/tuning" / first.config.condition_id() / "seed_0"
    assert first.folder.is_relative_to(experiment_folder(first.config, "tuning", tmp_path))
    assert not list(tmp_path.iterdir()), "listing runs creates nothing"


def test_a_condition_goes_over_the_users_settings_and_derived_values_follow(tmp_path: Path) -> None:
    conditions = [Condition("long", {"fl.T": 200})]
    (job,) = list_jobs("pilot", conditions, [0], tmp_path, ["fl.T=7", "engine.name=native"])
    assert job.config.fl.T == 200 and job.config.engine.name == "native"
    assert job.config.selection.f3ast.beta == pytest.approx(1 / 200)


def test_conditions_with_equal_settings_are_refused(tmp_path: Path) -> None:
    same = [Condition("one", {"train.lr": 0.1}), Condition("two", {"train.lr": 0.10})]
    with pytest.raises(PlanError, match="one; two"):
        list_jobs("tuning", same, [0], tmp_path)


def test_a_wrong_setting_stops_the_plan(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"fl\.K"):
        list_jobs("tuning", [Condition("bad", {"fl.K": 48})], [0], tmp_path)
