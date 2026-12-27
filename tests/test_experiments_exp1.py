"""Experiment 1: eight conditions, and the threshold from the S0 runs (T-EXP-08)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ambagai.experiments.exp1 import scenario_condition
from ambagai.experiments.planner import PlanError
from ambagai.experiments.runner import plan_jobs, run_experiment
from ambagai.experiments.scores import final_score
from ambagai.metrics.tau_file import read_tau
from tests.small_plans import copy_dataset, small_overrides

BANDWIDTH = "timing.median_bandwidth=79.1"


def test_a_label_becomes_a_scenario() -> None:
    assert scenario_condition("S2").settings == {"availability.scenario": "S2"}
    assert scenario_condition("S4@0.3").settings == {
        "availability.scenario": "S4",
        "availability.S4_low_tier_p": 0.3,
    }


def test_eighty_runs_that_differ_only_in_the_scenario(tmp_path: Path) -> None:
    jobs = plan_jobs("exp1", tmp_path, [BANDWIDTH])
    assert len(jobs) == len({job.folder for job in jobs}) == 80
    alike = {job.config.model_copy(update={"availability": None}).model_dump_json() for job in jobs}
    assert len(alike) == 1
    assert {(job.config.selection.mechanism, job.config.fl.K) for job in jobs} == {
        ("baseline_fedavg", 10)
    }


def test_it_waits_for_the_bandwidth(tmp_path: Path) -> None:
    with pytest.raises(PlanError, match="median_bandwidth is not set"):
        plan_jobs("exp1", tmp_path, ["timing.median_bandwidth=1.0"])


def test_the_threshold_comes_from_the_s0_runs_alone(small_dataset: Path, tmp_path: Path) -> None:
    root = copy_dataset(small_dataset, tmp_path / "project")
    changed = small_overrides(
        small_dataset, BANDWIDTH, "exp.seeds=[0, 1]", "exp3.scenarios=[S0, S2, 'S4@0.3']"
    )
    conclusion, _ = run_experiment("exp1", root, changed, workers=2)
    jobs = plan_jobs("exp1", root, changed)
    scores = [final_score(job.folder) for job in jobs if job.condition.label == "S0"]
    tau = read_tau(root / "results/exp1/trial/tau.json")
    assert tau.final_val_ba == scores and len(jobs) == 6
    assert tau.tau == pytest.approx(0.9 * sum(scores) / 2)
    assert conclusion.lines[0].startswith(f"tau: {tau.tau:.4f}")
    # A trial must not give the study its threshold.
    assert not (root / "results/tau.json").exists()
