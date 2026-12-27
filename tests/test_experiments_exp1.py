"""Experiment 1: eight conditions, and the threshold from the S0 runs (T-EXP-08)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from ambagai.config.loader import load_config
from ambagai.experiments.catalog import Results
from ambagai.experiments.exp1 import Experiment1, scenario_condition
from ambagai.experiments.planner import PlanError
from ambagai.experiments.runner import plan_jobs, run_experiment
from ambagai.experiments.scores import final_score
from ambagai.logging.read_events import read_events
from ambagai.metrics.tau_file import TauFileError, read_tau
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


@pytest.fixture(scope="module")
def played(small_dataset: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[str]]:
    """Run a small Experiment 1 once.

    Returns:
        The project root and the ``--set`` values.
    """
    root = copy_dataset(small_dataset, tmp_path_factory.mktemp("exp1") / "project")
    changed = small_overrides(
        small_dataset, BANDWIDTH, "exp.seeds=[0, 1]", "exp3.scenarios=[S0, S2, 'S4@0.3']"
    )
    run_experiment("exp1", root, changed, workers=2)
    return root, changed


def test_a_trial_gives_no_tau_and_says_so(played: tuple[Path, list[str]]) -> None:
    root, _ = played
    assert not list((root / "results").rglob("tau.json"))
    [log] = (root / "runs/exp1/logs").iterdir()
    [skipped] = [e for e in read_events(log / "events.jsonl") if e["event"] == "tau_skipped"]
    assert any(why.startswith("exp.seeds is [0, 1],") for why in skipped["data"]["why_trial"])


def test_the_threshold_comes_from_the_s0_runs_alone(played: tuple[Path, list[str]]) -> None:
    root, changed = played
    jobs = plan_jobs("exp1", root, changed)
    # The same runs as if nothing had been changed by hand.
    results = Results(jobs[0].config, jobs, [root] * len(jobs), root / "results/exp1")
    conclusion = Experiment1().conclude(results)
    # A longer plan than the one the runs were made with waits for its other seeds.
    longer = replace(results, config=load_config("exp1", overrides=["exp.seeds=[0, 1, 2]"]))
    with pytest.raises(TauFileError, match=r"seeds \[2\] are missing"):
        Experiment1().conclude(longer)
    scores = [final_score(job.folder) for job in jobs if job.condition.label == "S0"]
    tau = read_tau(root / "results/tau.json")
    assert tau.final_val_ba == scores and len(jobs) == 6
    assert tau.tau == pytest.approx(0.9 * sum(scores) / 2)
    assert conclusion.lines[0].startswith(f"tau: {tau.tau:.4f}")
