"""The T pilot: when a curve still rises, and what follows (T-EXP-03)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ambagai.config.schema import PilotRule
from ambagai.experiments import pilot
from ambagai.experiments.pilot import Rise, end_means, measure_rise
from ambagai.experiments.planner import Condition, Job, PlanError, list_jobs
from ambagai.experiments.runner import plan_jobs, run_experiment
from tests.small_plans import copy_dataset, small_overrides

RULE = PilotRule()


def small_rule(min_rise: float, rounds: str = "[3, 4]") -> str:
    """Return a rule for very short runs: the last round against the one before it."""
    return (
        f"exp.pilot_rule={{averaged_rounds: 1, rounds_apart: 1, min_rise: {min_rise}, "
        f"rounds_to_try: {rounds}}}"
    )


def test_the_rule_compares_rounds_141_to_150_with_126_to_135() -> None:
    rounds = np.arange(1.0, 151.0)
    assert end_means(rounds, RULE) == (np.mean(range(126, 136)), np.mean(range(141, 151)))


def test_with_more_rounds_the_two_stretches_move_to_the_end() -> None:
    rounds = np.arange(1.0, 201.0)
    assert end_means(rounds, RULE) == (np.mean(range(176, 186)), np.mean(range(191, 201)))


def test_a_curve_that_stops_rising_after_round_150_is_flat_at_200(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    curve = np.r_[np.linspace(0.5, 0.7, 150), np.full(50, 0.7)]
    for rounds, rising in ((150, True), (200, False)):
        monkeypatch.setattr(pilot, "score_curve", lambda folder, end=rounds: curve[:end])
        assert measure_rise(fake_jobs([0, 1]), RULE).still_rising is rising


@pytest.mark.parametrize(
    ("slope", "rising"), [(0.0, False), (0.0003, False), (0.0004, True), (-0.001, False)]
)
def test_only_a_clear_rise_counts(
    slope: float, rising: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A straight line rises by 15 rounds x slope between the two stretches.
    monkeypatch.setattr(pilot, "score_curve", lambda folder: 0.6 + slope * np.arange(150))
    measured = measure_rise(fake_jobs([0, 1]), RULE)
    assert measured.rise == pytest.approx(15 * slope) and measured.still_rising is rising


def test_the_curve_is_averaged_over_the_seeds(monkeypatch: pytest.MonkeyPatch) -> None:
    slope = {"seed_0": 0.002, "seed_1": -0.002}
    monkeypatch.setattr(
        pilot, "score_curve", lambda folder: 0.6 + slope[folder.name] * np.arange(150)
    )
    measured = measure_rise(fake_jobs([0, 1]), RULE)
    assert not measured.still_rising
    assert measured.by_seed == pytest.approx({0: 0.03, 1: -0.03})


def fake_jobs(seeds: list[int]) -> list[Job]:
    """List runs that exist only on paper."""
    return list_jobs("pilot", [Condition("T 150", {"fl.T": 150})], seeds, Path("nowhere"), [])


def test_the_pilot_waits_for_the_bandwidth(tmp_path: Path) -> None:
    with pytest.raises(PlanError, match="median_bandwidth is not set"):
        plan_jobs("pilot", tmp_path, ["timing.median_bandwidth=1.0"])
    jobs = plan_jobs("pilot", tmp_path, ["timing.median_bandwidth=79.1"])
    assert len(jobs) == 10 and {job.config.fl.T for job in jobs} == {150}


def test_a_rise_of_exactly_the_limit_is_none() -> None:
    assert not Rise(150, 0.5, 0.505, {}, 0.005).still_rising
    assert Rise(150, 0.5, 0.50501, {}, 0.005).still_rising


def test_no_t_is_chosen_while_the_score_still_rises() -> None:
    conclusion = pilot._conclusion([Rise(300, 0.7, 0.71, {0: 0.01}, 0.005)], 10, [])
    assert not conclusion.freeze and "no T is chosen" in conclusion.lines[-1]


def test_the_pilot_goes_on_until_the_score_stops_rising(
    small_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = copy_dataset(small_dataset, tmp_path / "project")
    changed = small_overrides(
        small_dataset, "timing.median_bandwidth=79.1", "exp.seeds=[0, 1]", small_rule(0.005)
    )
    # The real runs with a made-up curve: it rises at T = 3 and is flat at T = 4.
    curves = {3: np.array([0.5, 0.6, 0.7]), 4: np.array([0.5, 0.6, 0.7, 0.7])}
    real = pilot.score_curve
    monkeypatch.setattr(pilot, "score_curve", lambda folder: curves[len(real(folder))])
    conclusion, _ = run_experiment("pilot", root, changed, workers=2)
    assert conclusion.freeze == {"fl.T": 4}
    table = pd.read_csv(root / "results/pilot/trial/tables/T-pilot.csv", comment="#")
    assert list(table["T"]) == [3, 4] and list(table["still_rising"]) == [True, False]
    assert list(table["seeds_that_rise"]) == [2, 0]
