"""The parts of validation check 1: effort, comparison, rules, report text (T-EXP-04)."""

from __future__ import annotations

from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ambagai.config.loader import load_config
from ambagai.config.schema import N_CLIENTS, ResolvedConfig, ValidationConfig
from ambagai.engine.seeds import derive_streams
from ambagai.engine.simulation import Simulation, load_simulation, prepare
from ambagai.experiments.check1 import exact
from ambagai.experiments.check1.compare import Comparison, SeedCurves, compare
from ambagai.experiments.check1.effort import (
    EQUAL_PASSES,
    EQUAL_STEPS,
    Effort,
    averaged_steps_per_pass,
    plan_effort,
)
from ambagai.experiments.check1.exact import ExactCase, run_exact_case
from ambagai.experiments.check1.figure import curve_rows
from ambagai.experiments.check1.overfitting import find_overfitting, passes_to_show
from ambagai.experiments.check1.report import overfitting_text
from ambagai.experiments.check1.rules import (
    everyone_rule,
    gap_rule,
    wrong_average_rule,
)
from ambagai.models.params import distance
from ambagai.selection import aggregators, baseline
from ambagai.training.examples import Examples
from tests.small_dataset import small_config

CHECK1 = "validation_check1"


def curves(seed: int, federated: float, pooled: dict[int, float], averaged: int = 47) -> SeedCurves:
    """Both trainings of a seed with two rounds and three pooled passes, scores as given.

    Args:
        seed: the seed.
        federated: the last round's score.
        pooled: the pooled model's score after each pass.
        averaged: how many stations were averaged in the last round.
    """
    rounds = pd.DataFrame(
        {"round": [1, 2], "val_ba": [0.4, federated], "n_averaged": [N_CLIENTS, averaged]}
    )
    passes = pd.DataFrame(
        {
            "passes": list(pooled),
            "train_loss": [1.0, 0.8, 0.2],
            "train_ba": [0.7, 0.8, 0.9],
            "val_ba": list(pooled.values()),
        }
    )
    effort = Effort(2, 1, 5.0, 10, {EQUAL_PASSES: 3, EQUAL_STEPS: 1})
    return SeedCurves(seed, rounds, passes, effort)


# ------------------------------------------------------------------------------- how long to train
def test_steps_of_stations_are_averaged_by_their_records() -> None:
    """160 and 32 rows: 10 and 2 steps, 160/192 x 10 + 32/192 x 2 = 8.67."""
    assert averaged_steps_per_pass(np.array([160, 32]), 16) == pytest.approx(10 * 5 / 6 + 2 / 6)


def test_a_begun_batch_is_a_step_and_an_empty_station_takes_none() -> None:
    assert averaged_steps_per_pass(np.array([17]), 16) == 2
    assert averaged_steps_per_pass(np.array([32, 0]), 16) == 2


def test_effort_of_both_ways_worked_out_by_hand() -> None:
    """T = 150, E = 2, two stations of 160 and 160 rows.

    A round moves the average by 2 x 10 = 20 steps, 150 rounds by 3,000. The pooled model takes
    320 / 16 = 20 steps a pass: 150 passes for equal steps, 150 x 2 = 300 for equal passes.
    """
    config = ResolvedConfig.model_validate({"train": {"local_epochs": 2}, "fl": {"T": 150}})
    effort = plan_effort(config, np.array([160, 160]))
    assert effort.passes == {EQUAL_PASSES: 300, EQUAL_STEPS: 150}
    assert effort.federated_steps == 3_000


def test_equal_steps_is_never_less_than_one_pass() -> None:
    config = ResolvedConfig.model_validate({"train": {"local_epochs": 1}, "fl": {"T": 1}})
    assert plan_effort(config, np.full(47, 16)).passes[EQUAL_STEPS] == 1


# ------------------------------------------------------------------------------------- comparing
def test_the_gap_is_the_difference_of_the_means_over_seeds() -> None:
    """Seeds +0.10 and -0.06 after three passes: (0.10 - 0.06) / 2 = +0.02."""
    seeds = [
        curves(0, 0.70, {1: 0.65, 2: 0.6, 3: 0.60}),
        curves(1, 0.64, {1: 0.65, 2: 0.6, 3: 0.70}),
    ]
    assert compare(EQUAL_PASSES, seeds).gap == pytest.approx(0.02)
    assert compare(EQUAL_STEPS, seeds).gap == pytest.approx(0.02)
    assert compare(EQUAL_STEPS, seeds).scores["pooled"].tolist() == [0.65, 0.65]


def test_the_last_round_counts_and_not_the_best_one() -> None:
    """Picking the best round would choose the federated model on the validation months."""
    one = curves(0, 0.70, {1: 0.65, 2: 0.6, 3: 0.60})
    peaked = pd.DataFrame({"round": [1, 2, 3], "val_ba": [0.50, 0.80, 0.70], "n_averaged": 47})
    result = compare(EQUAL_STEPS, [replace(one, federated=peaked)])
    assert result.scores["federated"].tolist() == [0.70]


def _both(federated: float) -> dict[str, Comparison]:
    """Both comparisons: the pooled model has 0.70 for equal steps and 0.60 for equal passes."""
    seeds = [curves(0, federated, {1: 0.70, 2: 0.65, 3: 0.60})]
    return {name: compare(name, seeds) for name in (EQUAL_PASSES, EQUAL_STEPS)}


@pytest.mark.parametrize(
    ("judged", "federated", "passed"),
    [
        (EQUAL_STEPS, 0.70, True),
        (EQUAL_PASSES, 0.70, False),
        (EQUAL_STEPS, 0.60, False),  # too low is as far away as too high
    ],
)
def test_only_the_judged_comparison_counts(judged: str, federated: float, passed: bool) -> None:
    limits = ValidationConfig.model_validate({"check1_judged": judged})
    rule = gap_rule(_both(federated), limits)
    assert rule.passed is passed
    assert "equal passes" in rule.found and "equal steps" in rule.found  # both are always told
    assert rule.found.startswith(f"{_both(federated)[judged].gap:+.3f}")


def test_equal_steps_decide_unless_the_config_says_otherwise() -> None:
    """Decided by Yash on December 27, 2026."""
    assert ValidationConfig().check1_judged == EQUAL_STEPS
    assert load_config(experiment=CHECK1).validation.check1_judged == EQUAL_STEPS


def test_a_round_without_every_station_fails() -> None:
    """A station that sat out a round means K = 47 was not what ran."""
    pooled = {1: 0.7, 2: 0.7, 3: 0.7}
    assert everyone_rule([curves(0, 0.7, pooled)]).passed is True
    short = everyone_rule([curves(0, 0.7, pooled), curves(1, 0.7, pooled, averaged=46)])
    assert short.passed is False and short.found == "3 of 4 rounds"


# -------------------------------------------------------------------------------- telling about it
def test_the_pass_with_the_highest_trend_is_found_through_the_noise() -> None:
    """Scores rise to pass 6 and fall after it. A single lucky pass 15 does not count.

    Around pass 6 the five scores are 0.68, 0.70, 0.72, 0.70 and 0.68, with a mean of 0.696.
    Around pass 15 they are 0.50 four times and 0.80 once: (4 x 0.50 + 0.80) / 5 = 0.56.
    """
    scores = [0.60, 0.64, 0.66, 0.68, 0.70, 0.72, 0.70, 0.68, 0.6, *[0.5] * 11]
    scores[14] = 0.80
    pooled = pd.DataFrame(
        {
            "passes": range(1, 21),
            "train_loss": np.linspace(1, 0.1, 20),
            "train_ba": np.linspace(0.6, 0.95, 20),
            "val_ba": scores,
        }
    )
    one = replace(curves(0, 0.7, {1: 0.7, 2: 0.7, 3: 0.7}), pooled=pooled)
    found = find_overfitting([one])
    assert found.peak == 6 and found.at(6)["val_trend"] == pytest.approx(0.696)
    assert found.is_seen and "it overfits from about pass 6" in overfitting_text(found)
    assert passes_to_show(found, [7, 20]) == [1, 2, 5, 6, 7, 10, 20]


def test_overfitting_is_the_mean_over_the_seeds() -> None:
    seeds = [curves(0, 0.7, {1: 0.6, 2: 0.6, 3: 0.6}), curves(1, 0.7, {1: 0.8, 2: 0.8, 3: 0.8})]
    assert find_overfitting(seeds).curve["val_ba"].tolist() == pytest.approx([0.7, 0.7, 0.7])


def test_without_overfitting_the_report_does_not_name_it() -> None:
    """The training score rises here too, but so does the validation score."""
    found = find_overfitting([curves(0, 0.7, {1: 0.5, 2: 0.7, 3: 0.9})])
    assert not found.is_seen and "so no overfitting" in overfitting_text(found)


def test_both_sides_are_drawn_against_the_same_two_clocks() -> None:
    """A round is E passes and 5 steps, a pooled pass is one pass and 10 steps."""
    rows = curve_rows([curves(3, 0.7, {1: 0.7, 2: 0.7, 3: 0.7})])
    federated, pooled = (rows[rows["side"] == side] for side in ("federated", "pooled"))
    assert federated[["passes", "steps"]].to_numpy().tolist() == [[1, 5], [2, 10]]
    assert pooled[["passes", "steps"]].to_numpy().tolist() == [[1, 10], [2, 20], [3, 30]]
    assert set(rows["seed"]) == {3} and federated["train_ba"].isna().all()


# --------------------------------------------------------------------- the case that must be exact
def _thinned(station: int, rows: Examples) -> Examples:
    """Take rows away, so that no two neighbours are of one size and some lack a level.

    Station 0 keeps none, station 1 only its first level, and the others 1 to 16 of their 16 rows.
    """
    kept = np.arange(rows.n_rows) < 1 + station % 16
    if station < 2:
        kept = (rows.labels == rows.labels[0]) & (station == 1)
    return Examples(rows.name, tuple(part[kept] for part in rows.inputs), rows.labels[kept])


@pytest.fixture
def uneven_stations(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Let the exact case load stations of different size; the made-up ones are all equal.

    With equal stations a plain average would be right too, and the case would prove nothing.

    Returns:
        A list that holds every station's rows once the case has loaded them.
    """
    sizes: list[int] = []

    def load(config: ResolvedConfig, seed: int, root: Path) -> Simulation:
        """Load as usual, then take rows away and prepare the run again."""
        whole = load_simulation(config, seed, root)
        train = tuple(_thinned(number, rows) for number, rows in enumerate(whole.data.train))
        data = replace(whole.data, train=train)
        sizes[:] = data.n_train.tolist()
        return prepare(config, data, whole.model, derive_streams(seed))

    monkeypatch.setattr(exact, "load_simulation", load)
    return sizes


def test_one_step_per_station_gives_the_pooled_model(
    small_dataset: Path, uneven_stations: list[int]
) -> None:
    """Also with a station without rows, one with a single level and all sizes in between."""
    config = small_config(small_dataset, experiment=CHECK1)
    case, wrong = run_exact_case(config, 0, small_dataset)
    assert case.passed, case
    assert case.moved > 0.01  # the models really trained
    assert len(wrong) == 3 and not any(one.passed for one in wrong.values()), wrong
    assert uneven_stations[0] == 0 and len(set(uneven_stations)) > 10


def _equal_weights(n_train: np.ndarray, returned: list[int]) -> dict[int, float]:
    """Average the stations as if all had the same number of records."""
    return dict.fromkeys(sorted(returned), 1 / len(returned))


def _shifted_weights(n_train: np.ndarray, returned: list[int]) -> dict[int, float]:
    """Give every station the weight of its neighbour."""
    right = _RIGHT_WEIGHTS(n_train, returned)
    following = [*sorted(right)[1:], min(right)]
    return dict(zip(sorted(right), (right[station] for station in following), strict=True))


_RIGHT_WEIGHTS = aggregators.fedavg_weights


@pytest.mark.parametrize("broken", [_equal_weights, _shifted_weights])
def test_wrong_averaging_weights_fail_the_exact_case(
    small_dataset: Path,
    monkeypatch: pytest.MonkeyPatch,
    uneven_stations: list[int],
    broken: object,
) -> None:
    monkeypatch.setattr(baseline, "fedavg_weights", broken)
    config = small_config(small_dataset, experiment=CHECK1)
    case, _ = run_exact_case(config, 0, small_dataset)
    assert not case.passed, case


def test_with_equal_stations_equal_weights_are_no_mistake(small_dataset: Path) -> None:
    """The made-up stations all have 16 rows, so only two of the three mistakes are left."""
    config = small_config(small_dataset, experiment=CHECK1)
    _, wrong = run_exact_case(config, 0, small_dataset)
    assert list(wrong) == ["the largest station counts double", "the largest station is left out"]
    assert wrong_average_rule(wrong).found == "all 2 noticed"


def test_a_wrong_average_that_is_accepted_fails_the_check() -> None:
    right, wrong = ExactCase(20, 1.0, 1e-6), ExactCase(20, 1.0, 1e-2)
    assert wrong_average_rule({"a": wrong}).passed
    missed = wrong_average_rule({"a": wrong, "b": right})
    assert not missed.passed and missed.found == "accepted: b"
    assert not wrong_average_rule({}).passed  # nothing was shown


def test_nothing_that_moved_does_not_pass() -> None:
    """A training that does nothing would give two equal models."""
    assert not ExactCase(20, 0.0, 0.0).passed
    assert not ExactCase(20, float("nan"), float("nan")).passed


def test_the_exact_case_leaves_the_study_settings_alone(small_dataset: Path) -> None:
    config = small_config(small_dataset, experiment=CHECK1)
    before = config.to_yaml()
    small = exact._config_for(config)
    assert small.fl.T == exact.ROUNDS and small.train.local_epochs == 1
    assert small.train.class_weights == "none" and config.to_yaml() == before


def test_distances_of_first_models_differ_between_seeds(small_dataset: Path) -> None:
    """Pooled and federated training of a seed share their first model; other seeds do not."""
    config = small_config(small_dataset, experiment=CHECK1)
    first = [load_simulation(config, seed, small_dataset).first_params for seed in (0, 0, 1)]
    assert [distance(a, b) == 0 for a, b in pairwise(first)] == [True, False]
