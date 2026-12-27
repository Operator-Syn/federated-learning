"""The tuning grid: its size, the rule, ties, and that no test score can reach it (T-EXP-02)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from ambagai.config.loader import ConfigError, load_config
from ambagai.config.schema import ResolvedConfig
from ambagai.experiments import tuning
from ambagai.experiments.bandwidth import equal_time_bandwidth, require_bandwidth, typical_rows
from ambagai.experiments.planner import PlanError, list_jobs
from ambagai.experiments.runner import plan_jobs, run_experiment
from ambagai.experiments.tuning import (
    Scored,
    best_of_each_model,
    check_same_validation_rows,
    close_to_first,
    grid_conditions,
    ranking_table,
)
from ambagai.logging.events import EVENT_DATA
from tests.small_plans import copy_dataset, small_grid, small_overrides


# ----------------------------------------------------------------------------------------- the grid
def test_the_grid_has_every_combination_of_table_3_3_once() -> None:
    conditions = grid_conditions(load_config("tuning").exp.tuning_grid)
    labels = [one.label for one in conditions]
    assert len(labels) == len(set(labels)) == 108
    assert sum(label.startswith("lstm") for label in labels) == 54
    assert "mlp 128/64, window 6, E 5, lr 0.001" in labels
    assert "lstm 32, window 3, E 2, lr 0.01" in labels


def test_every_run_is_the_baseline_under_full_availability(tmp_path: Path) -> None:
    jobs = plan_jobs("tuning", tmp_path, [])
    assert len(jobs) == 324 and {job.seed for job in jobs} == {0, 1, 2}
    assert {job.config.selection.mechanism for job in jobs} == {"baseline_fedavg"}
    assert {job.config.availability.scenario for job in jobs} == {"S0"}
    assert len({job.folder for job in jobs}) == 324


# -------------------------------------------------------------------------------- the rule and ties
def scored(
    model: str, hidden: object, mean: float, parameters: int, epochs: int = 2, window: int = 3
) -> Scored:
    """Make a combination that scored ``mean`` with three seeds."""
    condition = tuning._condition(model, hidden, window, epochs, 0.01)
    jobs = list_jobs("tuning", [condition], [0, 1, 2], Path("nowhere"), [])
    return Scored(condition, jobs, [mean - 0.01, mean, mean + 0.01], mean, parameters)


def ranked(*those: Scored) -> list[Scored]:
    """Sort combinations as the module does."""
    return sorted(those, key=Scored.rank_key)


def test_the_highest_mean_wins_whatever_the_size() -> None:
    small, large = scored("lstm", 16, 0.70, 2000), scored("mlp", [128, 64], 0.71, 20000)
    assert ranked(small, large)[0] is large
    assert best_of_each_model([large, small]) == {"mlp": large, "lstm": small}


def test_close_means_are_named_as_not_told_apart() -> None:
    best, close, far = (scored("mlp", [32, 16], mean, 3000) for mean in (0.74, 0.72, 0.70))
    assert close_to_first([best, close, far]) == [close]
    assert list(ranking_table([best, close, far])["behind_first"]) == pytest.approx([0, 0.02, 0.04])


def test_a_tie_goes_to_the_smaller_model_then_to_less_training() -> None:
    large = scored("mlp", [64, 32], 0.7, 7000, epochs=1)
    more = scored("mlp", [32, 16], 0.7, 3000, epochs=5)
    less = scored("mlp", [32, 16], 0.7, 3000, epochs=1, window=6)
    shorter = scored("mlp", [32, 16], 0.7, 3000, epochs=1, window=3)
    assert ranked(large, more, less, shorter) == [shorter, less, more, large]


def test_scores_that_differ_only_in_the_last_bits_are_a_tie() -> None:
    larger = Scored(scored("mlp", [64, 32], 0, 1).condition, [], [0.1 + 0.2, 0.6], 0, 7000)
    smaller = Scored(scored("mlp", [32, 16], 0, 1).condition, [], [0.3, 0.6], 0, 3000)
    assert larger.mean > smaller.mean and ranked(larger, smaller)[0] is smaller


# ------------------------------------------------------------------------------------ the same rows
def test_other_validation_rows_stop_the_comparison(small_dataset: Path, tmp_path: Path) -> None:
    other = copy_dataset(small_dataset, tmp_path / "other")
    check_same_validation_rows([small_dataset, other])
    path = other / "data/processed/clients/pooled_val.parquet"
    rows = pd.read_parquet(path)
    rows.iloc[::-1].to_parquet(path)
    check_same_validation_rows([small_dataset, other])
    rows.iloc[1:].to_parquet(path)
    with pytest.raises(PlanError, match="different validation rows"):
        check_same_validation_rows([small_dataset, other])


# ------------------------------------------------------------------------------------ the bandwidth
@pytest.mark.parametrize(
    ("parameters", "epochs", "expected"),
    [(7555, 2, 79.1), (6259, 2, 65.5), (7555, 1, 158.0), (7555, 5, 31.6)],
)
def test_training_and_upload_take_equal_time(parameters: int, epochs: int, expected: float) -> None:
    bandwidth = equal_time_bandwidth(parameters * 4, 191, epochs, 1.0)
    assert bandwidth == expected
    assert parameters * 4 / bandwidth == pytest.approx(191 * epochs, rel=0.01)


def test_a_typical_station_is_the_middle_one() -> None:
    assert typical_rows({"a": 18, "b": 191, "c": 231}) == 191


def test_nothing_runs_with_the_placeholder_bandwidth() -> None:
    unset = load_config(overrides=["timing.median_bandwidth=1.0"])
    with pytest.raises(PlanError, match="tuning --freeze"):
        require_bandwidth(unset)
    require_bandwidth(load_config(overrides=["timing.median_bandwidth=79.1"]))


# ------------------------------------------------------------------------------------- a whole plan
@pytest.fixture(scope="module")
def tuned(
    small_dataset: Path, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, list[str], list[str]]:
    """Run a small grid with both models once.

    Returns:
        The project root, the ``--set`` values and the lines of the conclusion.
    """
    root = copy_dataset(small_dataset, tmp_path_factory.mktemp("tuned") / "project")
    grid = small_grid(lr="[0.1]", lstm_hidden="[4]")
    overrides = small_overrides(small_dataset, grid, "exp.tuning_seeds=[0, 1]")
    conclusion, _ = run_experiment("tuning", root, overrides, workers=2)
    return root, overrides, conclusion.lines


def test_the_table_shows_the_scores_and_their_spread(
    tuned: tuple[Path, list[str], list[str]],
) -> None:
    root, _, lines = tuned
    table = pd.read_csv(root / "results/tuning/trial/tables/T-tune.csv", comment="#")
    assert list(table["rank"]) == [1, 2] and set(table["model"]) == {"mlp", "lstm"}
    assert table["val_ba_mean"].is_monotonic_decreasing
    seeds = table[["seed_0", "seed_1"]]
    assert table["val_ba_mean"].to_numpy() == pytest.approx(seeds.mean(axis=1), abs=1e-3)
    assert table["val_ba_sd"].to_numpy() == pytest.approx(seeds.std(axis=1), abs=1e-3)
    assert not [name for name in table.columns if "test" in name]
    assert lines[0].startswith("chosen: ") and "timing.median_bandwidth" in lines[-1]


def test_a_changed_test_score_changes_nothing(tuned: tuple[Path, list[str], list[str]]) -> None:
    root, overrides, lines = tuned
    table = root / "results/tuning/trial/tables/T-tune.csv"
    before = pd.read_csv(table, comment="#")
    for path in (root / "runs/tuning").glob("*/seed_*/summary.json"):
        summary = json.loads(path.read_text())
        # The better a run was on the validation months, the worse it now is on the test months.
        changed = {key: 0.0 for key in summary if "test_ba" in key}
        assert changed
        path.write_text(json.dumps(summary | changed))
    again, _ = run_experiment("tuning", root, overrides, workers=2)
    assert again.lines == lines
    pd.testing.assert_frame_equal(pd.read_csv(table, comment="#"), before)


def test_the_last_round_decides_and_not_the_last_ten() -> None:
    condition = scored("mlp", [32, 16], 0.7, 3000)
    late = Scored(condition.condition, condition.jobs, [0.69], late_mean=0.75, parameters=3000)
    last = Scored(condition.condition, condition.jobs, [0.70], late_mean=0.60, parameters=3000)
    assert ranked(late, last)[0] is last


def test_the_log_names_what_is_not_told_apart(caplog: pytest.LogCaptureFixture) -> None:
    best, close, far = (scored("mlp", [32, 16], mean, 3000) for mean in (0.74, 0.72, 0.70))
    with caplog.at_level("INFO", logger="ambagai"):
        tuning._log_choice([best, close, far])
    chosen = getattr(caplog.records[-1], EVENT_DATA)
    assert chosen["not_told_apart"] == [close.condition.label]


def test_a_table_without_combinations_is_empty() -> None:
    assert ranking_table([]).empty


def test_the_same_combination_twice_is_refused(tmp_path: Path) -> None:
    with pytest.raises((PlanError, ConfigError), match="twice|same"):
        plan_jobs("tuning", tmp_path, [small_grid(lr="[0.1, 0.1]")])


def test_the_tuning_config_does_not_move_with_the_chosen_settings() -> None:
    start, now = ResolvedConfig(), load_config("tuning")
    for section in ("model", "train", "features", "timing", "fl"):
        assert getattr(now, section) == getattr(start, section), section
