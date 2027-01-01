"""Experiment 3: what is compared, where it comes from, and which runs follow (T-EXP-10)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ambagai.config.loader import ConfigError, load_config
from ambagai.config.schema import settings_hash
from ambagai.experiments.adapted_setup import AdaptedSetup, choice_for, setup_of
from ambagai.experiments.exp2.choice_file import CHOICE_FILE
from ambagai.experiments.exp2.grid import Cell
from ambagai.experiments.planner import Job, PlanError
from ambagai.experiments.runner import plan_jobs, run_experiment, why_trial
from ambagai.logging.read_events import read_events
from tests.exp2_outcomes import write_full_choice
from tests.small_plans import copy_dataset, small_overrides

METHODS = ("f3ast", "rbcs_f", "e3cs")


def by_hand(mechanism: str = "rbcs_f", k: int = 10, rho: float = 0.1) -> list[str]:
    """The ``--set`` values that give all three parts by hand."""
    parts = {"mechanism": mechanism, "K": k, "rho": rho}
    return [f"exp3.adapted.{part}={value}" for part, value in parts.items()]


def choose(
    root: Path,
    mechanism: str = "f3ast",
    k: int = 10,
    rho: float = 0.1,
    *,
    lowest: float = 0.2,
    why_trial: tuple[str, ...] = (),
) -> Path:
    """Write the choice of a full Experiment 2 that this configuration won."""
    path, winner = root / "results" / CHOICE_FILE, Cell(mechanism, k, rho)
    return write_full_choice(path, {winner: 0.75}, lowest, why_trial=why_trial)


def found(root: Path, *overrides: str) -> AdaptedSetup:
    """The setup that these settings lead to."""
    config = load_config("exp3", overrides=overrides)
    filled = [f"{key}={value}" for key, value in choice_for(config, root).items()]
    complete = load_config("exp3", overrides=[*overrides, *filled])
    return setup_of(config.exp3.adapted, complete.exp3.adapted)


# ----------------------------------------------------------------------- where the setup comes from
def test_the_choice_of_experiment_2_is_used(tmp_path: Path) -> None:
    choose(tmp_path, "e3cs", 15, 0.05)
    setup = found(tmp_path)
    assert (setup.mechanism, setup.K, setup.rho, setup.by_hand) == ("e3cs", 15, 0.05, ())
    assert setup.origin == "mechanism, K, rho chosen by Experiment 2"


def test_a_value_given_by_hand_wins_over_the_choice(tmp_path: Path) -> None:
    choose(tmp_path, "e3cs", 15, 0.05)
    setup = found(tmp_path, "exp3.adapted.mechanism=rbcs_f", "exp3.adapted.rho=0")
    assert (setup.mechanism, setup.K, setup.rho) == ("rbcs_f", 15, 0.0)
    assert setup.origin == "mechanism, rho given by hand; K chosen by Experiment 2"


def test_by_hand_needs_no_experiment_2(tmp_path: Path) -> None:
    assert found(tmp_path, *by_hand("f3ast", 5, 0.1)).name == "f3ast_K5_rho0.1"


def test_with_neither_it_stops_and_names_both_ways(tmp_path: Path) -> None:
    given = "exp3.adapted.mechanism=f3ast"
    with pytest.raises(PlanError, match=r"exp exp2.*--set exp3\.adapted\.K=10") as stopped:
        found(tmp_path, given)
    assert "exp3.adapted.mechanism" not in str(stopped.value)


def test_a_choice_without_a_winner_is_not_taken(tmp_path: Path) -> None:
    choose(tmp_path, lowest=0.01)
    with pytest.raises(PlanError, match=r"has no winner.*give what is missing by hand"):
        found(tmp_path)


def test_the_choice_of_a_trial_is_not_taken(tmp_path: Path) -> None:
    choose(tmp_path, "e3cs", 15, 0.05, why_trial=("two seeds",))
    with pytest.raises(PlanError, match=r"only a trial \(two seeds\)"):
        found(tmp_path)


def test_a_trial_that_lost_its_mark_is_not_taken(tmp_path: Path) -> None:
    """Two seeds of the full grid, with the mark removed by hand: the seeds still tell."""
    path = choose(tmp_path, "e3cs", 15, 0.05, why_trial=("two seeds",))
    data = json.loads(path.read_text())
    records = [data["chosen"], *data["configurations"], *data["best_of_each_mechanism"].values()]
    for record in records:
        for name in ("seeds", "val_ba", "lowest_u", "floor_slot_share"):
            record[name] = record[name][:2]
        record["mean_val_ba"] = float(np.mean(record["val_ba"]))
    path.write_text(json.dumps(data | {"trial": False, "why_trial": []}))
    with pytest.raises(PlanError, match="do not have the 10 planned seeds.*give what is missing"):
        found(tmp_path)


def test_a_choice_changed_by_hand_is_not_taken(tmp_path: Path) -> None:
    """Experiment 2's reader applies its rule again. The message has no path of this computer."""
    path = choose(tmp_path, "e3cs", 15, 0.05)
    path.write_text(path.read_text().replace('"fl.K": 15', '"fl.K": 10'))
    with pytest.raises(PlanError, match=r"2\. results/exp2_choice\.json was changed by hand"):
        found(tmp_path)


def test_a_damaged_choice_file_stops_it(tmp_path: Path) -> None:
    choose(tmp_path).write_text('{"mechanism": "f3')
    with pytest.raises(PlanError, match="is not a choice of Experiment 2"):
        found(tmp_path)


def test_the_winners_runs_under_s2_have_the_ids_of_experiment_2(tmp_path: Path) -> None:
    """The same settings make the same run, so both experiments speak of one configuration."""
    planned = plan_jobs("exp2", tmp_path, ["exp.seeds=[0]"])
    hashes = {job.config.config_hash() for job in planned}
    for mechanism, k, rho in (("f3ast", 5, 0.1), ("rbcs_f", 10, 0.05), ("e3cs", 15, 0.0)):
        choose(tmp_path, mechanism, k, rho)
        few = ["exp3.scenarios=[S2]", "exp.seeds=[0]"]
        _, [adapted] = split(plan_jobs("exp3", tmp_path, few))
        assert adapted.config.config_hash() in hashes


# The usual name of each part, with the value that the config has anyway and with another one.
USUAL = [
    ("mechanism", "selection.mechanism", "f3ast"),
    ("mechanism", "selection.mechanism", "rbcs_f"),
    ("K", "fl.K", 10),
    ("K", "fl.K", 5),
    ("rho", "selection.floor.rho", 0.1),
    ("rho", "selection.floor.rho", 0.0),
]


@pytest.mark.parametrize(("part", "key", "value"), USUAL)
def test_a_part_given_under_its_usual_name_wins(
    tmp_path: Path, part: str, key: str, value: object
) -> None:
    """Also when it equals the default: Experiment 2 chose something else here."""
    choose(tmp_path, "e3cs", 15, 0.05)
    chosen = {"mechanism": "e3cs", "K": 15, "rho": 0.05}
    jobs = plan_jobs("exp3", tmp_path, [f"{key}={value}"])
    wanted = chosen | {part: value}
    _, adapted = split(jobs)
    assert len(adapted) == 80
    for job in adapted:
        found = job.config
        assert found.selection.mechanism == wanted["mechanism"]
        assert (found.fl.K, found.selection.floor.rho) == (wanted["K"], wanted["rho"])
    assert {job.config.fl.K for job in jobs} == {wanted["K"]}
    # One reason, as under the other name, and none for the settings that follow from K.
    assert why_trial("exp3", [f"{key}={value}"]) == [
        f"exp3.adapted.{part} = {value} was given by hand"
    ]


def test_all_three_under_their_usual_names_need_no_experiment_2(tmp_path: Path) -> None:
    usual = ["selection.mechanism=f3ast", "fl.K=10", "selection.floor.rho=0.10"]
    _, adapted = split(plan_jobs("exp3", tmp_path, usual))
    assert {job.condition.settings["fl.K"] for job in adapted} == {10}
    assert {job.config.selection.mechanism for job in adapted} == {"f3ast"}


def test_two_values_for_one_part_stop_it(tmp_path: Path) -> None:
    with pytest.raises(PlanError, match=r"fl\.K = 5 and exp3\.adapted\.K = 10 are two values"):
        plan_jobs("exp3", tmp_path, [*by_hand(), "fl.K=5"])
    # The same value twice is no question.
    assert plan_jobs("exp3", tmp_path, [*by_hand(), "fl.K=10"])


def test_the_usual_names_mean_nothing_else_in_experiment_1(tmp_path: Path) -> None:
    jobs = plan_jobs("exp1", tmp_path, ["fl.K=5"])
    assert {job.config.exp3.adapted.K for job in jobs} == {None}


def test_the_baseline_is_not_compared_with_itself() -> None:
    with pytest.raises(ConfigError, match="what the baseline is compared with"):
        load_config("exp3", overrides=["exp3.adapted.mechanism=baseline_fedavg"])


def test_only_the_choice_of_experiment_2_is_no_trial() -> None:
    assert why_trial("exp3", []) == []
    assert why_trial("exp3", ["exp3.adapted.K=10"]) == ["exp3.adapted.K = 10 was given by hand"]
    assert why_trial("exp1", ["exp3.adapted.K=10"]) == []


def test_the_rule_on_the_seeds_and_the_mark_for_a_hand_given_value_both_hold() -> None:
    """More seeds than planned make a trial, and so does each value given by hand."""
    planned, more = list(range(10)), list(range(11))
    assert why_trial("exp3", [f"exp.seeds={planned[::-1]}"]) == []
    seeds, by_choice = why_trial("exp3", [f"exp.seeds={more}", "exp3.adapted.rho=0.1"])
    assert seeds.startswith("exp.seeds is ")
    assert by_choice == "exp3.adapted.rho = 0.1 was given by hand"


# ------------------------------------------------------------------------------------ the runs
def split(jobs: list[Job]) -> tuple[list[Job], list[Job]]:
    """The baseline's runs and the adapted mechanism's, in the same order."""
    baseline = [job for job in jobs if job.config.selection.mechanism == "baseline_fedavg"]
    return baseline, [job for job in jobs if job not in baseline]


@pytest.mark.parametrize("mechanism", METHODS)
@pytest.mark.parametrize("k", [5, 15])
def test_both_sides_differ_only_in_the_selection(tmp_path: Path, mechanism: str, k: int) -> None:
    baseline, adapted = split(plan_jobs("exp3", tmp_path, by_hand(mechanism, k, 0.05)))
    assert len(baseline) == len(adapted) == 80
    for one, other in zip(baseline, adapted, strict=True):
        assert one.seed == other.seed and one.config.fl.K == other.config.fl.K == k
        assert other.config.selection.mechanism == mechanism
        assert other.config.selection.floor.rho == 0.05
        without = {"selection": None}
        assert one.config.model_copy(update=without) == other.config.model_copy(update=without)


def test_scenarios_and_seeds_are_settings_too(tmp_path: Path) -> None:
    few = ["exp3.scenarios=[S3, 'S4@0.1']", "exp.seeds=[4, 7, 12]"]
    jobs = plan_jobs("exp3", tmp_path, [*by_hand(), *few])
    assert len(jobs) == 2 * 2 * 3
    assert {job.condition.label for job in jobs} == {
        "S3, baseline", "S3, rbcs_f", "S4@0.1, baseline", "S4@0.1, rbcs_f",
    }  # fmt: skip
    # The full set later finds these runs under the same names.
    full = plan_jobs("exp3", tmp_path, by_hand())
    assert {job.folder.parent for job in jobs} < {job.folder.parent for job in full}


def test_a_run_from_before_the_new_settings_keeps_its_id() -> None:
    """Its list of scenarios counts as it stands, because its id was made from it."""
    settings = load_config("exp1").to_dict()
    usual = settings_hash(settings)
    del settings["exp3"]["adapted"]
    assert settings_hash(settings) == usual
    settings["exp3"]["scenarios"] = ["S0"]
    assert settings_hash(settings) != usual


# --------------------------------------------------------------- the baseline runs of Experiment 1
def finish(jobs: list[Job]) -> None:
    """Leave a folder under the final name of every run."""
    for job in jobs:
        job.folder.mkdir(parents=True)


@pytest.mark.parametrize(
    ("overrides", "again"),
    [
        (by_hand(k=10), 80),
        # 80 more runs of the baseline, because Experiment 1 selected 10 stations and not 5.
        (by_hand(k=5), 0),
        ([*by_hand(k=10), "train.lr=0.1"], 0),
        ([*by_hand(k=10), "exp3.scenarios=[S1]", "exp.seeds=[0, 11]"], 1),
    ],
)
def test_experiment_1_counts_only_with_the_same_settings(
    tmp_path: Path, overrides: list[str], again: int
) -> None:
    finish(plan_jobs("exp1", tmp_path, []))
    baseline, adapted = split(plan_jobs("exp3", tmp_path, overrides))
    assert sum(job.folder.is_relative_to(tmp_path / "runs/exp1") for job in baseline) == again
    assert sum(job.folder.is_dir() for job in baseline) == again
    assert all(job.folder.is_relative_to(tmp_path / "runs/exp3") for job in adapted)


def test_another_k_of_experiment_1_does_not_count(tmp_path: Path) -> None:
    """A trial of Experiment 1 with K = 5 is not the experiment whose runs may be used again."""
    finish(plan_jobs("exp1", tmp_path, ["fl.K=5"]))
    baseline, _ = split(plan_jobs("exp3", tmp_path, by_hand(k=5)))
    assert not any(job.folder.is_dir() for job in baseline)


# ------------------------------------------------------------------------------ small real runs
@pytest.fixture
def small(small_dataset: Path, tmp_path: Path) -> tuple[Path, list[str]]:
    """A project with made-up data, and settings for one quick scenario and seed."""
    root = copy_dataset(small_dataset, tmp_path / "project")
    quick = ["timing.median_bandwidth=79.1", "exp.seeds=[0]", "exp3.scenarios=[S2]"]
    return root, small_overrides(small_dataset, *quick)


def test_experiment_1_is_used_again_and_the_rest_runs(small: tuple[Path, list[str]]) -> None:
    root, quick = small
    run_experiment("exp1", root, quick, workers=1)
    [before] = (root / "runs/exp1").glob("*/seed_0/summary.json")
    text = before.read_bytes()
    conclusion, log = run_experiment("exp3", root, [*quick, *by_hand("e3cs")], workers=1)
    assert conclusion.lines == ["2 runs are finished, 1 of them from Experiment 1"]
    assert before.read_bytes() == text
    [own] = (root / "runs/exp3").glob("*/seed_0")
    assert own.parent.name.startswith("e3cs_S2_K10_rho0.1_")
    [setup] = [e for e in read_events(log / "events.jsonl") if e["event"] == "adapted_setup"]
    assert setup["data"]["by_hand"] == ["mechanism", "K", "rho"]


@pytest.mark.parametrize("mechanism", METHODS)
def test_every_method_runs(small: tuple[Path, list[str]], mechanism: str) -> None:
    root, quick = small
    choose(root, mechanism, 5, 0.05)
    run_experiment("exp3", root, quick, workers=2)
    names = {path.parent.name.rsplit("_", 1)[0] for path in (root / "runs/exp3").glob("*/seed_0")}
    assert names == {"baseline_fedavg_S2_K5", f"{mechanism}_S2_K5_rho0.05"}


def test_a_real_run_takes_the_usual_names_too(small: tuple[Path, list[str]]) -> None:
    """Not only the dry run: all three equal the defaults, and Experiment 2 chose otherwise."""
    root, quick = small
    choose(root, "e3cs", 15, 0.05)
    usual = ["selection.mechanism=f3ast", "fl.K=10", "selection.floor.rho=0.1"]
    _, log = run_experiment("exp3", root, [*quick, *usual], workers=2)
    names = {path.parent.name.rsplit("_", 1)[0] for path in (root / "runs/exp3").glob("*/seed_0")}
    assert names == {"baseline_fedavg_S2_K10", "f3ast_S2_K10_rho0.1"}
    [setup] = [e for e in read_events(log / "events.jsonl") if e["event"] == "adapted_setup"]
    assert setup["data"]["by_hand"] == ["mechanism", "K", "rho"]


def test_a_floor_that_k_cannot_keep_is_a_warning(small: tuple[Path, list[str]]) -> None:
    """5 of 47 stations a round are a share of 0.106 each, less than 0.2."""
    root, quick = small
    _, log = run_experiment("exp3", root, [*quick, *by_hand("f3ast", 5, 0.2)], workers=2)
    [setup] = [e for e in read_events(log / "events.jsonl") if e["event"] == "adapted_setup"]
    assert setup["level"] == "WARNING" and setup["data"]["floor_too_high"]
