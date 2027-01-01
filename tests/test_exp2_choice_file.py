"""``exp2_choice.json``: what Experiment 3 reads, and which files it must not trust."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ambagai.config.loader import load_config
from ambagai.experiments.exp2.choice import follow_edge
from ambagai.experiments.exp2.choice_file import (
    ChoiceFileError,
    make_choice,
    read_choice,
    write_choice,
)
from ambagai.experiments.exp2.grid import Cell
from ambagai.experiments.exp2.outcome import Outcome
from ambagai.experiments.planner import as_overrides
from tests.exp2_outcomes import outcome, write_full_choice

RULE = load_config("exp2").exp2
WINNER = Cell("rbcs_f", 10, 0.05)
SCORES = {WINNER: 0.74, Cell("f3ast", 10, 0.10): 0.71}


def stored(path: Path, lowest: float = 0.12) -> Path:
    """Write the choice of the full experiment, won by RBCS-F (0.74) before F3AST (0.71)."""
    return write_full_choice(path, SCORES, lowest)


def trial(path: Path, *runs: Outcome) -> Path:
    """Write the choice of a trial with two configurations and two seeds."""
    runs = runs or (outcome("f3ast", 10, 0.10), outcome("rbcs_f", 10, 0.05, val=(0.73, 0.75)))
    rule = RULE.model_copy(update={"max_extensions": 0})
    state = follow_edge(runs, [one.cell for one in runs], rule)
    write_choice(path, make_choice(state, rule, ("exp.seeds is [0, 1]",)))
    return path


def change(path: Path, how: Callable[[dict[str, Any]], None]) -> Path:
    """Change a file by hand."""
    data = json.loads(path.read_text())
    how(data)
    path.write_text(json.dumps(data))
    return path


def test_experiment_3_gets_the_mechanism_k_and_the_floor(tmp_path: Path) -> None:
    """The settings go straight into a config."""
    choice = read_choice(stored(tmp_path / "results/exp2_choice.json"))
    assert choice.settings == {
        "selection.mechanism": "rbcs_f",
        "fl.K": 10,
        "selection.floor.rho": 0.05,
    }
    config = load_config("exp3", overrides=as_overrides(choice.settings))
    assert (config.selection.mechanism, config.fl.K, config.effective_rho) == ("rbcs_f", 10, 0.05)
    assert choice.chosen is not None and choice.chosen["mean_val_ba"] == pytest.approx(0.74)
    assert list(choice.best_of_each_mechanism) == ["rbcs_f", "f3ast", "e3cs"]
    assert (choice.participation_target, choice.is_fallback_target) == (0.10, False)
    assert len(choice.configurations) == 39
    assert not any("test" in name for one in choice.configurations for name in one)


def test_a_choice_from_past_the_edge_is_followed_again(tmp_path: Path) -> None:
    """Reading it takes the same step, also when the target had dropped before."""
    edge = Cell("f3ast", 15, 0.0)
    path = write_full_choice(tmp_path / "c.json", {edge: 0.8}, lowest=0.06)
    choice = read_choice(path)
    assert (choice.settings["fl.K"], choice.participation_target) == (15, 0.05)
    assert choice.added_past_the_edge == len(choice.configurations) - 39 > 0


def test_the_added_configurations_may_not_be_missing(tmp_path: Path) -> None:
    """Without them the choice was made too early, although the file agrees with itself."""
    path = write_full_choice(tmp_path / "c.json", {Cell("f3ast", 15, 0.05): 0.8})

    def forget_them(data: dict[str, Any]) -> None:
        data["configurations"] = [c for c in data["configurations"] if not c["past_the_edge"]]
        data["added_past_the_edge"], data["on_edge"] = 0, True

    with pytest.raises(ChoiceFileError, match="configurations past it are missing"):
        read_choice(change(path, forget_them))


def test_the_file_is_the_same_twice(tmp_path: Path) -> None:
    """No time and no path of a computer is in it."""
    first, second = stored(tmp_path / "a.json"), stored(tmp_path / "b/b.json")
    assert first.read_bytes() == second.read_bytes()


def test_a_missing_file_says_what_to_do(tmp_path: Path) -> None:
    with pytest.raises(ChoiceFileError, match="ambagai exp exp2"):
        read_choice(tmp_path / "exp2_choice.json")


def test_a_trial_is_only_read_when_it_is_asked_for(tmp_path: Path) -> None:
    path = trial(tmp_path / "c.json")
    with pytest.raises(ChoiceFileError, match=r"only a trial \(exp.seeds is \[0, 1\]\)"):
        read_choice(path)
    assert read_choice(path, trial=True).settings["fl.K"] == 10


def test_a_choice_without_a_winner_stops(tmp_path: Path) -> None:
    path = stored(tmp_path / "c.json", lowest=0.01)
    assert json.loads(path.read_text())["chosen"] is None
    with pytest.raises(ChoiceFileError, match="no winner"):
        read_choice(path)


def _other_winner(data: dict[str, Any]) -> None:
    data["settings"]["selection.mechanism"] = "f3ast"


def _other_score(data: dict[str, Any]) -> None:
    data["configurations"][1]["val_ba"] = [0.9, 0.9]


def _other_number(data: dict[str, Any]) -> None:
    data["chosen"]["K"] = 5


@pytest.mark.parametrize("how", [_other_winner, _other_score, _other_number])
def test_a_file_that_was_changed_by_hand_is_noticed(
    tmp_path: Path, how: Callable[[dict[str, Any]], None]
) -> None:
    with pytest.raises(ChoiceFileError, match="changed by hand"):
        read_choice(change(stored(tmp_path / "c.json"), how))


# ------------------------------------------------------- files that agree with themselves only
def _no_mark(data: dict[str, Any]) -> None:
    data["trial"], data["why_trial"] = False, []


def test_a_trial_without_its_mark_is_still_no_result(tmp_path: Path) -> None:
    """The mark was removed by hand, and nothing else in the file is wrong."""
    path = change(trial(tmp_path / "c.json"), _no_mark)
    with pytest.raises(ChoiceFileError) as refused:
        read_choice(path)
    text = str(refused.value)
    assert "not the choice of the full Experiment 2" in text
    assert "exp2.max_extensions is 0 instead of 1" in text
    assert "37 of the 39 planned configurations are missing" in text
    assert "2 configurations do not have the 10 planned seeds" in text


def _forget_the_last(data: dict[str, Any]) -> None:
    del data["configurations"][-1]


def _forget_a_seed(data: dict[str, Any]) -> None:
    last = data["configurations"][-1]
    for name in ("seeds", "val_ba", "lowest_u", "floor_slot_share"):
        del last[name][-1]
    # Nine equal numbers have the same mean as ten, apart from the last digit.
    last["mean_val_ba"] = float(np.mean(last["val_ba"]))


def _another_target(data: dict[str, Any]) -> None:
    data["targets"] = [0.10, 0.02]


def _another_engine(data: dict[str, Any]) -> None:
    data["without_effect"] = {"engine.name": "native"}


def _another_round_count(data: dict[str, Any]) -> None:
    data["without_effect"] = {"fl.T": 12}


def _an_unknown_engine(data: dict[str, Any]) -> None:
    data["without_effect"] = {"engine.name": "nobody"}


@pytest.mark.parametrize(
    ("how", "reason"),
    [
        (_forget_the_last, "1 of the 39 planned configurations are missing"),
        (_forget_a_seed, "1 configurations do not have the 10 planned seeds"),
        (_another_target, "participation_target_fallback is 0.02 instead of 0.05"),
        (_another_engine, "the runs of 39 configurations had other settings"),
        (_another_round_count, "its runs were made with another fl.T"),
        (_an_unknown_engine, "nobody"),
    ],
)
def test_only_the_full_experiment_gives_a_choice(
    tmp_path: Path, how: Callable[[dict[str, Any]], None], reason: str
) -> None:
    """Each of these files follows from its own numbers."""
    path = change(stored(tmp_path / "c.json"), how)
    with pytest.raises(ChoiceFileError, match=reason):
        read_choice(path)
    if how is not _an_unknown_engine:
        assert read_choice(path, trial=True).settings["selection.mechanism"] == "rbcs_f"


def test_runs_with_fewer_rounds_give_no_choice(tmp_path: Path) -> None:
    """The grid, the seeds and the rule are right; only the hash of the runs tells."""
    path = write_full_choice(tmp_path / "c.json", SCORES, overrides=["fl.T=12"])
    with pytest.raises(ChoiceFileError, match="the runs of 39 configurations had other settings"):
        read_choice(path)


def test_another_engine_is_a_full_experiment_too(tmp_path: Path) -> None:
    """Both engines give the same numbers, so the file names the engine and is accepted."""
    path = write_full_choice(
        tmp_path / "c.json", SCORES, overrides=["engine.name=native"],
        without_effect={"engine.name": "native"},
    )  # fmt: skip
    assert read_choice(path).settings == WINNER.settings


@pytest.mark.parametrize("place", [0, -1])
def test_a_broken_floor_gives_no_choice(tmp_path: Path, place: int) -> None:
    """In the winner or in any other, because the experiment stops at the first one."""

    def break_it(data: dict[str, Any]) -> None:
        data["configurations"][place]["floor_violations"] = 1
        if place == 0:
            data["chosen"]["floor_violations"] = 1
            data["best_of_each_mechanism"]["rbcs_f"]["floor_violations"] = 1

    path = change(stored(tmp_path / "c.json"), break_it)
    for as_trial in (False, True):
        with pytest.raises(ChoiceFileError, match="floor broke its own rule"):
            read_choice(path, trial=as_trial)


@pytest.mark.parametrize("text", ["", "{}", "[]", '{"trial": false}'])
def test_a_damaged_file_is_named(tmp_path: Path, text: str) -> None:
    path = tmp_path / "c.json"
    path.write_text(text)
    with pytest.raises(ChoiceFileError, match="is not a choice of Experiment 2"):
        read_choice(path)
