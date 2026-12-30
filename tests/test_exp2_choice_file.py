"""``exp2_choice.json``: what Experiment 3 reads, and which files it must not trust."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from ambagai.config.loader import load_config
from ambagai.experiments.exp2.choice import follow_edge
from ambagai.experiments.exp2.choice_file import (
    ChoiceFileError,
    make_choice,
    read_choice,
    write_choice,
)
from ambagai.experiments.planner import as_overrides
from tests.exp2_outcomes import outcome

RULE = load_config("exp2").exp2


def stored(path: Path, lowest: float = 0.10, why_trial: tuple[str, ...] = ()) -> Path:
    """Write a choice between RBCS-F (0.74) and F3AST (0.71)."""
    runs = [
        outcome("f3ast", 10, 0.10, lowest=(lowest, lowest)),
        outcome("rbcs_f", 10, 0.05, val=(0.73, 0.75), lowest=(lowest, lowest)),
    ]
    rule = RULE.model_copy(update={"max_extensions": 0})
    state = follow_edge(runs, [one.cell for one in runs], rule)
    write_choice(path, make_choice(state, rule, why_trial))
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
    assert list(choice.best_of_each_mechanism) == ["rbcs_f", "f3ast"]
    assert (choice.participation_target, choice.is_fallback_target) == (0.10, False)
    assert not any("test" in name for one in choice.configurations for name in one)


def test_a_choice_from_past_the_edge_is_followed_again(tmp_path: Path) -> None:
    """Reading it takes the same step, also when the target had dropped before."""
    planned = [outcome("f3ast", k, 0.0, lowest=(0.06, 0.06)) for k in (5, 10)]
    planned.append(outcome("f3ast", 15, 0.0, val=(0.8, 0.8), lowest=(0.06, 0.06)))
    added = [
        outcome("f3ast", k, rho, val=(0.6, 0.6), lowest=(0.2, 0.2))
        for k, rho in ((5, 0.05), (10, 0.05), (15, 0.05), (20, 0.0), (20, 0.05))
    ]
    state = follow_edge([*planned, *added], [one.cell for one in planned], RULE)
    assert not state.missing
    write_choice(tmp_path / "c.json", make_choice(state, RULE, ()))
    choice = read_choice(tmp_path / "c.json")
    assert (choice.settings["fl.K"], choice.participation_target) == (15, 0.05)
    assert choice.added_past_the_edge == len(added)


def test_the_file_is_the_same_twice(tmp_path: Path) -> None:
    """No time and no path of a computer is in it."""
    first, second = stored(tmp_path / "a.json"), stored(tmp_path / "b/b.json")
    assert first.read_bytes() == second.read_bytes()


def test_a_missing_file_says_what_to_do(tmp_path: Path) -> None:
    with pytest.raises(ChoiceFileError, match="ambagai exp exp2"):
        read_choice(tmp_path / "exp2_choice.json")


def test_a_trial_is_only_read_when_it_is_asked_for(tmp_path: Path) -> None:
    path = stored(tmp_path / "c.json", why_trial=("exp.seeds is [0, 1]",))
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


@pytest.mark.parametrize("change", [_other_winner, _other_score, _other_number])
def test_a_file_that_was_changed_by_hand_is_noticed(
    tmp_path: Path, change: Callable[[dict[str, Any]], None]
) -> None:
    path = stored(tmp_path / "c.json")
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))
    with pytest.raises(ChoiceFileError, match="changed by hand"):
        read_choice(path)


@pytest.mark.parametrize("text", ["", "{}", "[]", '{"trial": false}'])
def test_a_damaged_file_is_named(tmp_path: Path, text: str) -> None:
    path = tmp_path / "c.json"
    path.write_text(text)
    with pytest.raises(ChoiceFileError, match="is not a choice of Experiment 2"):
        read_choice(path)
