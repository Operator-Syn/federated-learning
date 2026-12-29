"""The settings of RBCS-F and E3CS: defaults from the papers, checks and the ids of the runs."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from ambagai.config.loader import load_config
from ambagai.config.schema import ResolvedConfig, SelectionConfig, settings_hash

MECHANISMS = ("baseline_fedavg", "f3ast", "rbcs_f", "e3cs")

# What the two sections held in every run made before the mechanisms were built.
OLD_SECTIONS: dict[str, Any] = {
    "rbcs_f": {"target_rate": None, "tradeoff": None, "bandit": {}},
    "e3cs": {"min_prob": None, "lr": None, "sees_availability": False},
}


def selection_with(**sections: Any) -> SelectionConfig:
    """Resolve a config with these ``selection`` keys and return that section."""
    return ResolvedConfig.model_validate({"selection": sections}).selection


def hash_with(mechanism: str, *overrides: str) -> str:
    """Return the config hash of a run with this mechanism and these changes."""
    config = load_config(overrides=[f"selection.mechanism={mechanism}", *overrides])
    return settings_hash(config.to_dict())


@pytest.mark.parametrize(("k", "target", "minimum"), [(10, 0.160, 0.106), (5, 0.080, 0.053)])
def test_the_minimum_shares_follow_k(k: int, target: float, minimum: float) -> None:
    """0.75 and 0.5 of an equal share: 0.75 x 10 / 47 = 0.160 and 0.5 x 10 / 47 = 0.106."""
    selection = load_config(overrides=[f"fl.K={k}"]).selection
    assert selection.rbcs_f.target_rate == pytest.approx(target, abs=5e-4)
    assert selection.e3cs.min_prob == pytest.approx(minimum, abs=5e-4)


def test_the_other_values_are_the_papers() -> None:
    """V, lambda, alpha and eta as in the papers, and the median of the paper's clients."""
    selection = load_config().selection
    assert (selection.rbcs_f.tradeoff, selection.e3cs.lr) == (5.0, 0.5)
    bandit = selection.rbcs_f.bandit
    assert (bandit.ridge, bandit.exploration, bandit.seconds_per_median) == (1.0, 0.1, 4.6)


def test_a_config_written_before_the_mechanisms_loads() -> None:
    """Null meant "still to come from the paper", so it now stands for the paper's value."""
    assert selection_with(**OLD_SECTIONS) == selection_with()


def test_a_value_of_ones_own_is_kept() -> None:
    """The defaults only fill what is null."""
    selection = selection_with(rbcs_f={"target_rate": 0.1, "tradeoff": 20}, e3cs={"min_prob": 0})
    assert (selection.rbcs_f.target_rate, selection.rbcs_f.tradeoff) == (0.1, 20)
    assert selection.e3cs.min_prob == 0


@pytest.mark.parametrize(
    ("section", "values", "message"),
    [
        ("e3cs", {"min_prob": 0.25}, "47 stations cannot all have that chance"),
        ("e3cs", {"lr": 0}, "greater than 0"),
        ("e3cs", {"sees_availability": True}, "Input should be False"),
        ("rbcs_f", {"tradeoff": -1}, "greater than or equal to 0"),
        ("rbcs_f", {"bandit": {"ridge": 0}}, "greater than 0"),
        ("rbcs_f", {"bandit": {"seconds_per_median": 0}}, "greater than 0"),
        ("rbcs_f", {"bandit": {"alfa": 0.1}}, "Extra inputs"),
    ],
)
def test_values_that_cannot_work_are_refused(
    section: str, values: dict[str, Any], message: str
) -> None:
    """A minimum chance of 0.25 would need 47 x 0.25 = 11.75 places, and there are 10."""
    with pytest.raises(ValidationError, match=message):
        selection_with(**{section: values})


@pytest.mark.parametrize("mechanism", ["baseline_fedavg", "f3ast"])
def test_runs_without_them_keep_their_id(mechanism: str) -> None:
    """The finished runs hold the old sections, and their ids must be found again."""
    config = load_config(overrides=[f"selection.mechanism={mechanism}"])
    in_id = json.loads(config.canonical_json())["selection"]
    assert {name: in_id[name] for name in OLD_SECTIONS} == OLD_SECTIONS
    changed = hash_with(mechanism, "selection.e3cs.lr=0.4", "selection.rbcs_f.tradeoff=20")
    assert changed == hash_with(mechanism)


@pytest.mark.parametrize(
    ("mechanism", "own", "other"),
    [
        ("rbcs_f", "selection.rbcs_f.bandit.exploration=0.2", "selection.e3cs.lr=0.4"),
        ("e3cs", "selection.e3cs.lr=0.4", "selection.rbcs_f.tradeoff=20"),
    ],
)
def test_a_mechanisms_settings_count_in_its_own_runs(mechanism: str, own: str, other: str) -> None:
    """A run of E3CS gets another id when eta changes, and not when RBCS-F's V does."""
    assert hash_with(mechanism, own) != hash_with(mechanism)
    assert hash_with(mechanism, other) == hash_with(mechanism)


def test_every_mechanism_has_its_own_id() -> None:
    """Four mechanisms, four ids."""
    assert len({hash_with(mechanism) for mechanism in MECHANISMS}) == len(MECHANISMS)
