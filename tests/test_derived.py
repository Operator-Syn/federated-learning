"""Derived values: f3ast beta and r0, features window, timing.model_size (T-CFG-02)."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from ambagai.config.loader import ConfigError, build_config, load_config
from ambagai.config.schema import ResolvedConfig
from ambagai.models.params import (
    BYTES_PER_PARAMETER,
    count_parameters,
    mlp_parameter_count,
    model_size_bytes,
)


def test_beta_and_r0_from_defaults() -> None:
    cfg = ResolvedConfig()
    assert cfg.selection.f3ast.beta == pytest.approx(1 / 150)
    assert cfg.selection.f3ast.r0 == pytest.approx(10 / 47)


@pytest.mark.parametrize(("k", "t"), [(5, 150), (15, 200), (47, 1), (1, 300)])
def test_changing_k_and_t_updates_derived(k: int, t: int) -> None:
    cfg = ResolvedConfig.model_validate({"fl": {"K": k, "T": t}})
    assert cfg.selection.f3ast.beta == pytest.approx(1 / t)
    assert cfg.selection.f3ast.r0 == pytest.approx(k / 47)


def test_loader_set_updates_derived() -> None:
    cfg = load_config(overrides=["fl.K=5", "fl.T=200"])
    assert cfg.selection.f3ast.beta == pytest.approx(1 / 200)
    assert cfg.selection.f3ast.r0 == pytest.approx(5 / 47)


def test_hand_set_mismatch_rejected() -> None:
    with pytest.raises(ValidationError, match=r"selection\.f3ast\.beta is derived"):
        ResolvedConfig.model_validate({"selection": {"f3ast": {"beta": 0.5}}})
    with pytest.raises(ValidationError, match=r"selection\.f3ast\.r0 is derived"):
        ResolvedConfig.model_validate({"selection": {"f3ast": {"r0": 0.5}}})


def test_hand_set_equal_value_is_stable() -> None:
    cfg = ResolvedConfig.model_validate({"fl": {"T": 100}, "selection": {"f3ast": {"beta": 0.01}}})
    assert cfg.selection.f3ast.beta == pytest.approx(0.01)
    again = ResolvedConfig.model_validate(cfg.to_dict())
    assert again == cfg


def test_stale_derived_value_after_changing_t_is_rejected() -> None:
    resolved = ResolvedConfig().to_dict()
    resolved["fl"]["T"] = 300
    with pytest.raises(ValidationError, match="derived"):
        ResolvedConfig.model_validate(resolved)


def test_historical_levels_follow_input_window() -> None:
    assert ResolvedConfig().features.historical_levels_months == 3
    cfg = ResolvedConfig.model_validate({"features": {"input_window": 6}})
    assert cfg.features.historical_levels_months == 6


def test_model_size_helper_is_four_bytes_per_parameter() -> None:
    assert BYTES_PER_PARAMETER == 4
    assert model_size_bytes(1) == 4
    assert model_size_bytes(2883) == 4 * 2883
    for bad in (0, -5):
        with pytest.raises(ValueError):
            model_size_bytes(bad)
    with pytest.raises(TypeError):
        model_size_bytes(2.5)  # type: ignore[arg-type]


def test_mlp_parameter_count_hand_example() -> None:
    # 10*64+64 + 64*32+32 + 32*3+3
    assert mlp_parameter_count(10, [64, 32], 3) == 704 + 2080 + 99
    with pytest.raises(ValueError):
        mlp_parameter_count(0, [8], 3)


def test_count_parameters_duck_types_without_torch() -> None:
    class Tensor:
        def __init__(self, n: int) -> None:
            self.n = n

        def numel(self) -> int:
            return self.n

    class Model:
        def parameters(self) -> list[Tensor]:
            return [Tensor(6), Tensor(3)]

    assert count_parameters(Model()) == 9


def test_model_size_resolved_from_parameter_count() -> None:
    cfg = ResolvedConfig()
    assert cfg.timing.model_size is None
    sized = cfg.with_model_size(mlp_parameter_count(12, cfg.model.mlp.hidden, 3))
    assert sized.timing.model_size == 4 * mlp_parameter_count(12, [64, 32], 3)
    other = cfg.with_model_size(mlp_parameter_count(12, [128, 64], 3))
    assert other.timing.model_size != sized.timing.model_size
    assert cfg.timing.model_size is None  # original untouched
    assert ResolvedConfig.model_validate(sized.to_dict()) == sized


def test_the_hash_is_the_same_before_and_after_the_model_is_built() -> None:
    """The size follows from settings that are hashed, so it adds nothing to the identity."""
    cfg = ResolvedConfig()
    sized = cfg.with_model_size(7_555)
    assert (sized.config_hash(), sized.condition_id()) == (cfg.config_hash(), cfg.condition_id())
    wider = ResolvedConfig.model_validate({"model": {"mlp": {"hidden": [128, 64]}}})
    assert wider.config_hash() != cfg.config_hash()


def test_the_number_of_workers_does_not_change_the_hash() -> None:
    """It changes the speed only, so one condition has one id on every computer."""
    three = ResolvedConfig.model_validate({"engine": {"workers": 3}})
    assert three.config_hash() == ResolvedConfig().config_hash()


def test_model_size_is_not_user_input() -> None:
    with pytest.raises(ConfigError, match="model_size"):
        load_config(overrides=["timing.model_size=100"])
    with pytest.raises(ConfigError, match="model_size"):
        build_config({"timing": {"model_size": 100}})


def test_the_log_level_does_not_change_the_hash() -> None:
    """It changes how much a run tells, and ids from before it existed stay valid."""
    detailed = ResolvedConfig.model_validate({"log": {"level": "DEBUG"}})
    assert detailed.config_hash() == ResolvedConfig().config_hash()
    assert "level" not in json.loads(detailed.canonical_json())["log"]
    assert detailed.to_dict()["log"]["level"] == "DEBUG"


def test_the_limits_of_the_checks_do_not_change_the_hash() -> None:
    """They judge finished runs and change none, so ids from before they existed stay valid."""
    stricter = ResolvedConfig.model_validate({"validation": {"check1_ba_tolerance": 0.01}})
    assert stricter.config_hash() == ResolvedConfig().config_hash()
    assert "validation" not in json.loads(stricter.canonical_json())
    assert stricter.to_dict()["validation"]["check1_ba_tolerance"] == 0.01
