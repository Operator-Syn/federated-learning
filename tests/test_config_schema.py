"""Schema defaults, allowed values and validation rules (T-CFG-01, T-CFG-06)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from ambagai.config.schema import ResolvedConfig

SECTIONS = [
    "data", "labels", "features", "splits", "tiers", "availability", "timing", "model", "train",
    "fl", "selection", "exp", "exp2", "exp3", "metrics", "stats", "sensitivity",
    "validation", "engine", "log",
]  # fmt: skip


def make(**sections: dict) -> ResolvedConfig:
    return ResolvedConfig.model_validate(sections)


def test_every_section_present_with_defaults() -> None:
    cfg = ResolvedConfig()
    assert list(ResolvedConfig.model_fields) == SECTIONS
    for name in SECTIONS:
        assert getattr(cfg, name) is not None


def test_documented_defaults() -> None:
    cfg = ResolvedConfig()
    assert cfg.fl.n_clients == 47 and cfg.fl.K == 10 and cfg.fl.T == 150
    assert cfg.selection.mechanism == "f3ast" and cfg.selection.floor.rho == 0.10
    assert cfg.labels.series == "registered" and cfg.labels.upper_ratio == 1.5
    assert cfg.features.input_window == 3 and cfg.features.scaling == "log1p"
    assert cfg.splits.train == ("2025-01", "2025-08")
    assert cfg.tiers.sizes == [16, 15, 16] and sum(cfg.tiers.sizes) == 47
    assert cfg.availability.scenario == "S2" and cfg.timing.sigma == 0.75
    assert cfg.model.mlp.hidden == [64, 32] and cfg.train.local_epochs == 2
    assert cfg.exp.seeds == list(range(10)) and cfg.exp2.participation_target == 0.10
    assert cfg.engine.name == "flower" and cfg.log.dir == "runs/"
    assert cfg.timing.model_size is None


@pytest.mark.parametrize("k", [0, 48, -1])
def test_k_out_of_range(k: int) -> None:
    with pytest.raises(ValidationError, match=r"fl\.K|K"):
        make(fl={"K": k})


@pytest.mark.parametrize("k", [1, 47])
def test_k_bounds_accepted(k: int) -> None:
    assert k == make(fl={"K": k}).fl.K


@pytest.mark.parametrize("rho", [-0.1, 1.0, 1.5])
def test_rho_out_of_range(rho: float) -> None:
    with pytest.raises(ValidationError, match="rho"):
        make(selection={"floor": {"rho": rho}})


@pytest.mark.parametrize("rho", [0, 0.0, 0.999])
def test_rho_bounds_accepted(rho: float) -> None:
    assert make(selection={"floor": {"rho": rho}}).selection.floor.rho == rho


def test_n_clients_fixed() -> None:
    with pytest.raises(ValidationError, match="fixed at 47"):
        make(fl={"n_clients": 40})


@pytest.mark.parametrize(
    ("section", "bad"),
    [
        ({"train": {"batch_size": 8}}, "train.batch_size"),
        ({"exp2": {"exclude_if_rho_gt_K_over_47": False}}, "exp2.exclude_if_rho_gt_K_over_47"),
        ({"exp2": {"grid_extension": {"K": 7}}}, "exp2.grid_extension.K"),
        ({"exp2": {"grid_extension": {"rho": 0.1}}}, "exp2.grid_extension.rho"),
    ],
)
def test_fixed_values_reject_changes(section: dict, bad: str) -> None:
    with pytest.raises(ValidationError, match=bad.split(".")[-1]):
        make(**section)


def test_exclude_current_month_must_be_true() -> None:
    with pytest.raises(ValidationError, match="exclude_current_month must be true"):
        make(features={"exclude_current_month": False})


def test_shared_across_approaches_must_be_true() -> None:
    with pytest.raises(ValidationError, match="shared_across_approaches must be true"):
        make(availability={"shared_across_approaches": False})


def test_baseline_ignores_rho_without_error() -> None:
    cfg = make(selection={"mechanism": "baseline_fedavg", "floor": {"rho": 0.15}})
    assert cfg.selection.floor.rho == 0.15
    assert cfg.effective_rho == 0.0
    assert make(selection={"mechanism": "f3ast", "floor": {"rho": 0.15}}).effective_rho == 0.15


@pytest.mark.parametrize(
    ("section", "key", "bad", "listed"),
    [
        ("selection", "mechanism", "fedprox", "baseline_fedavg, f3ast, rbcs_f, e3cs"),
        ("model", "name", "cnn", "mlp, lstm"),
        ("engine", "name", "ray", "flower, native, nvflare"),
        ("timing", "option", "gamma", "lognormal, trace"),
        ("timing", "deadline_rule", "none", "fixed_p90, predicted"),
        ("availability", "scenario", "S9", "S0, S1, S2, S3, S4"),
        ("labels", "series", "mixed", "registered, allocation"),
        ("features", "scaling", "minmax", "log1p, client_zscore, global_zscore"),
    ],
)
def test_bad_registry_value_lists_options(section: str, key: str, bad: str, listed: str) -> None:
    with pytest.raises(ValidationError) as info:
        make(**{section: {key: bad}})
    assert listed in str(info.value)


def test_bad_literal_enum_lists_options() -> None:
    with pytest.raises(ValidationError, match="'cpu' or 'cuda'"):
        make(train={"device": "tpu"})


def test_unknown_key_forbidden_at_every_level() -> None:
    with pytest.raises(ValidationError, match="Extra inputs"):
        make(fl={"Kk": 3})
    with pytest.raises(ValidationError, match="Extra inputs"):
        make(selection={"floor": {"rhoo": 0.1}})
    with pytest.raises(ValidationError, match="Extra inputs"):
        ResolvedConfig.model_validate({"flx": {}})


@pytest.mark.parametrize("sizes", [[16, 15, 15], [16, 16, 16], [47, 0, 0], [20, 27]])
def test_tier_sizes_must_sum_to_47_with_positive_counts(sizes: list[int]) -> None:
    with pytest.raises(ValidationError):
        make(tiers={"sizes": sizes})


def test_positive_counts() -> None:
    for section, key in [
        ("fl", "T"),
        ("train", "local_epochs"),
        ("labels", "min_positive_history"),
    ]:
        with pytest.raises(ValidationError):
            make(**{section: {key: 0}})


def test_other_value_rules() -> None:
    with pytest.raises(ValidationError, match="YYYY-MM"):
        make(splits={"train": ["2025-1", "2025-08"]})
    with pytest.raises(ValidationError, match="must end before"):
        make(splits={"val": ["2025-07", "2025-10"]})
    with pytest.raises(ValidationError):
        make(availability={"S3_stickiness": 1.0})
    with pytest.raises(ValidationError, match="trace_file"):
        make(timing={"option": "trace"})
    with pytest.raises(ValidationError, match="lower_ratio"):
        make(labels={"lower_ratio": 2.0})
    with pytest.raises(ValidationError, match="unique"):
        make(exp={"seeds": [0, 0, 1]})
    with pytest.raises(ValidationError, match="S4_low_tier_values"):
        make(exp3={"scenarios": ["S4@0.2"]})
    with pytest.raises(ValidationError, match="S4_low_tier_p 0.2 is not in"):
        make(availability={"S4_low_tier_p": 0.2})
    with pytest.raises(ValidationError, match="unknown config key"):
        make(sensitivity={"variants": {"x": {"fl.Q": 1}}})
