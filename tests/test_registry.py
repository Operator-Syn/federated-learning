"""Registries of named options (T-CFG-05)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from ambagai.config import registry as reg
from ambagai.config.schema import ResolvedConfig

REQUIRED = {
    reg.MECHANISMS: {"baseline_fedavg", "f3ast", "rbcs_f", "e3cs"},
    reg.MODELS: {"mlp", "lstm"},
    reg.ENGINES: {"flower", "native", "nvflare"},
    reg.TIMING_OPTIONS: {"lognormal", "trace"},
    reg.DEADLINE_RULES: {"fixed_p90", "predicted"},
    reg.SCENARIOS: {"S0", "S1", "S2", "S3", "S4"},
    reg.LABEL_SERIES: {"registered", "allocation"},
    reg.FEATURE_SCALINGS: {"log1p", "client_zscore", "global_zscore"},
    reg.CLASS_WEIGHTINGS: {"per_station_balanced", "none"},
    reg.LOSS_REDUCTIONS: {"rows", "weights"},
}


@pytest.mark.parametrize("registry", list(REQUIRED))
def test_required_keys_present(registry: reg.Registry) -> None:
    assert set(registry) == REQUIRED[registry]
    for entry in registry.values():
        assert ":" in entry.target and entry.target.startswith("ambagai.")


def test_engine_registry_has_three_entries_flower_first() -> None:
    assert reg.ENGINES.names() == ["flower", "native", "nvflare"]
    assert "ambagai.engine.nvflare_adapter" in reg.ENGINES["nvflare"].target


def test_all_registries_indexed_by_config_key() -> None:
    assert set(reg.ALL_REGISTRIES) == {
        "selection.mechanism", "model.name", "engine.name", "timing.option",
        "timing.deadline_rule", "availability.scenario", "labels.series", "features.scaling",
        "train.class_weights", "train.loss_reduction",
    }  # fmt: skip


def test_membership_and_get_do_not_raise_for_unknown() -> None:
    assert "f3ast" in reg.MECHANISMS
    assert "nope" not in reg.MECHANISMS
    assert reg.MECHANISMS.get("f3ast") is reg.MECHANISMS["f3ast"]
    assert reg.MECHANISMS.get("nope") is None
    with pytest.raises(reg.UnknownOptionError):
        _ = reg.MECHANISMS["nope"]


@pytest.mark.parametrize("registry", list(REQUIRED))
def test_unknown_fails_listing_valid_options(registry: reg.Registry) -> None:
    with pytest.raises(reg.UnknownOptionError) as info:
        registry.validate("nope")
    message = str(info.value)
    assert "nope" in message and registry.config_key in message
    for name in REQUIRED[registry]:
        assert name in message


def test_one_entry_adds_a_mechanism_everywhere() -> None:
    with pytest.raises(ValidationError):
        ResolvedConfig.model_validate({"selection": {"mechanism": "fake_mech"}})
    reg.MECHANISMS.register("fake_mech", "ambagai.selection.fake:Fake")
    try:
        cfg = ResolvedConfig.model_validate({"selection": {"mechanism": "fake_mech"}})
        assert cfg.selection.mechanism == "fake_mech"
        assert "fake_mech" in reg.MECHANISMS.names()
    finally:
        reg.MECHANISMS.unregister("fake_mech")
    with pytest.raises(ValidationError, match="fake_mech"):
        ResolvedConfig.model_validate({"selection": {"mechanism": "fake_mech"}})


@pytest.mark.parametrize("registry", [reg.CLASS_WEIGHTINGS, reg.LOSS_REDUCTIONS])
def test_every_training_option_has_an_implementation(registry: reg.Registry) -> None:
    """Each registered option points at a function that exists."""
    assert all(callable(entry.resolve()) for entry in registry.values())


def test_resolve_lazy_and_clear_when_not_implemented() -> None:
    """An option's code is looked up only when it is used, and missing code is named."""
    assert reg.Entry("tmp_model", "json:JSONDecoder").resolve().__name__ == "JSONDecoder"
    for target in ("ambagai.selection.no_such_module:Thing", "json:NoSuchThing"):
        with pytest.raises(NotImplementedError, match="'later'.*not available yet"):
            reg.Entry("later", target).resolve()


def test_default_engine_is_flower_in_schema_and_base_yaml() -> None:
    from ambagai.config.loader import load_config

    assert ResolvedConfig().engine.name == "flower"
    assert load_config().engine.name == "flower"


def test_registry_import_pulls_in_no_framework() -> None:
    import subprocess
    import sys

    code = (
        "import sys, ambagai.config.loader, ambagai.cli;"
        "bad=[m for m in ('torch','flwr','nvflare') if m in sys.modules];"
        "print(','.join(bad)); raise SystemExit(1 if bad else 0)"
    )
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, f"framework imported: {done.stdout} {done.stderr}"
