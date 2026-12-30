"""Layering, overrides, hashing, saving, and the shipped YAML files (T-CFG-03, 04, 07)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from ambagai.config.changes import flat_settings
from ambagai.config.loader import (
    ConfigError,
    condition_id,
    config_dir,
    config_hash,
    deep_merge,
    dump_resolved_yaml,
    list_experiments,
    load_config,
    load_resolved_config,
    resolved_config_path,
    save_resolved_config,
)
from ambagai.config.schema import ResolvedConfig, canonical_settings, settings_hash
from ambagai.experiments.freeze import FROZEN_BY_RUNS

EXPERIMENTS = [
    "tuning", "pilot", "validation_check1", "validation_check2", "validation_check3",
    "validation_check4", "exp1", "exp2", "exp3", "sensitivity_surge13", "sensitivity_surge20",
    "sensitivity_random_tiers", "sensitivity_deadline_short", "sensitivity_deadline_long",
    "sensitivity_round_noise_low", "sensitivity_round_noise_high",
]  # fmt: skip
FRAGMENTS = (
    [f"scenarios/S{i}" for i in range(5)]
    + [f"mechanisms/{n}" for n in ("baseline", "f3ast", "rbcs_f", "e3cs")]
    + ["models/mlp", "models/lstm", "data/default"]
)


def write(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_base_equals_schema_defaults_except_what_runs_chose() -> None:
    # Tuning and the pilot change these; the schema keeps the starting values of Table 3.3.
    start = flat_settings(ResolvedConfig().model_dump())
    chosen = [f"{key}={json.dumps(start[key])}" for key in FROZEN_BY_RUNS]
    assert load_config(overrides=chosen) == ResolvedConfig()


def test_precedence_base_experiment_set(tmp_path: Path) -> None:
    assert load_config().fl.K == 10  # base
    assert load_config(experiment="validation_check1").fl.K == 47  # experiment over base
    cfg = load_config(experiment="validation_check1", overrides=["fl.K=5"])  # --set over experiment
    assert cfg.fl.K == 5
    overlay = write(tmp_path / "o.yaml", {"fl": {"K": 20, "T": 99}})
    cfg = load_config(experiment="validation_check1", config=overlay, overrides=["fl.T=77"])
    assert (cfg.fl.K, cfg.fl.T) == (20, 77)  # overlay over experiment, --set over overlay


def test_set_parses_yaml_values_and_later_set_wins() -> None:
    cfg = load_config(overrides=["exp.seeds=[1, 2]", "selection.floor.rho=0.2", "fl.K=3", "fl.K=4"])
    assert cfg.exp.seeds == [1, 2] and cfg.selection.floor.rho == 0.2 and cfg.fl.K == 4


def test_deep_merge_replaces_lists_and_merges_maps() -> None:
    merged = deep_merge({"a": {"x": 1, "y": [1, 2]}, "b": 1}, {"a": {"y": [3]}})
    assert merged == {"a": {"x": 1, "y": [3]}, "b": 1}


def test_unknown_key_in_file_fails_clearly(tmp_path: Path) -> None:
    overlay = write(tmp_path / "bad.yaml", {"fl": {"Kk": 3}})
    with pytest.raises(ConfigError, match=r"fl\.Kk"):
        load_config(config=overlay)
    with pytest.raises(ConfigError, match="flx"):
        load_config(config=write(tmp_path / "bad2.yaml", {"flx": {"K": 3}}))


@pytest.mark.parametrize("bad", ["fl.Kk=3", "nosection.x=1", "selection.floor.rhoo=0.1"])
def test_unknown_set_path_fails_clearly(bad: str) -> None:
    with pytest.raises(ConfigError, match="unknown config key") as info:
        load_config(overrides=[bad])
    assert "valid keys there" in str(info.value)


def test_bad_set_forms_and_values() -> None:
    with pytest.raises(ConfigError, match="expected key=value"):
        load_config(overrides=["fl.K"])
    with pytest.raises(ConfigError, match=r"fl\.K"):
        load_config(overrides=["fl.K=48"])
    with pytest.raises(ConfigError, match="fedprox.*baseline_fedavg, f3ast, rbcs_f, e3cs"):
        load_config(overrides=["selection.mechanism=fedprox"])


def test_unknown_experiment_lists_available() -> None:
    with pytest.raises(ConfigError, match="unknown experiment 'nope'.*exp1"):
        load_config(experiment="nope")
    with pytest.raises(ConfigError, match="not found"):
        load_config(config="/nonexistent/x.yaml")


def test_extends_cycle_detected(tmp_path: Path) -> None:
    # a cycle needs both files under the config dir; emulate with the env override
    cdir = tmp_path / "cfg"
    (cdir / "experiments").mkdir(parents=True)
    write(cdir / "base.yaml", {})
    write(cdir / "experiments" / "a.yaml", {"extends": ["b"]})
    write(cdir / "experiments" / "b.yaml", {"extends": ["a"]})
    import os

    old = os.environ.get("AMBAGAI_CONFIG_DIR")
    os.environ["AMBAGAI_CONFIG_DIR"] = str(cdir)
    try:
        with pytest.raises(ConfigError, match="circular"):
            load_config(experiment="a")
    finally:
        if old is None:
            del os.environ["AMBAGAI_CONFIG_DIR"]
        else:
            os.environ["AMBAGAI_CONFIG_DIR"] = old


def test_hash_stable_and_sensitive() -> None:
    a, b = load_config(experiment="exp3"), load_config(experiment="exp3")
    assert config_hash(a) == config_hash(b) and len(config_hash(a)) == 64
    assert config_hash(a) != config_hash(load_config(experiment="exp3", overrides=["fl.K=5"]))
    # equivalent configs reached by different routes hash the same
    assert config_hash(load_config(overrides=["fl.K=7"])) == config_hash(
        load_config(config=Path(config_dir() / "experiments" / "exp3.yaml"), overrides=["fl.K=7"])
    )


def test_another_plan_gives_no_run_another_id() -> None:
    """Which runs there are does not change what one of them does. Everything else of it counts."""
    longer = "exp.pilot_rule.rounds_to_try=[150, 200, 300, 400]"
    sizes = "exp.tuning_grid={lstm_hidden: [8]}"
    eleventh = "exp.seeds=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]"
    base = load_config().config_hash()
    assert load_config(overrides=[longer, sizes, eleventh]).config_hash() == base
    others = ("fl.T=400", "exp.tuning_seeds=[1]", "model.lstm.hidden_size=8")
    ids = {load_config(overrides=[text]).config_hash() for text in others}
    assert len(ids | {base}) == 4


@pytest.mark.parametrize("experiment", ["exp1", "exp2", "exp3", "pilot", "validation_check1"])
@pytest.mark.parametrize("seeds", ["[0]", "[0, 1]", "[0, 1, 2]", "[2, 1, 0]", "[7]"])
def test_a_few_seeds_give_no_run_another_id(experiment: str, seeds: str) -> None:
    """A trial is a part of the full set, also with the three seeds that the tuning has."""
    few = load_config(experiment, overrides=[f"exp.seeds={seeds}"])
    assert few.config_hash() == load_config(experiment).config_hash()


def test_another_way_to_choose_gives_no_run_another_id() -> None:
    """The grid of Experiment 2 and its rule say which runs there are and which one wins."""
    plan = [
        "exp2.K_grid=[10]", "exp2.rho_grid=[0.1]", "exp2.mechanisms=[e3cs]",
        "exp2.max_extensions=3", "exp2.feasible_if=mean_over_seeds",
        "exp2.participation_target_fallback=0.02",
    ]  # fmt: skip
    assert load_config("exp2", overrides=plan).config_hash() == load_config("exp2").config_hash()
    # Every run counts its stations below the target, so another one is another run.
    other = load_config("exp2", overrides=["exp2.participation_target=0.2"])
    assert other.config_hash() != load_config("exp2").config_hash()


def test_the_finished_runs_of_the_mechanisms_keep_their_ids() -> None:
    """The ids of S2 with K = 10 and a floor of 0.10 from before Experiment 2 had its grid."""
    ids = {
        name: load_config("exp2", overrides=[f"selection.mechanism={name}"]).condition_id()
        for name in ("f3ast", "rbcs_f", "e3cs")
    }
    assert ids == {
        "f3ast": "f3ast_S2_K10_rho0.1_7c770633",
        "rbcs_f": "rbcs_f_S2_K10_rho0.1_a4cccf67",
        "e3cs": "e3cs_S2_K10_rho0.1_ffd34a91",
    }
    baseline = load_config("exp1", overrides=["availability.scenario=S2"])
    assert baseline.condition_id() == "baseline_fedavg_S2_K10_77ab0b03"


def test_how_runs_are_compared_gives_no_run_another_id() -> None:
    """The paired tests read finished runs. A run from before these settings has the same id too."""
    base = load_config("exp1")
    other = load_config("exp1", overrides=["stats.holm_family=per_metric", "stats.tested.exp1=[]",
                                           "stats.ci=bootstrap_95"])  # fmt: skip
    assert other.stats != base.stats and other.config_hash() == base.config_hash()
    old = base.to_dict()
    del old["stats"]["holm_family"], old["stats"]["tested"]
    assert settings_hash(old) == base.config_hash()
    # The id of the S0 runs of Experiment 1, made on Dec 27, 2026.
    assert base.condition_id() == "baseline_fedavg_S0_K10_b950f4b6"


def test_a_run_from_before_the_pilot_rule_keeps_its_id() -> None:
    """Its grid and its seeds count as they stand, because its id was made from them."""
    old = load_config().to_dict()
    del old["exp"]["pilot_rule"]
    ids = set()
    for grid, seeds in (({"lr": [0.1]}, [0, 1]), ({"lr": [0.1]}, [0]), ({"lr": [0.2]}, [0])):
        old["exp"] |= {"tuning_grid": grid, "seeds": seeds}
        text = json.loads(canonical_settings(old))["exp"]
        assert (text["tuning_grid"], text["seeds"]) == (grid, seeds)
        ids.add(settings_hash(old))
    assert len(ids) == 3


def test_the_finished_tuning_runs_keep_their_ids() -> None:
    """The first of the 324 runs of Dec 27, 2026. Another id would mean to do them all again."""
    one = ["model.mlp.hidden=[32, 16]", "train.local_epochs=1", "train.lr=0.1"]
    assert load_config("tuning", overrides=one).condition_id() == "baseline_fedavg_S0_K10_e2e60403"


def test_canonical_json_sorted_keys() -> None:
    text = load_config().canonical_json()
    assert " " not in text.split('"data"')[0]
    import json

    parsed = json.loads(text)
    assert list(parsed) == sorted(parsed)


def test_baseline_hash_ignores_rho() -> None:
    a = load_config(experiment="exp1", overrides=["selection.floor.rho=0.05"])
    b = load_config(experiment="exp1", overrides=["selection.floor.rho=0.2"])
    assert config_hash(a) == config_hash(b)
    f1 = load_config(experiment="exp3", overrides=["selection.floor.rho=0.05"])
    f2 = load_config(experiment="exp3", overrides=["selection.floor.rho=0.2"])
    assert config_hash(f1) != config_hash(f2)


def test_condition_id_deterministic_and_readable() -> None:
    a = condition_id(load_config(experiment="exp3"))
    assert a == condition_id(load_config(experiment="exp3"))
    assert a.startswith("f3ast_S2_K10_rho0.1_") and len(a.split("_")[-1]) == 8
    assert condition_id(load_config(experiment="exp1")).startswith("baseline_fedavg_S0_K10_")
    assert a != condition_id(load_config(experiment="exp3", overrides=["fl.K=5"]))


def test_resolved_yaml_serializes_identically_and_roundtrips(tmp_path: Path) -> None:
    cfg = load_config(experiment="exp3", overrides=["fl.K=5"])
    first = dump_resolved_yaml(cfg)
    assert first == dump_resolved_yaml(load_config(experiment="exp3", overrides=["fl.K=5"]))
    assert yaml.safe_load(first)["selection"]["f3ast"]["r0"] == pytest.approx(5 / 47)
    path = save_resolved_config(cfg, tmp_path / "run1" / "seed0")
    assert path == resolved_config_path(tmp_path / "run1" / "seed0")
    assert path.name == "config.resolved.yaml" and path.read_text() == first
    back = load_resolved_config(path)
    assert back == cfg and config_hash(back) == config_hash(cfg)
    assert dump_resolved_yaml(back) == first


def test_resolved_config_with_model_size_roundtrips(tmp_path: Path) -> None:
    cfg = load_config().with_model_size(2883)
    path = save_resolved_config(cfg, tmp_path)
    assert load_resolved_config(path).timing.model_size == 4 * 2883


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_every_experiment_loads(name: str) -> None:
    cfg = load_config(experiment=name)
    assert cfg.selection.f3ast.beta == pytest.approx(1 / cfg.fl.T)
    assert name in list_experiments()


def test_experiment_list_is_exactly_the_planned_set() -> None:
    assert sorted(list_experiments()) == sorted(EXPERIMENTS)


@pytest.mark.parametrize("name", FRAGMENTS)
def test_every_fragment_loads_as_overlay(name: str) -> None:
    path = config_dir() / f"{name}.yaml"
    assert path.is_file()
    load_config(config=path)


def test_experiment_contents_are_sensible() -> None:
    exp1 = load_config(experiment="exp1")
    assert (exp1.selection.mechanism, exp1.availability.scenario) == ("baseline_fedavg", "S0")
    for name in ("exp2", "exp3"):
        cfg = load_config(experiment=name)
        assert cfg.selection.mechanism == "f3ast" and cfg.availability.scenario == "S2"
        assert (cfg.fl.K, cfg.selection.floor.rho) == (10, 0.10)
    check1 = load_config(experiment="validation_check1")
    assert check1.fl.K == 47 and check1.selection.mechanism == "baseline_fedavg"
    assert load_config(experiment="validation_check4").selection.floor.rho == 0.0
    assert load_config(experiment="tuning").exp.seeds == [0, 1, 2]


def test_sensitivity_yaml_matches_declared_variants() -> None:
    base = load_config(experiment="exp3")
    for variant, overrides in base.sensitivity.variants.items():
        expected = load_config(
            experiment="exp3", overrides=[f"{k}={v}" for k, v in overrides.items()]
        )
        actual = load_config(experiment=f"sensitivity_{variant}")
        assert actual == expected, variant
        assert config_hash(actual) != config_hash(base)


def test_data_fragment_equals_base_data_section() -> None:
    fragment = yaml.safe_load((config_dir() / "data" / "default.yaml").read_text())
    base = yaml.safe_load((config_dir() / "base.yaml").read_text())
    assert fragment == {"data": base["data"]}


def test_base_yaml_has_every_schema_key() -> None:
    base = yaml.safe_load((config_dir() / "base.yaml").read_text())

    def walk(schema: dict, shipped: dict, prefix: str) -> None:
        for key, value in schema.items():
            assert key in shipped, f"base.yaml lacks {prefix}{key}"
            if isinstance(value, dict) and isinstance(shipped[key], dict) and key not in (
                "year_relabel", "month_misspellings", "variants", "bandit", "tuning_grid",
            ):  # fmt: skip
                walk(value, shipped[key], f"{prefix}{key}.")

    walk(ResolvedConfig().to_dict(), base, "")
