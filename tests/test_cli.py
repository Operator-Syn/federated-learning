"""Command line: help lists everything, config show works, stubs fail loudly (T-CLI-01).

``data build`` and ``data report`` are implemented at M1; their tests are in
``tests/test_data_pipeline.py``.
"""

from __future__ import annotations

import subprocess
import sys

import pytest
import yaml
from typer.testing import CliRunner

from ambagai.cli import app
from ambagai.config.schema import ResolvedConfig

runner = CliRunner()

HELP_COMMANDS = {
    (): ["config", "data", "run", "exp", "results", "validate"],
    ("config",): ["show"],
    ("data",): ["build", "report"],
    ("results",): ["check", "collect", "report"],
    ("validate",): ["check1", "check2", "check3", "check4"],
}


@pytest.mark.parametrize(("group", "names"), list(HELP_COMMANDS.items()))
def test_help_lists_commands(group: tuple[str, ...], names: list[str]) -> None:
    result = runner.invoke(app, [*group, "--help"])
    assert result.exit_code == 0
    for name in names:
        assert name in result.output


def test_config_show_prints_valid_yaml_with_derived_values() -> None:
    result = runner.invoke(app, ["config", "show", "--experiment", "exp1"])
    assert result.exit_code == 0, result.output
    data = yaml.safe_load(result.stdout)
    cfg = ResolvedConfig.model_validate(data)  # no unknown keys, all valid
    assert cfg.selection.mechanism == "baseline_fedavg" and cfg.availability.scenario == "S0"
    assert data["selection"]["f3ast"]["beta"] == pytest.approx(1 / 150)
    assert data["selection"]["f3ast"]["r0"] == pytest.approx(10 / 47)
    assert set(data) == set(ResolvedConfig.model_fields)


def test_config_show_applies_config_and_repeated_set(tmp_path) -> None:
    overlay = tmp_path / "o.yaml"
    overlay.write_text("fl: {T: 100}\n")
    result = runner.invoke(
        app,
        [
            "config",
            "show",
            "-e",
            "exp3",
            "-c",
            str(overlay),
            "--set",
            "fl.K=5",
            "--set",
            "fl.T=200",
        ],
    )
    assert result.exit_code == 0, result.output
    data = yaml.safe_load(result.stdout)
    assert data["fl"]["K"] == 5 and data["fl"]["T"] == 200
    assert data["selection"]["f3ast"]["beta"] == pytest.approx(1 / 200)
    assert data["selection"]["f3ast"]["r0"] == pytest.approx(5 / 47)


def test_config_show_json_format() -> None:
    result = runner.invoke(app, ["config", "show", "--format", "json"])
    assert result.exit_code == 0
    import json

    assert json.loads(result.stdout)["fl"]["K"] == 10


def test_config_show_json_keeps_stored_rho_for_baseline() -> None:
    result = runner.invoke(app, ["config", "show", "--experiment", "exp1", "--format", "json"])
    assert result.exit_code == 0
    import json

    data = json.loads(result.stdout)
    assert data["selection"]["mechanism"] == "baseline_fedavg"
    assert data["selection"]["floor"]["rho"] == 0.10


@pytest.mark.parametrize(
    ("args", "needle"),
    [
        (["config", "show", "--set", "fl.K=48"], "fl.K"),
        (["config", "show", "--set", "fl.Kk=4"], "unknown config key"),
        (["config", "show", "--set", "selection.mechanism=fedprox"], "baseline_fedavg, f3ast"),
        (["config", "show", "--experiment", "nope"], "unknown experiment"),
        (["config", "show", "--set", "oops"], "key=value"),
    ],
)
def test_invalid_config_is_a_clear_usage_error(args: list[str], needle: str) -> None:
    result = runner.invoke(app, args)
    assert result.exit_code == 2
    assert needle in result.output
    assert "Traceback" not in result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)


STUBS = [
    (["run", "--config", "configs/experiments/exp1.yaml", "--seed", "3"], "M3"),
    (["exp", "exp1"], "M4"),
    (["exp", "sensitivity_surge13", "--dry-run"], "M4"),
    (["results", "check"], "M4"),
    (["results", "collect", "participation", "balanced_accuracy"], "M4"),
    (["results", "report"], "M6"),
    (["validate", "check1"], "M4"),
    (["validate", "check2"], "M4"),
    (["validate", "check3", "--seed", "1"], "M5"),
    (["validate", "check4"], "M5"),
]


@pytest.mark.parametrize(("args", "milestone"), STUBS)
def test_unimplemented_commands_fail_loudly(args: list[str], milestone: str) -> None:
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert "not implemented yet" in result.output and milestone in result.output
    assert "Traceback" not in result.output


def test_stub_validates_its_config_first() -> None:
    result = runner.invoke(app, ["data", "build", "--set", "fl.K=0"])
    assert result.exit_code == 2 and "fl.K" in result.output


def test_run_requires_config_and_seed() -> None:
    assert runner.invoke(app, ["run", "--seed", "1"]).exit_code == 2
    assert runner.invoke(app, ["run", "--config", "x.yaml"]).exit_code == 2


def test_console_script_module_entry() -> None:
    done = subprocess.run(
        [sys.executable, "-m", "ambagai.cli", "config", "show", "--experiment", "exp1"],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    assert yaml.safe_load(done.stdout)["selection"]["mechanism"] == "baseline_fedavg"
