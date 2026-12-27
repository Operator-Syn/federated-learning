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
    (["exp", "exp3"], "M6"),
    (["exp", "sensitivity_surge13", "--dry-run"], "M8"),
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


def test_exp_lists_its_runs_without_starting_one(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["exp", "tuning", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "324" in result.output and "lstm 16, window 6" in result.output
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("args", "status", "needle"),
    [
        (["exp", "nope"], 2, "unknown experiment"),
        (["exp", "exp1", "--set", "timing.median_bandwidth=1.0"], 4, "tuning --freeze"),
        (["exp", "tuning", "--freeze", "--set", "fl.T=5"], 2, "--freeze does not go"),
        (["exp", "tuning", "--workers", "0"], 2, "workers"),
        (["exp", "tuning", "--set", "fl.Kk=4"], 2, "unknown config key"),
    ],
)
def test_exp_says_why_it_does_not_start(
    args: list[str], status: int, needle: str, tmp_path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, args)
    assert result.exit_code == status, result.output
    assert needle in " ".join(result.output.split()) and "Traceback" not in result.output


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


# The id is put together while it runs, so that it is in no line of the program itself.
CRASH = """
from ambagai import cli

def crash(*_):
    station = "BHS" + str(13)
    raise RuntimeError("nobody planned for this")

cli._resolve = crash
cli.main()
"""


def test_a_crash_shows_where_it_happened_but_no_values() -> None:
    """A bug keeps its traceback. The values around it can hold the stations' ids."""
    done = subprocess.run(
        [sys.executable, "-c", CRASH, "config", "show"], capture_output=True, text=True, check=False
    )
    assert done.returncode == 1
    assert "nobody planned for this" in done.stderr and "crash" in done.stderr
    assert "BHS13" not in done.stdout + done.stderr
