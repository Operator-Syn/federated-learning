"""``ambagai run``: engine choice, run folder, messages and exit statuses (T-ENG-02)."""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import Result
from typer.testing import CliRunner

from ambagai.cli import app
from ambagai.config.schema import ResolvedConfig
from ambagai.engine.flower_adapter import FlowerEngine
from ambagai.engine.launch import build_engine, choose_run_folder
from ambagai.engine.native import NativeEngine
from tests.needs_ray import needs_ray
from tests.small_dataset import data_overrides

EXP1 = Path("configs/experiments/exp1.yaml").resolve()
NATIVE = "engine.name=native"


@pytest.fixture
def run_command(small_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    """Give a function that calls ``ambagai run`` in the small dataset's folder."""
    monkeypatch.chdir(small_dataset)

    def call(*overrides: str) -> Result:
        """Run experiment 1 for three rounds with further ``--set`` values."""
        args = ["run", "--config", str(EXP1), "--seed", "2"]
        for pair in [*data_overrides(small_dataset), "fl.T=3", f"log.dir={tmp_path}", *overrides]:
            args += ["--set", pair]
        return CliRunner().invoke(app, args)

    return call


def test_the_command_writes_the_run_where_the_plan_says(run_command, tmp_path: Path) -> None:  # noqa: ANN001
    """``<log.dir>/exp1/<condition>/seed_2``, named in the output."""
    result = run_command(NATIVE)
    assert result.exit_code == 0, result.output
    (folder,) = tmp_path.glob("exp1/baseline_fedavg_S0_K10_*/seed_2")
    assert (folder / "summary.json").is_file()
    assert str(folder) in result.output and "3 rounds" in result.output
    again = run_command(NATIVE)
    assert again.exit_code == 2 and "never overwritten" in again.output


@pytest.mark.parametrize(
    ("overrides", "status", "needle"),
    [
        (("engine.name=nvflare",), 1, "engine.name=native"),
        ((NATIVE, "selection.e3cs.min_prob=0.5"), 2, "cannot all have that chance"),
        ((NATIVE, "availability.scenario=S4"), 2, "S4_low_tier_p"),
        ((NATIVE, "timing.sigma=2000"), 2, "timing.sigma"),
        ((NATIVE, "labels.upper_ratio=1.3"), 3, "ambagai data build"),
    ],
)
def test_expected_problems_end_as_one_message(
    run_command,  # noqa: ANN001
    tmp_path: Path,
    overrides: tuple[str, ...],
    status: int,
    needle: str,
) -> None:
    """The message says what to change, there is no traceback, and no finished run appears."""
    result = run_command(*overrides)
    assert result.exit_code == status, result.output
    assert needle in result.output and "Traceback" not in result.output
    assert not list(tmp_path.glob("exp1/*/seed_2"))


@needs_ray
def test_the_engine_comes_from_the_config(tmp_path: Path) -> None:
    """Flower without any setting, ``native`` on request, and a message for one not built yet."""
    by_name = {
        name: ResolvedConfig.model_validate({"engine": {"name": name}})
        for name in ("native", "nvflare")
    }
    assert isinstance(build_engine(ResolvedConfig(), tmp_path), FlowerEngine)
    assert isinstance(build_engine(by_name["native"], tmp_path), NativeEngine)
    with pytest.raises(NotImplementedError, match="'nvflare' cannot be used here.*=native"):
        build_engine(by_name["nvflare"], tmp_path)


def test_a_chosen_folder_wins_and_log_dir_may_be_absolute(tmp_path: Path) -> None:
    """``--out-dir`` is used as given; otherwise ``log.dir`` starts at the root unless absolute."""
    config = ResolvedConfig()
    chosen = tmp_path / "mine"
    assert choose_run_folder(config, 1, "exp1", tmp_path, chosen) == chosen
    standard = choose_run_folder(config, 1, "exp1", tmp_path, None)
    assert standard == tmp_path / "runs/exp1" / config.condition_id() / "seed_1"
    # A real absolute path of this system: "/data" is not absolute on Windows.
    elsewhere = tmp_path / "elsewhere"
    config = ResolvedConfig.model_validate({"log": {"dir": str(elsewhere)}})
    path = choose_run_folder(config, 1, "exp1", tmp_path / "root", None)
    assert path.is_relative_to(elsewhere / "exp1")
