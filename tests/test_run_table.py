"""``ambagai results collect``: one row per run, and none is dropped without a word."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from ambagai.cli import app
from ambagai.experiments.completeness import check_completeness
from ambagai.experiments.runner import run_experiment
from ambagai.reporting.run_table import write_run_table
from tests.small_plans import copy_dataset, small_overrides

QUICK = (
    "timing.median_bandwidth=79.1",
    "exp.seeds=[0, 1]",
    "exp3.scenarios=[S0, 'S4@0.1']",
    "model.mlp.hidden=[4, 4]",
)
BY_HAND = ("exp3.adapted.mechanism=f3ast", "exp3.adapted.K=10", "exp3.adapted.rho=0.1")
Small = tuple[Path, list[str]]


@pytest.fixture(scope="module")
def played(small_dataset: Path, tmp_path_factory: pytest.TempPathFactory) -> Small:
    """Small Experiments 1 and 3, run once: the project root and the ``--set`` values."""
    root = copy_dataset(small_dataset, tmp_path_factory.mktemp("collect") / "project")
    changed = small_overrides(small_dataset, *QUICK)
    run_experiment("exp1", root, changed, workers=2)
    run_experiment("exp3", root, [*changed, *BY_HAND], workers=2)
    return root, changed


def collect(root: Path, name: str, overrides: list[str], out: Path) -> tuple[Path, pd.DataFrame]:
    """Write the table of an experiment and read it back."""
    table = write_run_table(out, check_completeness(name, root, overrides))
    assert table is not None
    return table.path, pd.read_parquet(table.path)


def test_every_run_is_one_row_with_its_own_numbers(played: Small, tmp_path: Path) -> None:
    root, changed = played
    path, frame = collect(root, "exp3", [*changed, *BY_HAND], tmp_path)
    assert path == tmp_path / "trial/f3ast_K10_rho0.1/runs.parquet"
    assert len(frame) == 8 == len(frame[["condition_id", "seed"]].drop_duplicates())
    assert frame["is_trial"].all() and set(frame["state"]) == {"finished"}
    for row in frame.to_dict("records"):
        folder = root / f"runs/{row['experiment']}/{row['condition_id']}/seed_{row['seed']}"
        summary = json.loads((folder / "summary.json").read_text())
        assert row["overall_test_ba"] == summary["overall_test_ba"]
        assert row["tier_mean_u.low"] == summary["tier_mean_u"]["low"]
        assert list(row["u"]) == summary["u"]
        assert row["final_model_hash"] == summary["final_model_hash"]


def test_a_row_says_which_settings_the_run_had(played: Small, tmp_path: Path) -> None:
    root, changed = played
    _, frame = collect(root, "exp3", [*changed, *BY_HAND], tmp_path)
    rows = {(row["condition"], row["seed"]): row for row in frame.to_dict("records")}
    baseline, adapted = rows["S4@0.1, baseline", 1], rows["S4@0.1, f3ast", 1]
    assert baseline["experiment"] == "exp1" and adapted["experiment"] == "exp3"
    # The settings name a floor for both, and the baseline has none.
    assert (baseline["selection.floor.rho"], adapted["selection.floor.rho"]) == (0.0, 0.1)
    assert adapted["availability.S4_low_tier_p"] == 0.1 and adapted["fl.K"] == 10


def test_equal_codes_make_a_pair(played: Small, tmp_path: Path) -> None:
    root, changed = played
    _, frame = collect(root, "exp3", [*changed, *BY_HAND], tmp_path)
    by_seed = frame.groupby("seed")
    assert by_seed["timing_code"].nunique().tolist() == [1, 1]
    assert by_seed["first_model_hash"].nunique().tolist() == [1, 1]
    # Two scenarios under each seed.
    assert by_seed["availability_code"].nunique().tolist() == [2, 2]
    assert frame["timing_code"].nunique() == frame["first_model_hash"].nunique() == 2


def test_the_same_runs_give_the_same_bytes_and_name_their_origin(
    played: Small, tmp_path: Path
) -> None:
    root, changed = played
    first, _ = collect(root, "exp1", changed, tmp_path / "one")
    second, _ = collect(root, "exp1", changed, tmp_path / "two")
    assert first.read_bytes() == second.read_bytes()
    meta = json.loads(first.with_name("runs.meta.json").read_text())
    assert meta["trial"] is True and len(meta["runs"]) == 4


def test_a_missing_and_a_damaged_run_are_named(
    played: Small, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = copy_dataset(played[0], tmp_path / "project")
    gone, damaged, *_ = sorted(root.glob("runs/exp1/*/seed_*"))
    shutil.rmtree(gone)
    (damaged / "rounds.parquet").write_bytes(b"cut off")
    monkeypatch.chdir(root)
    options = [part for one in played[1] for part in ("--set", one)]
    result = CliRunner().invoke(app, ["results", "collect", "exp1", *options])
    assert result.exit_code == 0, result.output
    assert "missing: S0: seed 0" in result.output and "damaged: S0: seed 1" in result.output
    assert "2 of 4 planned runs" in result.output
    path = root / "results/exp1/trial/runs.parquet"
    assert len(pd.read_parquet(path)) == 2
    reasons = json.loads(path.with_name("runs.meta.json").read_text())["why_trial"]
    assert any(reason.startswith("missing: S0") for reason in reasons)


def test_without_any_run_there_is_no_table(
    played: Small, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    options = [part for one in played[1] for part in ("--set", one)]
    result = CliRunner().invoke(app, ["results", "collect", "exp1", *options])
    assert result.exit_code == 3 and "4 missing" in result.output
    assert not list(tmp_path.rglob("runs.parquet"))
