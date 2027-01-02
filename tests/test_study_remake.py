"""``ambagai results all``: every result of the study again, from nothing but the runs."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from click.testing import Result
from typer.testing import CliRunner

from ambagai.cli import app
from ambagai.logging.read_events import Event, read_events
from tests.small_plans import BY_HAND, copy_dataset
from tests.small_study import draw_nothing, enter_study

Small = tuple[Path, list[str]]
TABLES = {
    "exp1": ["T-exp1", "T-exp1-paired", "T-exp1-tiers"],
    "exp2": ["T-exp2", "T-exp2-best"],
    "exp3": ["T-exp3", "T-exp3-measures", "T-exp3-tiers", "T-exp3-verdict"],
}


@pytest.fixture
def study(finished_study: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A copy of the finished study that a test may break, entered as the current folder.

    Its pictures are not drawn again, which would take most of the time here.
    """
    root = copy_dataset(finished_study, tmp_path / "project")
    enter_study(root, monkeypatch)
    draw_nothing(monkeypatch)
    return root


def remake(*options: str) -> Result:
    """Give the command."""
    return CliRunner().invoke(app, ["results", "all", *options])


def tables(root: Path) -> dict[str, list[str]]:
    """The tables that are results, by experiment."""
    return {
        name: sorted(path.stem for path in (root / f"results/{name}/tables").glob("*.csv"))
        for name in TABLES
    }


def remade_events(root: Path) -> list[Event]:
    """What the newest log says about each experiment."""
    newest = max((root / "results/logs").iterdir())
    events = read_events(newest / "events.jsonl")
    return [event["data"] for event in events if event["event"] == "experiment_remade"]


def test_everything_is_made_from_the_runs_alone(study: Path) -> None:
    """Experiment 3 gets its mechanism and its tau from the two files written just before."""
    shutil.rmtree(study / "results")
    result = remake()
    assert result.exit_code == 0, result.output
    assert tables(study) == TABLES
    assert not list(study.glob("results/*/trial"))
    tau = json.loads((study / "results/tau.json").read_text())
    assert tau["seeds"] == [0, 1]
    chosen = json.loads((study / "results/exp2_choice.json").read_text())
    assert not chosen["trial"] and chosen["settings"]["selection.mechanism"] == "f3ast"
    text = (study / "results/exp3/tables/T-exp3.md").read_text(encoding="utf-8")
    assert f"tau is {tau['tau']:.3f}" in text and "chosen by Experiment 2" in text
    assert "was made again from the full sets" in result.output
    assert [event["state"] for event in remade_events(study)] == ["complete"] * 3


def test_it_writes_what_each_experiment_writes_by_itself(
    finished_study: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One way to a number: the same bytes, whichever command asked for it."""
    enter_study(finished_study, monkeypatch)
    again = tmp_path / "exp3"
    options = ["--experiment", "exp3", "--out-dir", str(again)]
    assert CliRunner().invoke(app, ["results", "report", *options]).exit_code == 0
    written = [path for path in again.rglob("*") if path.parent.name in ("tables", "figures")]
    assert len(written) == 27
    for path in written:
        stored = finished_study / "results/exp3" / path.relative_to(again)
        assert stored.read_bytes() == path.read_bytes(), path.name


def test_missing_runs_are_named_with_what_they_leave_open(study: Path) -> None:
    """The others are made, and what was there before stays."""
    before = (study / "results/tau.json").read_bytes()
    shutil.rmtree(study / "runs/exp1")
    (study / "results/exp2/tables/T-exp2.csv").unlink()
    result = remake()
    assert result.exit_code == 5
    assert "exp1: not made" in result.output and "left open: RQ3, tau" in result.output
    assert "to do: missing runs: run `ambagai exp exp1` again" in result.output
    assert "exp3: not made" in result.output and "left open: RQ5" in result.output
    assert (study / "results/tau.json").read_bytes() == before
    assert tables(study) == TABLES


def test_some_missing_runs_make_a_trial(study: Path) -> None:
    [folder] = study.glob("runs/exp1/*_S2_*/seed_1")
    shutil.rmtree(folder)
    shutil.rmtree(study / "results")
    result = remake()
    assert result.exit_code == 5
    assert "exp1: made from the 5 runs there are, as a trial" in result.output
    assert "only a trial from before is written over" in result.output
    assert not (study / "results/tau.json").exists()
    assert tables(study) == {**TABLES, "exp1": [], "exp3": []}
    states = {event["experiment"]: event["state"] for event in remade_events(study)}
    assert states == {"exp1": "not finished", "exp2": "complete", "exp3": "not finished"}


def test_damaged_runs_stop_only_their_own_experiment(study: Path) -> None:
    [summary] = study.glob("runs/exp2/*/seed_0/summary.json")
    summary.write_text("{")
    (study / "results/exp2_choice.json").unlink()
    result = remake()
    assert result.exit_code == 3
    assert "exp2: NOT made, its runs cannot be used" in result.output
    assert "exp1: made again from all 6 runs" in result.output
    # Nothing chose for Experiment 3, and the message says both ways to go on.
    assert "exp3: not made" in result.output and "exp2_choice.json does not exist" in result.output


def test_a_small_version_is_never_called_a_result(
    small_experiments: Small, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With ``--set`` the same values go to all three, and everything lands in the trial folders."""
    root = copy_dataset(small_experiments[0], tmp_path / "project")
    shutil.rmtree(root / "results")
    monkeypatch.chdir(root)
    draw_nothing(monkeypatch)
    settings = [*small_experiments[1], *BY_HAND]
    result = remake(*[part for one in settings for part in ("--set", one)])
    assert result.exit_code == 5
    assert "exp1: made again from 6 runs, as a small version and no result" in result.output
    assert "exp2: not made" in result.output
    assert "exp3: made again from 12 runs, as a small version" in result.output
    assert tables(root) == {"exp1": [], "exp2": [], "exp3": []}
    assert (root / "results/exp3/trial/f3ast_K10_rho0.1/tables/T-exp3.csv").is_file()
