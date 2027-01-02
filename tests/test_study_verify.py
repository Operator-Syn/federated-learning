"""``ambagai results verify``: a number that the runs do not give never passes for a result."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
from click.testing import Result
from typer.testing import CliRunner

from ambagai.cli import app
from ambagai.config.changes import flat_settings
from ambagai.config.loader import load_config
from ambagai.experiments.catalog import find_experiment
from ambagai.experiments.freeze import FROZEN_BY_RUNS, decision_entry
from ambagai.logging.read_events import Event, read_events
from ambagai.reporting import exp1_tables
from ambagai.study import origin_check
from ambagai.study.remake import remake_study
from tests.small_plans import copy_dataset
from tests.small_study import draw_nothing, enter_study

T_EXP1 = "results/exp1/tables/T-exp1.csv"


def record_as_clean(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every run one of a clean checkout, and the settings of today the frozen ones.

    The runs of the tests come from whatever the developer is changing just now.

    Args:
        root: the project, entered already.
        monkeypatch: undoes what is not inside the project.
    """
    for path in root.glob("runs/*/*/*/provenance.json"):
        change(path, git={"commit": "c0", "dirty": False})
    monkeypatch.setattr(origin_check, "code_version", lambda source: {"commit": "", "dirty": False})
    monkeypatch.setattr(origin_check, "_OWN_CONFIGS", root / "configs")
    today = flat_settings(load_config().to_dict())
    settings = {key: today[key] for key in FROZEN_BY_RUNS}
    title = find_experiment("tuning").decision_title
    (root / "docs").mkdir()
    entry = decision_entry(title, settings, ["- **Why:** it won."])
    (root / "docs/decisions.md").write_text(f"# Decisions\n\n{entry}", encoding="utf-8")


def change(path: Path, **fields: object) -> None:
    """Give some fields of a JSON file another value."""
    path.write_text(json.dumps(json.loads(path.read_text(encoding="utf-8")) | fields))


@pytest.fixture
def study(finished_study: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A copy of the finished study with everything in order, entered as the current folder."""
    root = copy_dataset(finished_study, tmp_path / "project")
    enter_study(root, monkeypatch)
    record_as_clean(root, monkeypatch)
    return root


@pytest.fixture
def quick(study: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The same with a single point as every figure."""
    draw_nothing(monkeypatch, study)
    return study


def verify() -> Result:
    """Give the command."""
    return CliRunner().invoke(app, ["results", "verify"])


def newest_events(root: Path) -> list[Event]:
    """What the newest log of the results holds."""
    newest = max((root / "results/logs").iterdir(), key=lambda path: path.stat().st_mtime_ns)
    return read_events(newest / "events.jsonl")


def test_results_that_match_their_runs_pass(study: Path) -> None:
    """With the real figures, and without a change in the folder that was checked."""
    files = [path for path in (study / "results").rglob("*") if path.is_file()]
    before = {path: path.read_bytes() for path in files if "logs" not in path.parts}
    result = verify()
    assert result.exit_code == 0, result.output
    assert "all the same" in result.output
    assert "a clean checkout, with the frozen settings" in result.output
    assert "passed: the results of Experiments 1 to 3 match their runs" in result.output
    files = [path for path in (study / "results").rglob("*") if path.is_file()]
    assert before == {path: path.read_bytes() for path in files if "logs" not in path.parts}
    events = {event["event"]: event["data"] for event in newest_events(study)}
    assert events["results_verified"]["passed"]
    assert sum(events["numbers_counted_again"]["values"].values()) == 117
    assert len(events["results_compared"]["values"]) == len(before)


def test_a_changed_number_is_found_twice(quick: Path) -> None:
    """Once beside the table made again, once beside the mean of the summaries."""
    table = pd.read_csv(quick / T_EXP1, dtype=str)
    right = table.loc[0, "Test BA"]
    table.loc[0, "Test BA"] = "0.987"
    table.to_csv(quick / T_EXP1, index=False, lineterminator="\n")
    result = verify()
    assert result.exit_code == 6
    assert "exp1/tables/T-exp1.csv: row 1 (S0, 2" in result.output
    assert f"Test BA: '0.987', and the runs give '{right}'" in result.output
    assert "exp1/tables/T-exp1.csv, counted again: S0, Test BA: '0.987'" in result.output
    assert "the check did NOT pass" in result.output
    [found, _] = [e["data"] for e in newest_events(quick) if e["event"] == "results_differ"]
    assert found["file"] == "exp1/tables/T-exp1.csv" and len(found["differences"]) == 1


def test_a_mistake_in_the_code_of_a_table_is_found(
    quick: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The table made again has the same mistake, so only the second count can see it."""
    measures = exp1_tables._measures
    monkeypatch.setattr(
        exp1_tables,
        "_measures",
        lambda target: measures(target) | {"Test BA": lambda run: run["lowest10_mean_ba"]},
    )
    remake_study(quick, quick / "results")
    result = verify()
    assert result.exit_code == 6
    assert "T-exp1.csv, counted again: S0, Test BA" in result.output
    assert "T-exp1.csv: row" not in result.output


def test_what_one_experiment_hands_to_the_next_is_checked(quick: Path) -> None:
    (quick / "results/exp2_choice.json").unlink()
    (quick / "results/exp1/tables/T-old.csv").write_text("a\n1\n")
    change(quick / "results/tau.json", tau=0.9)
    result = verify()
    assert result.exit_code == 6
    assert "tau.json: tau: 0.9, and the runs give" in result.output
    assert "tau.json, counted again: tau: 0.9" in result.output
    assert "exp2_choice.json: is missing" in result.output
    assert "exp1/tables/T-old.csv: no run gives this file" in result.output
    # Without the choice nothing says what Experiment 3 compares.
    assert "exp3: NOT checked" in result.output


def test_an_experiment_without_its_runs_is_named_and_the_others_are_checked(quick: Path) -> None:
    """Experiment 3 then reads the stored choice, which is the one its tables were made with."""
    shutil.rmtree(quick / "runs/exp2")
    result = verify()
    assert result.exit_code == 5
    assert "exp2: NOT checked, exp2: 0 of 2 runs are finished" in result.output
    assert "all the same" in result.output and "exp3: NOT" not in result.output


def test_runs_that_no_commit_can_repeat_do_not_pass(quick: Path) -> None:
    for path in quick.glob("runs/*/*/*/provenance.json"):
        change(path, git={"commit": "c0", "dirty": True})
    result = verify()
    assert result.exit_code == 4
    assert "all the same" in result.output
    assert "14 runs were made while files were changed that are in no commit" in result.output
    assert "don't use these numbers for the thesis" in result.output


def test_settings_that_are_not_the_frozen_ones_do_not_pass(quick: Path) -> None:
    path = quick / "docs/decisions.md"
    path.write_text(path.read_text(encoding="utf-8").replace("train.lr: ", "train.lr: 1"))
    result = verify()
    assert result.exit_code == 4
    assert "train.lr is 0.01, and docs/decisions.md has it fixed at 10.01" in result.output
