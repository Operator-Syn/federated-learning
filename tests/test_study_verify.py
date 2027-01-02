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
from ambagai.study import code_versions, origin_check
from ambagai.study.remake import remake_study
from tests.small_plans import copy_dataset
from tests.small_study import draw_nothing, enter_study

T_EXP1 = "results/exp1/tables/T-exp1.csv"
MATCH_AND_NO_PASS = (
    "the numbers match their runs, but where the runs come from is not in order: "
    "the check did NOT pass"
)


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


def run_experiment_3_later(root: Path) -> None:
    """Let Experiment 3 come from another commit, and make the results again, which mention it."""
    for path in root.glob("runs/exp3/*/*/provenance.json"):
        change(path, git={"commit": "c1", "dirty": False})
    remake_study(root, root / "results")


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


def last_line(result: Result) -> str:
    """What a reader sees who looks only at the end; below it is only the place of the log."""
    return [line for line in result.stdout.splitlines() if not line.startswith("log: ")][-1]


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
    assert last_line(result) == "the check did NOT pass"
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


def test_the_lowest_participation_is_the_one_of_the_worst_seed(quick: Path) -> None:
    """Experiment 2 promises it in every run, so the second count takes no mean either."""
    for path in quick.glob("runs/exp2/*/seed_*/summary.json"):
        change(path, min_u=0.3 if path.parent.name == "seed_0" else 0.1)
    remake_study(quick, quick / "results")
    table = pd.read_csv(quick / "results/exp2/tables/T-exp2.csv")
    assert table["Lowest u"].tolist() == [0.1]
    assert "T-exp2.csv" not in verify().output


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
    assert last_line(result) == "the check did NOT pass"
    assert "all the same" in result.output and "exp3: NOT" not in result.output


def test_runs_that_no_commit_can_repeat_do_not_pass(quick: Path) -> None:
    for path in quick.glob("runs/*/*/*/provenance.json"):
        change(path, git={"commit": "c0", "dirty": True})
    result = verify()
    assert result.exit_code == 4
    assert "all the same" in result.output
    assert "14 runs were made while files were changed that are in no commit" in result.output
    assert "don't use these numbers for the thesis" in result.output
    assert last_line(result) == MATCH_AND_NO_PASS


def test_settings_that_are_not_the_frozen_ones_do_not_pass(quick: Path) -> None:
    path = quick / "docs/decisions.md"
    path.write_text(path.read_text(encoding="utf-8").replace("train.lr: ", "train.lr: 1"))
    result = verify()
    assert result.exit_code == 4
    assert "train.lr is 0.01, and docs/decisions.md has it fixed at 10.01" in result.output


def test_experiments_from_different_code_do_not_pass(
    quick: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Somebody pulled before Experiment 3. The numbers match, and it is not one checkout."""
    files = [f"src/ambagai/part_{number:02}.py" for number in range(12)]
    monkeypatch.setattr(code_versions, "changed_code", lambda *_: files)
    run_experiment_3_later(quick)
    result = verify()
    assert result.exit_code == 4
    assert "all the same" in result.output
    assert "a clean checkout" not in result.output and "passed" not in result.output
    assert "the runs come from 2 versions of the code" in result.output
    assert "c0 ran exp1 (" in result.output and "c1 ran exp3 (" in result.output
    assert "differs: src/ambagai/part_09.py" in result.output
    assert (
        "part_10" not in result.output and "    and 2 more files, all in the log" in result.output
    )
    assert "When the runs come from different versions" in result.output
    assert last_line(result) == MATCH_AND_NO_PASS
    [found] = [e["data"] for e in newest_events(quick) if e["event"] == "runs_origin_checked"]
    assert found["changed_code"] == files and set(found["commits"]) == {"c0", "c1"}


def test_results_that_were_committed_in_between_pass(
    quick: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(code_versions, "changed_code", lambda *_: [])
    run_experiment_3_later(quick)
    result = verify()
    assert result.exit_code == 0, result.output
    assert "to know: the runs come from 2 commits, and no file that can change" in result.output


def test_a_figure_that_no_run_gives_is_found(quick: Path) -> None:
    (quick / "results/exp1/figures/F-old.png").write_bytes(b"")
    result = verify()
    assert result.exit_code == 6
    assert "exp1/figures/F-old.png: no run gives this file" in result.output


def test_the_stored_tau_stands_in_for_the_runs_of_experiment_1(quick: Path) -> None:
    """Experiment 3's times to tau were measured with it, and can't be made without it."""
    # With another K than 10, Experiment 3 has a baseline of its own and needs no run of these.
    for folder in (quick / "runs/exp1").glob("baseline_*"):
        folder.rename(quick / "runs/exp3" / folder.name)
    result = verify()
    assert result.exit_code == 5, result.output
    assert "exp1: NOT checked" in result.output and "exp3: NOT" not in result.output
    [found] = [e["data"] for e in newest_events(quick) if e["event"] == "tau_times"]
    assert found["tau"] == json.loads((quick / "results/tau.json").read_text())["tau"]


def test_a_small_version_names_the_full_results_beside_it(quick: Path) -> None:
    """They look like results, and its check says nothing about them."""
    settings = ["exp.seeds=[0]"]
    remake_study(quick, quick / "results", settings)
    result = CliRunner().invoke(app, ["results", "verify", "--set", settings[0]])
    assert "NOT looked at, because these are files of full sets" in result.output
    tables = list((quick / "results/exp1/tables").iterdir())
    assert "  results/tau.json\n" in result.output
    assert f"  results/exp1/tables/ ({len(tables)} files)\n" in result.output
    [found] = [e["data"] for e in newest_events(quick) if e["event"] == "results_verified"]
    assert "exp1/tables/T-exp1.csv" in found["not_looked_at"]
