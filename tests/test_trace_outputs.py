"""Every table, figure and handed-on file is found, with the runs it names and what is wrong."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ambagai.trace.outputs import Output, find_outputs
from tests.small_archive import CONDITION, add_table, named_run


def found(root: Path, trials: bool = False) -> dict[str, Output]:
    """Every output of a project by its place."""
    return {one.place: one for one in find_outputs(root / "results", trials)}


def test_a_table_is_found_with_its_files_and_runs(tmp_path: Path) -> None:
    add_table(tmp_path, named_run(seed=0), named_run(seed=1))
    [table] = found(tmp_path).values()
    assert (table.place, table.files) == ("exp1/tables/T-exp1", ("T-exp1.csv", "T-exp1.md"))
    assert table.runs == (named_run(seed=0), named_run(seed=1))
    assert not table.is_trial and not table.problems


def test_nothing_is_found_where_nothing_is(tmp_path: Path) -> None:
    assert found(tmp_path) == {}


@pytest.mark.parametrize("lost", ["T-exp1.csv", "T-exp1.md"])
def test_a_missing_file_of_a_table_is_a_problem(tmp_path: Path, lost: str) -> None:
    (add_table(tmp_path, named_run()).parent / lost).unlink()
    assert found(tmp_path)["exp1/tables/T-exp1"].problems == (f"{lost} is missing",)


@pytest.mark.parametrize("changed", ["T-exp1.csv", "T-exp1.md"])
def test_a_number_that_was_changed_by_hand_is_noticed(tmp_path: Path, changed: str) -> None:
    """In every table, also in those that no command compares with its runs."""
    path = add_table(tmp_path, named_run()).parent / changed
    path.write_text(path.read_text(encoding="utf-8").replace("0.704", "0.740"), encoding="utf-8")
    problems = found(tmp_path)["exp1/tables/T-exp1"].problems
    assert problems == (f"{changed} was changed after it was written",)


def test_the_line_ends_of_windows_are_no_change(tmp_path: Path) -> None:
    """Git for Windows writes them when it checks a table out."""
    path = add_table(tmp_path, named_run())
    # On Windows the table was written with them already, so they are taken off first.
    unix = path.read_bytes().replace(b"\r\n", b"\n")
    for text in (unix, unix.replace(b"\n", b"\r\n")):
        path.write_bytes(text)
        assert not found(tmp_path)["exp1/tables/T-exp1"].problems


def test_a_record_without_hashes_is_a_problem(tmp_path: Path) -> None:
    """It is from before January 2, 2027, and a changed number in its table would go unnoticed."""
    meta = add_table(tmp_path, named_run()).with_suffix(".meta.json")
    record = json.loads(meta.read_text(encoding="utf-8"))
    del record["files"]
    meta.write_text(json.dumps(record), encoding="utf-8")
    assert "make it again" in found(tmp_path)["exp1/tables/T-exp1"].problems[0]


def test_a_figure_needs_both_pictures(tmp_path: Path) -> None:
    add_table(tmp_path, named_run(), folder="exp1/figures", name="F-1")
    problems = found(tmp_path)["exp1/figures/F-1"].problems
    assert problems == ("F-1.png is missing", "F-1.pdf is missing")


def test_a_table_without_a_record_is_a_problem(tmp_path: Path) -> None:
    add_table(tmp_path, named_run()).with_suffix(".meta.json").unlink()
    [table] = found(tmp_path).values()
    assert table.files == ("T-exp1.csv", "T-exp1.md")
    assert "nothing says which runs it comes from" in table.problems[0]


@pytest.mark.parametrize("text", ["{", "[]", "{}", '{"title": "x", "trial": [], "runs": [1]}'])
def test_a_damaged_record_is_a_problem_and_no_crash(tmp_path: Path, text: str) -> None:
    add_table(tmp_path, named_run()).with_suffix(".meta.json").write_text(text, encoding="utf-8")
    assert "cannot be read" in found(tmp_path)["exp1/tables/T-exp1"].problems[0]


def test_a_table_that_names_no_run_is_a_problem(tmp_path: Path) -> None:
    add_table(tmp_path)
    assert "names neither a run" in found(tmp_path)["exp1/tables/T-exp1"].problems[0]


@pytest.mark.parametrize(
    ("key", "made_from"), [("data", "the prepared data"), ("drawn", "a drawing of its own")]
)
def test_an_output_can_come_from_something_else(tmp_path: Path, key: str, made_from: str) -> None:
    meta = add_table(tmp_path).with_suffix(".meta.json")
    meta.write_text(
        json.dumps(json.loads(meta.read_text(encoding="utf-8")) | {key: {"seed": 0}}),
        encoding="utf-8",
    )
    table = found(tmp_path)["exp1/tables/T-exp1"]
    assert (table.without_runs, table.problems) == (made_from, ())


def test_trials_are_left_out_unless_asked_for(tmp_path: Path) -> None:
    add_table(
        tmp_path, named_run(), folder="exp3/trial/rbcs_f_K10/tables", name="T-exp3", trial=True
    )
    assert found(tmp_path) == {}
    [trial] = found(tmp_path, trials=True).values()
    assert trial.is_trial and trial.meant_folder == "exp3/tables"


def test_the_trial_of_a_check_is_known_by_its_name(tmp_path: Path) -> None:
    add_table(tmp_path, named_run(), folder="validation", name="check1_trial", trial=True)
    assert found(tmp_path) == {}
    [trial] = found(tmp_path, trials=True).values()
    assert trial.meant_name == "check1" and not trial.problems


def test_a_trial_among_the_results_is_a_problem(tmp_path: Path) -> None:
    """A reader goes by the folder, so a trial there would pass for a result."""
    add_table(tmp_path, named_run(), trial=True)
    assert "it is a trial" in found(tmp_path)["exp1/tables/T-exp1"].problems[0]


def test_logs_are_no_outputs(tmp_path: Path) -> None:
    (tmp_path / "results/exp1/logs/one/tables").mkdir(parents=True)
    (tmp_path / "results/exp1/logs/one/tables/log.txt").write_text("x", encoding="utf-8")
    assert found(tmp_path) == {}


def test_a_handed_on_file_names_its_runs_itself(tmp_path: Path) -> None:
    """``tau.json`` has the condition once, with all of its seeds."""
    (tmp_path / "results").mkdir()
    source = {"condition_id": CONDITION, "config_hash": "c", "seeds": [0, 1]}
    (tmp_path / "results/tau.json").write_text(json.dumps({"tau": 0.6, "source": source}))
    tau = found(tmp_path)["tau"]
    assert [str(run.name) for run in tau.runs] == [f"{CONDITION}/seed_0", f"{CONDITION}/seed_1"]
    assert not tau.problems


def test_a_handed_on_file_without_runs_is_a_problem(tmp_path: Path) -> None:
    (tmp_path / "results").mkdir()
    (tmp_path / "results/tau.json").write_text('{"tau": 0.6}', encoding="utf-8")
    assert found(tmp_path)["tau"].problems == ("names no run",)


def test_the_choice_of_a_trial_stands_for_the_one_of_the_study(tmp_path: Path) -> None:
    """It lies with the trial, and the real one directly in ``results/``."""
    (tmp_path / "results/exp2/trial").mkdir(parents=True)
    source = {"condition_id": CONDITION, "config_hash": "c", "seeds": [0]}
    choice = json.dumps({"trial": True, "chosen": source})
    (tmp_path / "results/exp2/trial/exp2_choice.json").write_text(choice, encoding="utf-8")
    assert found(tmp_path) == {}
    [trial] = found(tmp_path, trials=True).values()
    assert trial.is_trial and (trial.meant_folder, trial.problems) == (".", ())
