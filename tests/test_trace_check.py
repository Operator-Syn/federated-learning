"""``trace_results``: an output whose runs nobody knows, or that the guide forgets, never passes."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from ambagai.trace.archive import archive_runs
from ambagai.trace.check import TraceResult, trace_results
from ambagai.trace.check_text import describe_trace
from ambagai.trace.run_index import Whereabouts
from tests.small_archive import GUIDE, add_run, add_table, forget_hashes, named_run, small_project


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """One run, one table and the guide."""
    return small_project(tmp_path)


def trace(root: Path, trials: bool = False) -> TraceResult:
    """Trace the results of a project."""
    return trace_results(root, root / "results", trials)


def problems(root: Path) -> list[str]:
    """Everything that is wrong with the only output that has a problem."""
    [broken] = trace(root).broken
    return broken.problems


def test_a_table_with_its_run_passes(project: Path) -> None:
    result = trace(project)
    assert result.passed and result.runs == {Whereabouts.here: 1}
    assert describe_trace(result)[-1] == "passed: every table and figure leads back to its runs"


def test_the_list_is_enough_when_the_runs_are_elsewhere(project: Path) -> None:
    """So a clone without the run folders can be checked too."""
    archive_runs(project, project / "results")
    shutil.rmtree(project / "runs")
    (project / "results/run-summaries/exp1.zip").unlink()
    result = trace(project)
    assert result.passed and result.runs == {Whereabouts.listed: 1}


def test_a_run_counts_once_when_a_file_leaves_out_its_model(project: Path) -> None:
    """The choice of Experiment 2 names the settings of its runs and not their models."""
    table = add_table(project, replace(named_run(), final_model_hash=""), name="T-new")
    result = trace(project)
    assert table.exists() and len(result.outputs) == 2
    assert result.runs == {Whereabouts.here: 1}


def test_a_run_that_is_named_only_without_its_model_still_counts(tmp_path: Path) -> None:
    add_run(tmp_path)
    add_table(tmp_path, replace(named_run(), final_model_hash=""))
    (tmp_path / "results/README.md").write_text(GUIDE, encoding="utf-8")
    assert trace(tmp_path).runs == {Whereabouts.here: 1}


def test_files_from_before_the_hashes_get_one_line_with_the_command(project: Path) -> None:
    """Not the same sentence for each of them, which hides what is really wrong."""
    row = "| `T-new` | `exp1/tables` | a | b | c | `ambagai data report` |\n"
    (project / "results/README.md").write_text(GUIDE + row, encoding="utf-8")
    forget_hashes(add_table(project, named_run(), name="T-new"))
    forget_hashes(project / "results/exp1/tables/T-exp1.csv")
    lines = describe_trace(trace(project))
    assert len(lines) == 3 and lines[-1] == "the trace check did NOT pass"
    assert lines[1].startswith("2 outputs are from before the files had hashes")
    assert "Make them again: ambagai results all, ambagai data report." in lines[1]


def test_a_file_from_before_the_hashes_still_names_its_other_problems(project: Path) -> None:
    forget_hashes(add_table(project, named_run("nobody"), name="T-exp1"))
    lines = describe_trace(trace(project))
    assert lines[1] == "exp1/tables/T-exp1: 1 problems" and "neither its folder" in lines[2]
    assert lines[3].startswith("1 outputs are from before")


def test_a_run_that_nobody_has_does_not_pass(project: Path) -> None:
    shutil.rmtree(project / "runs")
    assert "neither its folder nor a list has it" in problems(project)[0]
    assert describe_trace(trace(project))[-1] == "the trace check did NOT pass"


@pytest.mark.parametrize("field", ["config_hash", "final_model_hash"])
def test_another_run_with_the_same_name_does_not_pass(project: Path, field: str) -> None:
    [path] = project.glob("runs/*/*/*/summary.json")
    path.write_text(json.dumps(json.loads(path.read_text(encoding="utf-8")) | {field: "other"}))
    [problem] = problems(project)
    assert Whereabouts.another.value in problem and f"{field} of the run in exp1" in problem


def test_an_output_that_the_guide_forgets_does_not_pass(project: Path) -> None:
    add_table(project, named_run(), name="T-new")
    assert problems(project) == ["the guide, results/README.md, has no row for it"]


def test_an_output_that_is_missing_is_named_with_its_command(project: Path) -> None:
    row = "| `F-1` | `exp1/figures` | a | b | c | `ambagai results report` |\n"
    (project / "results/README.md").write_text(GUIDE + row, encoding="utf-8")
    result = trace(project)
    assert result.is_sound and not result.passed
    lines = describe_trace(result)
    assert "  exp1/figures/F-1: ambagai results report" in lines
    assert lines[-1].endswith("NOT complete")


def test_an_archive_that_changed_does_not_pass(project: Path) -> None:
    archive_runs(project, project / "results")
    path = project / "results/run-summaries/exp1.zip"
    path.write_bytes(path.read_bytes() + b"x")
    result = trace(project)
    assert result.damaged_archives == ["exp1.zip"] and not result.passed


def test_a_summary_that_changed_after_it_was_listed_does_not_pass(project: Path) -> None:
    """The hashes of the settings and of the model do not tell, because both stay the same."""
    archive_runs(project, project / "results")
    [path] = project.glob("runs/*/*/*/summary.json")
    path.write_text(path.read_text(encoding="utf-8").replace("0.3", "0.9"), encoding="utf-8")
    result = trace(project)
    assert result.changed_summaries == [path.parent.relative_to(project / "runs").as_posix()]
    assert not result.passed and result.changed_summaries[0] in "\n".join(describe_trace(result))


def test_another_run_in_the_folder_is_named_when_a_list_has_the_right_one(project: Path) -> None:
    archive_runs(project, project / "results")
    [path] = project.glob("runs/*/*/*/summary.json")
    path.write_text(path.read_text(encoding="utf-8").replace("model of", "other"), encoding="utf-8")
    result = trace(project)
    assert result.runs == {Whereabouts.listed: 1} and len(result.doubles) == 1
    lines = "\n".join(describe_trace(result))
    assert result.passed and result.changed_summaries == []
    assert "1 runs count as listed" in lines and "final_model_hash of the run in exp1" in lines


def test_a_trial_passes_only_as_a_small_version(tmp_path: Path) -> None:
    """Tau comes from the full runs, so a small version is not asked for it."""
    add_run(tmp_path)
    add_table(tmp_path, named_run(), folder="exp1/trial/tables", trial=True)
    row = "| `tau` | `.` | a | b | c | `ambagai results all` |\n"
    (tmp_path / "results/README.md").write_text(GUIDE + row, encoding="utf-8")
    assert not trace(tmp_path).passed
    lines = describe_trace(trace(tmp_path, trials=True))
    assert "to know: only the full runs give tau" in lines
    assert lines[-1].startswith("passed as a small version only") and "no result" in lines[-1]


def test_no_results_do_not_pass(tmp_path: Path) -> None:
    (tmp_path / "results").mkdir()
    (tmp_path / "results/README.md").write_text(GUIDE, encoding="utf-8")
    result = trace(tmp_path)
    assert not result.passed and describe_trace(result)[0] == "there are no results yet"
