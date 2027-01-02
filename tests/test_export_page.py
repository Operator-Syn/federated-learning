"""``ambagai results export``: every table and figure on one page, as the reports wrote them."""

from __future__ import annotations

import base64
import re
import shutil
from pathlib import Path

import pytest
from click.testing import Result
from typer.testing import CliRunner

from ambagai.cli import app
from ambagai.export.page import caption_text, table
from ambagai.export.shown_table import ShownTable, ShownTableError, read_shown_table
from ambagai.export.thesis_page import PAGE, TRIAL_PAGE, export_page
from ambagai.reporting.origin import TRIAL_MARK
from tests.small_archive import (
    GUIDE,
    add_table,
    forget_hashes,
    keep_hashes,
    named_run,
    small_project,
)

ROOT = Path(__file__).resolve().parents[1]
TABLE = """# T-exp1: the baseline in each scenario

| Scenario   | Test BA       |
|:-----------|:--------------|
| S0         | 0.704 ± 0.012 |
| S4@0.1     | n/a           |

Each number is the mean.
It has **an interval** & more.

Made with `flower`.
"""


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A project with one table in the form the reports write, entered as the current folder."""
    monkeypatch.chdir(tmp_path)
    small_project(tmp_path)
    (tmp_path / "results/exp1/tables/T-exp1.md").write_text(TABLE, encoding="utf-8")
    keep_hashes(tmp_path / "results/exp1/tables/T-exp1.csv")
    return tmp_path


def export(*options: str) -> Result:
    """Give the command."""
    return CliRunner().invoke(app, ["results", "export", *options])


def read_page(root: Path, name: str = PAGE) -> str:
    """Read the page that was written."""
    return (root / "results" / name).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------- reading a table
def test_a_table_is_read_as_it_was_written(project: Path) -> None:
    shown = read_shown_table(project / "results/exp1/tables/T-exp1.md")
    assert shown.columns == ["Scenario", "Test BA"]
    assert shown.rows == [["S0", "0.704 ± 0.012"], ["S4@0.1", "n/a"]]
    assert shown.notes == [
        "Each number is the mean. It has **an interval** & more.", "Made with `flower`.",
    ]  # fmt: skip


@pytest.mark.parametrize(
    ("text", "problem"), [("# Title\n", "no table"), ("| a | b |\n|:--|:--|\n| 1 |\n", "2 cells")]
)
def test_a_damaged_table_is_an_error(tmp_path: Path, text: str, problem: str) -> None:
    path = tmp_path / "T-x.md"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ShownTableError, match=problem):
        read_shown_table(path)


# ----------------------------------------------------------------------------------------- the look
@pytest.mark.parametrize(("columns", "points"), [(4, 12), (8, 10), (16, 9)])
def test_a_wide_table_has_smaller_letters(columns: int, points: int) -> None:
    """The look is in every cell, so it is not lost when the table is copied."""
    written = table(ShownTable(["a"] * columns, [["1"] * columns], []))
    cells = re.findall(r"<t[hd] style=\"([^\"]+)\"", written)
    assert len(cells) == 2 * columns
    assert all(f"font-size: {points}pt" in look and "1pt solid" in look for look in cells)


def tables_in(written: str) -> list[str]:
    """Cut the tables out of a page, as somebody does who copies only them."""
    return re.findall(r"<table.*?</table>", written, flags=re.DOTALL)


def test_the_mark_of_a_trial_is_a_row_across_the_table() -> None:
    """Only the table comes along when it is copied, so the mark has to be inside."""
    shown = ShownTable(["a", "b", "c"], [["1", "2", "3"]], [])
    [first, *others] = re.findall(r"<tr>.*?</tr>", table(shown, is_trial=True))
    assert 'colspan="3"' in first and TRIAL_MARK in first and "1pt solid" in first
    assert others == re.findall(r"<tr>.*?</tr>", table(shown))
    assert TRIAL_MARK not in table(shown)


def test_a_caption_has_no_name_of_a_file() -> None:
    assert caption_text("T-exp1: the baseline") == "The baseline"
    assert caption_text("Validation curves: all seeds") == "Validation curves: all seeds"


# ----------------------------------------------------------------------------------------- the page
def test_the_page_has_the_table_below_its_question(project: Path) -> None:
    """With its caption above it, and the file and the measure for whoever copies it."""
    result = export()
    assert result.exit_code == 0, result.output
    assert "1 tables and 0 figures on one page" in result.output
    written = read_page(project)
    parts = [
        "RQ3: how the baseline does",
        "exp1/tables/T-exp1",
        "BA, Eq 3.18",
        "Table __.",
        "0.704 ±",
    ]
    places = [written.index(part) for part in parts]
    assert places == sorted(places)
    assert "<b>an interval</b> &amp; more" in written and TRIAL_MARK not in written


def test_the_page_is_the_same_every_time(project: Path) -> None:
    export_page(project / "results")
    before = read_page(project)
    export_page(project / "results")
    assert read_page(project) == before


def test_trials_are_marked_and_on_a_page_of_their_own(project: Path) -> None:
    """A trial never stands among results, also not here."""
    path = add_table(project, named_run(), folder="exp1/trial/tables", trial=True)
    path.with_suffix(".md").write_text(TABLE.replace("0.704", "0.111"), encoding="utf-8")
    keep_hashes(path)
    assert export().exit_code == 0 and export("--trial").exit_code == 0
    assert "0.111" not in read_page(project)
    trial = read_page(project, TRIAL_PAGE)
    assert "0.704" not in trial and f"{TRIAL_MARK}.</span> Table __." in trial
    assert [TRIAL_MARK in one for one in tables_in(trial)] == [True]


def test_what_has_a_problem_stays_out_and_is_named(project: Path) -> None:
    add_table(project, named_run(), name="T-new")
    result = export()
    assert result.exit_code == 5
    assert "left out: exp1/tables/T-new: the guide has no row for it" in result.output
    assert "T-new" not in read_page(project)


def test_tables_from_before_the_hashes_get_one_line(project: Path) -> None:
    """With the command that makes them again, and not the same sentence for each."""
    for table_file in (project / "results").rglob("*.csv"):
        forget_hashes(table_file)
    result = export()
    assert result.exit_code == 5
    [line] = [one for one in result.output.splitlines() if one.startswith("left out:")]
    assert "1 outputs are from before" in line and "ambagai results all" in line


def test_an_empty_results_folder_is_unfinished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "results").mkdir()
    (tmp_path / "results/README.md").write_text(GUIDE, encoding="utf-8")
    assert export().exit_code == 5


def test_a_finished_study_is_on_the_page_whole(finished_study: Path, tmp_path: Path) -> None:
    """Every table and every figure, and each picture is part of the page."""
    results = tmp_path / "results"
    shutil.copytree(finished_study / "results", results)
    shutil.copy(ROOT / "results/README.md", results)
    done = export_page(results)
    written = done.path.read_text(encoding="utf-8")
    pictures = re.findall(r'<img src="data:image/png;base64,([^"]+)"', written)
    assert done.left_out == {} and done.tables == written.count("<table") > 5
    assert done.figures == len(pictures) > 5
    stored = {path.read_bytes() for path in results.glob("exp*/figures/*.png")}
    assert {base64.b64decode(picture) for picture in pictures} == stored
