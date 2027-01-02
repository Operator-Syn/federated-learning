"""The guide, ``results/README.md``: it is read strictly, and the real one names every output."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pytest

from ambagai.trace.guide import GuideError, GuideRow, find_row, read_guide, rows_without_output
from ambagai.trace.outputs import Output, find_outputs
from tests.small_archive import GUIDE

ROOT = Path(__file__).resolve().parents[1]
REAL = read_guide(ROOT / "results")


def guide_of(folder: Path, text: str) -> list[GuideRow]:
    """Read a guide with this text."""
    (folder / "README.md").write_text(text, encoding="utf-8")
    return read_guide(folder)


def test_a_row_is_read_with_the_heading_above_it(tmp_path: Path) -> None:
    [row] = guide_of(tmp_path, GUIDE)
    assert (row.question, row.output, row.folder) == (
        "RQ3: how the baseline does", "T-exp1", "exp1/tables",
    )  # fmt: skip
    assert row.command == "ambagai results all"


def test_another_table_of_the_page_is_no_part_of_the_guide(tmp_path: Path) -> None:
    assert len(guide_of(tmp_path, GUIDE + "\n| Name | Is |\n|---|---|\n| a | b |\n")) == 1


def test_a_missing_guide_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(GuideError, match="is missing"):
        read_guide(tmp_path)


def test_a_page_without_the_table_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(GuideError, match="no table with the columns"):
        guide_of(tmp_path, "# Guide\n")


@pytest.mark.parametrize("row", ["| `T-x` | `exp1/tables` |", "| `T-x` | `a` | | b | c | d |"])
def test_a_row_that_is_not_filled_is_an_error(tmp_path: Path, row: str) -> None:
    with pytest.raises(GuideError, match="needs 6 filled cells"):
        guide_of(tmp_path, GUIDE + row + "\n")


def test_one_row_can_stand_for_several_folders() -> None:
    row = GuideRow("q", "T-exp3", "sensitivity_*/tables", "s", "m", "o", "c")
    assert row.is_about(Output("T-exp3", "sensitivity_low_k/trial/x/tables", ()))
    assert not row.is_about(Output("T-exp3", "exp3/tables", ()))


# ------------------------------------------------------------------------------------ the real one
def test_every_output_of_a_finished_study_has_a_row(finished_study: Path) -> None:
    """What the reports write and the guide forgets would leave a reader alone with it."""
    outputs = find_outputs(finished_study / "results")
    assert len(outputs) > 15
    assert [one.place for one in outputs if find_row(REAL, one) is None] == []


def test_every_table_and_figure_of_the_experiments_in_the_guide_exists(
    finished_study: Path,
) -> None:
    """A row for something that no command writes would be waited for in vain."""
    missing = rows_without_output(REAL, find_outputs(finished_study / "results"))
    of_experiments = [row for row in missing if row.folder.startswith("exp")]
    assert of_experiments == []


def rows_of_chapter_16() -> dict[str, str]:
    """The table of every research question in chapter 16: the start of each row with the row."""
    text = (ROOT / "docs/plan/16-traceability.md").read_text(encoding="utf-8")
    table = text.split("## Every research question in detail")[1].split("\n## ")[0]
    lines = [line for line in table.splitlines() if line.startswith("| ")]
    return {line.split("|")[1].strip(): line for line in lines}


def test_every_output_has_its_row_in_chapter_16() -> None:
    """The line below each heading leads to a row there, and that row names the outputs (#104)."""
    text = (ROOT / "results/README.md").read_text(encoding="utf-8")
    below = {part.split("\n")[0]: part for part in text.split("\n## ")}
    known = rows_of_chapter_16()
    missing = []
    for row in REAL:
        [named] = re.findall(r"In chapter 16: \[([^\]]+)\]", below[row.question])
        [there] = [line for start, line in known.items() if start.startswith(named)]
        # The data tables have other names as files: T-data-1 is t_data_1_dataset_summary.
        name = next(iter(re.findall(r"T-data-\d", row.shows)), row.output)
        # The whole name: T-exp1 is not there only because T-exp1-tiers is.
        if not re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", there):
            missing.append(row.output)
    assert missing == []


def test_no_output_stands_in_the_guide_twice() -> None:
    counts = Counter((row.folder, row.output) for row in REAL)
    assert [key for key, count in counts.items() if count > 1] == []


def test_every_settings_file_in_the_guide_exists() -> None:
    """A row leads a reader to the settings, so a renamed file must not be left in it."""
    named = {name for row in REAL for name in re.findall(r"configs/[\w./]+\.yaml", row.origin)}
    assert len(named) > 5
    assert [name for name in sorted(named) if not (ROOT / name).is_file()] == []


def test_the_data_tables_and_every_check_have_a_row() -> None:
    """They are not in a finished study, which only has the experiments."""
    source = (ROOT / "src/ambagai/data/report.py").read_text(encoding="utf-8")
    tables = {row.output for row in REAL if row.folder == "tables"}
    assert len(tables) == 3 and all(f'"{name}"' in source for name in tables)
    checks = {row.output for row in REAL if row.folder == "validation"}
    assert checks == {"check1", "check2", "check3", "check4"}


@pytest.mark.parametrize("question", ["RQ1", "RQ2", "RQ3", "RQ4", "RQ5"])
def test_every_research_question_has_its_outputs(question: str) -> None:
    assert any(row.question.startswith(question) for row in REAL)
