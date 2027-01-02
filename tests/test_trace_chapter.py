"""Following the numbers of a text: which ones count as results, and where each of them is found."""

from __future__ import annotations

from pathlib import Path

import pytest

from ambagai.trace.chapter import ChapterError, ChapterResult, only_from, trace_chapter
from ambagai.trace.check_text import describe_chapter
from ambagai.trace.outputs import find_outputs
from ambagai.trace.quoted import quoted_numbers
from tests.small_archive import add_table, named_run

VALUES = "Scenario,Test BA,Difference,Share,Rounds\nS0,0.70449,-0.0145,0.9961,2533.4\n"


def texts_of(line: str) -> list[str]:
    """The numbers of a line that can be results, as they are written."""
    return [one.text for one in quoted_numbers(line)[0]]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A project with one table."""
    add_table(tmp_path, named_run(), values=VALUES)
    return tmp_path


def trace(root: Path, text: str) -> ChapterResult:
    """Trace a text against the results of a project."""
    path = root / "chapter.txt"
    path.write_text(text, encoding="utf-8")
    return trace_chapter(path, root / "results", find_outputs(root / "results"))


# --------------------------------------------------------------------------------- which numbers
@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("BA rose from 0.704 to .71 (-0.5)", ["0.704", ".71", "-0.5"]),
        ("2,533 units, or 99.6% and 12 percent", ["2,533", "99.6%", "12 percent"]),
        ("a fall of \u22120.014", ["\u22120.014"]),
        ("0.704 \u00b1 0.012", ["0.704", "0.012"]),
    ],
)
def test_numbers_are_read_as_they_are_written(line: str, expected: list[str]) -> None:
    assert texts_of(line) == expected


@pytest.mark.parametrize(
    ("line", "kind"),
    [
        ("see Table 5.1", "numbers of tables, sections and the like"),
        ("(Equation 3.20)", "numbers of tables, sections and the like"),
        ("on January 2", "dates"),
        ("Ribero et al. (2023)", "years"),
        ("5.1 Baseline under load", "numbers of headings"),
    ],
)
def test_other_numbers_are_left_out_and_counted(line: str, kind: str) -> None:
    numbers, left_out = quoted_numbers(line)
    assert numbers == [] and left_out == {kind: 1}


def test_a_list_of_tables_is_left_out_whole() -> None:
    assert texts_of("Tables 5.1, 5.2 and 5.3 show 0.7") == ["0.7"]


def test_names_with_digits_are_no_numbers() -> None:
    assert texts_of("S2, K10, F3AST, S4@0.1 and 3.5.4") == []


# --------------------------------------------------------------------------------- where they are
@pytest.mark.parametrize(
    "quoted", ["0.704", "0.70", "0.7", "70.4%", "0.015", "0.014", "99.6%", "2,533", "0.012"]
)
def test_a_rounded_number_is_found(root: Path, quoted: str) -> None:
    """Also without its sign, as a percentage, and when only the table for readers has it."""
    result = trace(root, f"It was {quoted} there.")
    assert [one.number.text for one in result.found] == [quoted] and not result.not_found


@pytest.mark.parametrize("wrong", ["0.705", "0.71", "70.5%", "2,534.0"])
def test_a_number_that_was_typed_wrongly_is_not_found(root: Path, wrong: str) -> None:
    result = trace(root, f"Line one.\nIt was {wrong} there.")
    [lost] = result.not_found
    assert (lost.number.text, lost.number.line) == (wrong, 2)
    assert describe_chapter(result)[-1] == "not every number of the text leads back to a result"


def test_the_place_says_the_table_the_row_and_the_column(root: Path) -> None:
    [number] = trace(root, "It was 0.7045.").found
    assert number.places[0].text == "exp1/tables/T-exp1.csv: row 1 (S0), Test BA"


def test_a_setting_of_the_study_is_found_too(root: Path) -> None:
    """A results chapter repeats some of them, such as the learning rate."""
    [number] = trace(root, "The learning rate was 0.01.").found
    assert any(place.file == "configs/base.yaml" for place in number.places)


def test_a_whole_number_that_no_result_has_is_for_a_person(root: Path) -> None:
    result = trace(root, "There were 8123 reasons.")
    assert [one.number.text for one in result.by_hand] == ["8123"] and not result.not_found
    assert "look at them yourself" in "\n".join(describe_chapter(result))


def test_a_text_without_numbers_says_so(root: Path) -> None:
    assert describe_chapter(trace(root, "Nothing here."))[-1].startswith("the text has no number")


def test_a_word_file_is_refused_with_what_to_do(root: Path) -> None:
    path = root / "chapter.docx"
    path.write_bytes(b"PK\x03\x04\x00\xff")
    with pytest.raises(ChapterError, match=r"Plain text \(\.txt\)"):
        trace_chapter(path, root / "results", [])


def test_a_missing_text_is_an_error(root: Path) -> None:
    with pytest.raises(ChapterError, match="cannot be read"):
        trace_chapter(root / "no.txt", root / "results", [])


# ---------------------------------------------------------------------------- how much a find says
def test_it_says_how_little_a_find_proves(tmp_path: Path) -> None:
    """A typing mistake that another cell happens to have is found as well."""
    rows = "\n".join(f"{number / 1000:.3f}" for number in range(500, 750))
    add_table(tmp_path, named_run(), values=f"Test BA\n{rows}\n")
    result = trace(tmp_path, "It was 0.740, typed for 0.704.")
    assert not result.not_found
    # The settings have a few such numbers too, and the table for readers has one.
    assert 0.25 <= result.by_chance < 0.3
    warning = describe_chapter(result)[-2]
    assert "can still be wrong" in warning and f"{result.by_chance:.0%}" in warning


def test_a_text_can_say_which_table_it_is_about(tmp_path: Path) -> None:
    """A number of another table is then not found, although the results have it."""
    add_table(tmp_path, named_run(), values="Test BA\n0.7045\n")
    other = add_table(tmp_path, named_run(), folder="exp2/tables", name="T-exp2")
    other.write_text("Test BA\n0.8145\n", encoding="utf-8")
    outputs = find_outputs(tmp_path / "results")
    assert [one.name for one in only_from(outputs, ["T-exp2"])] == ["T-exp2"]
    assert [one.name for one in only_from(outputs, ["exp1/tables/T-exp1"])] == ["T-exp1"]
    assert only_from(outputs, []) == outputs
    with pytest.raises(ChapterError, match="no output is called T-exp9"):
        only_from(outputs, ["T-exp1", "T-exp9"])


def test_a_place_in_the_sweep_has_its_scenario(tmp_path: Path) -> None:
    add_table(tmp_path, named_run(), values="Scenario,Test BA\nS4@0.1,0.69151\n")
    [number] = trace(tmp_path, "It was 0.692.").found
    assert number.places[0].text == "exp1/tables/T-exp1.csv: row 1 (S4@0.1), Test BA"
