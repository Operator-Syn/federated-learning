"""Two result files compared place by place: what counts as the same, and how a difference reads."""

from __future__ import annotations

import io
import json
import zlib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from matplotlib import image

from ambagai.study.compare import compare_folders
from ambagai.study.file_values import is_same, read_csv, read_json, read_pdf

TABLE = "status,Scenario,Tier,Test BA,p\ntrial,S0,low,0.71,0.5\ntrial,S2,low,0.683,\n"
COLOURS = np.linspace(0, 1, 4 * 5 * 3).reshape(4, 5, 3)


def picture(colours: np.ndarray, compress_level: int = 6) -> bytes:
    """A PNG of a few points."""
    buffer = io.BytesIO()
    image.imsave(buffer, colours, format="png", pil_kwargs={"compress_level": compress_level})
    return buffer.getvalue()


def drawing(text: bytes, level: int = 6) -> bytes:
    """Something with the parts of a PDF that count here: a start and one packed stream."""
    return b"%PDF-1.4\n1 0 obj\nstream\n" + zlib.compress(text, level) + b"\nendstream\nendobj\n"


@pytest.fixture
def both(tmp_path: Path) -> tuple[Path, Path]:
    """Two equal result folders with a file of every kind."""
    contents = {
        "tau.json": b'{"tau": 0.63, "seeds": [0, 1]}',
        "exp1/tables/T-exp1.csv": TABLE.encode(),
        "exp1/tables/T-exp1.md": b"# T-exp1\n\n| S0 | 0.710 |\n",
        "exp1/figures/F-1.png": picture(COLOURS),
        "exp1/figures/F-1.pdf": drawing(b"0 0 m 1 1 l"),
    }
    for name in ("stored", "made"):
        for file, content in contents.items():
            path = tmp_path / name / file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    return tmp_path / "stored", tmp_path / "made"


def differences(both: tuple[Path, Path]) -> list[str]:
    """Compare the two folders and return every difference as a line."""
    stored, made = both
    files = [path.relative_to(made).as_posix() for path in made.rglob("*") if path.is_file()]
    return [str(one) for check in compare_folders(stored, made, files) for one in check.differences]


def replace(both: tuple[Path, Path], file: str, old: str, new: str) -> None:
    """Change some text in the stored folder."""
    path = both[0] / file
    path.write_text(path.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")


def test_equal_folders_have_no_difference(both: tuple[Path, Path]) -> None:
    assert differences(both) == []


@pytest.mark.parametrize(
    ("file", "old", "new", "said"),
    [
        (
            "exp1/tables/T-exp1.csv", "0.683", "0.693",
            "row 2 (S2, low), Test BA: '0.693', and the runs give '0.683'",
        ),
        (
            "exp1/tables/T-exp1.csv", "trial,S2,low,0.683,\n", "",
            "row 2 (S2, low), Test BA: missing, and the runs give '0.683'",
        ),
        ("exp1/tables/T-exp1.md", "0.710", "0.720", "line 3: '| S0 | 0.720 |', and the runs give"),
        ("tau.json", "0.63", "0.64", "tau: 0.64, and the runs give 0.63"),
        ("tau.json", "[0, 1]", "[0, 1, 2]", "seeds.2: 2, and the runs give nothing"),
        ("tau.json", "}", "", "tau.json cannot be read"),
    ],
)  # fmt: skip
def test_a_difference_says_where_it_is(
    both: tuple[Path, Path], file: str, old: str, new: str, said: str
) -> None:
    replace(both, file, old, new)
    assert any(line.startswith(f"{file}: ") and said in line for line in differences(both))


def test_a_row_is_named_by_the_words_it_begins_with() -> None:
    """A verdict further on is no part of its name."""
    table = b"Scenario,Difference,Result\nS0,-0.0312,cannot decide\n"
    assert list(read_csv(table))[0] == "row 1 (S0), Scenario"


def test_a_missing_file_and_one_too_many_are_named(both: tuple[Path, Path]) -> None:
    (both[0] / "tau.json").unlink()
    (both[0] / "exp1/tables/T-old.csv").write_text(TABLE)
    # Beside the folders of a report lie logs and trials, which are nobody's business here.
    (both[0] / "exp1/trial").mkdir()
    (both[0] / "exp1/trial/T-exp1.csv").write_text("anything")
    assert differences(both) == [
        "tau.json: is missing",
        "exp1/tables/T-old.csv: no run gives this file",
    ]


@pytest.mark.parametrize(
    ("file", "packed", "changed"),
    [
        ("F-1.png", lambda: picture(COLOURS, 1), lambda: picture(COLOURS[::-1])),
        ("F-1.pdf", lambda: drawing(b"0 0 m 1 1 l", 1), lambda: drawing(b"0 0 m 1 2 l")),
    ],
)
def test_a_figure_is_compared_by_what_it_shows(
    both: tuple[Path, Path],
    file: str,
    packed: Callable[[], bytes],
    changed: Callable[[], bytes],
) -> None:
    """Another system may pack the same picture into other bytes."""
    path = both[0] / "exp1/figures" / file
    before = path.read_bytes()
    path.write_bytes(packed())
    assert path.read_bytes() != before and differences(both) == []
    path.write_bytes(changed())
    assert len(differences(both)) == 1
    path.write_bytes(before[:20])
    assert len(differences(both)) == 1


def test_the_version_of_the_code_is_no_difference() -> None:
    """Storing the results makes a commit, so it can never be the one in the files."""
    record = {"title": "T", "code": {"commit": "a", "dirty": False}, "runs": [{"seed": 0}]}
    assert read_json(json.dumps(record).encode()) == {"title": "T", "runs.0.seed": 0}


def test_something_else_with_the_name_of_a_pdf_is_noticed() -> None:
    with pytest.raises(ValueError, match="PDF"):
        read_pdf(b"<html>")


@pytest.mark.parametrize(
    ("one", "other", "same"),
    [
        ("0.1", "0.10", True),
        ("0.7017143999861586", "0.7017143999861587", True),
        ("0.7017143", "0.7017144", False),
        ("0.0", "1e-12", False),
        ("0.0", "1e-17", True),
        ("", "0", False),
        ("nan", "nan", True),
        ("yes", "no", False),
        (True, 1, True),
        (None, 0, False),
        ([], [], True),
    ],
)
def test_what_counts_as_the_same_value(one: object, other: object, same: bool) -> None:
    assert is_same(one, other) is same
