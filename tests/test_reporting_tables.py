"""The three files of a result table, and the mark of a trial."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from ambagai.logging.finished_run import FinishedRun, open_run
from ambagai.reporting.tables import format_value, write_table
from tests.made_up_run import baseline_config, do_run

FRAME = pd.DataFrame(
    {"scenario": ["S0", "S2"], "ba": [2 / 3, None], "stations": [0, 9], "text": ["0.10", "a | b"]}
)


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> FinishedRun:
    """One finished made-up run."""
    return open_run(do_run(tmp_path_factory.mktemp("runs") / "seed_3", baseline_config(), 3))


@pytest.mark.parametrize(
    ("value", "text"),
    [(0.1, "0.100"), (2 / 3, "0.667"), (9, "9"), (None, "n/a"), (float("nan"), "n/a"), ("x", "x")],
)
def test_how_a_value_is_shown(value: object, text: str) -> None:
    """Three decimals, whole numbers as they are, and a missing value in words."""
    assert format_value(value) == text


def test_the_files_of_a_table(run: FinishedRun, tmp_path: Path) -> None:
    """All digits in the CSV, three decimals in the Markdown, and the run in the meta file."""
    path = write_table(tmp_path / "new/tables", "t_x", FRAME, "T-x Title", [run], notes=["A note."])
    assert {item.name for item in path.parent.iterdir()} == {"t_x.csv", "t_x.md", "t_x.meta.json"}
    back = pd.read_csv(path.with_name("t_x.csv"))
    assert back["ba"].iloc[0] == 2 / 3 and pd.isna(back["ba"].iloc[1])
    assert list(back) == list(FRAME)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "# T-x Title" and lines[-1] == "A note."
    assert [cell.strip() for cell in lines[4].split("|")][1:4] == ["S0", "0.667", "0"]
    assert "| 0.10 " in lines[4] and "n/a" in lines[5]
    meta = json.loads(path.with_name("t_x.meta.json").read_text())
    assert (meta["title"], meta["trial"], meta["why_trial"]) == ("T-x Title", False, [])
    assert meta["runs"] == [
        {
            "condition_id": run.condition_id,
            "seed": 3,
            "engine": "flower",
            "config_hash": run.config_hash,
            "final_model_hash": run.summary["final_model_hash"],
            "has_skipped_trainings": False,
        }
    ]
    assert set(meta["code"]) == {"commit", "dirty"}


def test_a_trial_is_marked_in_every_file(run: FinishedRun, tmp_path: Path) -> None:
    """Each file can be passed on alone, so each one has to say it."""
    path = write_table(tmp_path, "t_x", FRAME, "T-x", [run], why_trial=["1 of 10 seeds"])
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# TRIAL, NOT A RESULT: T-x\n") and "- 1 of 10 seeds" in text
    assert pd.read_csv(tmp_path / "t_x.csv")["status"].tolist() == ["trial", "trial"]
    assert json.loads((tmp_path / "t_x.meta.json").read_text())["trial"] is True
    assert "status" not in FRAME.columns


def test_the_same_table_gives_the_same_bytes(run: FinishedRun, tmp_path: Path) -> None:
    """No time and no path is in any of the files, and a second write replaces the first."""
    for place in ("a", "b", "b"):
        write_table(tmp_path / place, "t_x", FRAME, "T-x", [run])
    for file in (tmp_path / "a").iterdir():
        assert file.read_bytes() == (tmp_path / "b" / file.name).read_bytes()
        assert str(tmp_path) not in file.read_text(encoding="utf-8")
