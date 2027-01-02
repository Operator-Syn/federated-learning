"""Where the runs come from: a clean checkout, one version of the code, the frozen settings."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from ambagai.logging.finished_run import FinishedRun
from ambagai.study import origin_check
from ambagai.study.origin_check import check_origin
from tests.made_up_results import PROVENANCE, made_up_run

REPOSITORY = Path(__file__).resolve().parents[1]


def run_from(seed: int, commit: str | None = "c0", dirty: bool | None = False) -> FinishedRun:
    """A made-up run of the baseline from one commit."""
    run = made_up_run("S0", seed)
    run.__dict__["provenance"] = PROVENANCE | {"git": {"commit": commit, "dirty": dirty}}
    return run


@pytest.fixture(autouse=True)
def clean_today(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let this checkout be a clean one, whatever the developer is changing."""
    monkeypatch.setattr(origin_check, "code_version", lambda source: {"commit": "", "dirty": False})


def test_the_settings_of_this_repository_are_the_frozen_ones() -> None:
    """What the tuning and the pilot chose is still in base.yaml, as docs/decisions.md has it."""
    origin = check_origin([run_from(0), run_from(1)], REPOSITORY)
    assert origin.is_clean and not origin.remarks
    assert set(origin.frozen) >= {"model.name", "train.lr", "timing.median_bandwidth", "fl.T"}
    assert origin.runs == 2 and origin.commits == {"c0": 2}


@pytest.mark.parametrize(
    ("bad", "doubt"),
    [
        ({"dirty": True}, "were made while files were changed that are in no commit"),
        ({"commit": None, "dirty": None}, "do not say which commit they come from"),
    ],
)
def test_every_kind_of_unclean_run_is_named(bad: dict[str, Any], doubt: str) -> None:
    runs = [run_from(0), *(run_from(seed, **bad) for seed in range(1, 6))]
    [found] = check_origin(runs, REPOSITORY).doubts
    assert found.startswith(f"5 runs {doubt}: {runs[1].condition_id}/seed_1")
    assert found.endswith("and 2 more")


def test_settings_that_are_in_no_commit_are_a_doubt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(origin_check, "code_version", lambda source: {"commit": "", "dirty": True})
    [found] = check_origin([run_from(0)], REPOSITORY).doubts
    assert "not those of a commit" in found


def test_settings_from_another_folder_are_a_doubt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(origin_check, "_OWN_CONFIGS", tmp_path)
    [found] = check_origin([run_from(0)], REPOSITORY).doubts
    assert "not from the repository's configs/" in found


def test_without_the_decision_log_nothing_says_what_was_fixed(tmp_path: Path) -> None:
    [found] = check_origin([run_from(0)], tmp_path).doubts
    assert found == "docs/decisions.md does not say which settings were fixed"


@pytest.mark.parametrize(
    ("changed", "said"),
    [
        (lambda *_: [], "no file that can change a run differs between them"),
        (lambda *_: ["src/ambagai/a.py"], "1 files that can change a run differ between them"),
        (lambda *_: None, "this clone does not have all of these commits"),
    ],
)
def test_several_commits_are_a_remark_and_no_doubt(
    monkeypatch: pytest.MonkeyPatch, changed: Callable[..., list[str] | None], said: str
) -> None:
    """The tables warn of it as well. Committing results between two experiments changes no code."""
    monkeypatch.setattr(origin_check, "changed_code", changed)
    origin = check_origin([run_from(0, "c0"), run_from(1, "c1")], REPOSITORY)
    assert origin.is_clean
    assert origin.remarks[0] == "the runs come from 2 versions of the code (1 and 1 runs)"
    assert said in origin.remarks[1]
