"""Where the runs come from: a clean checkout, one version of the code, the frozen settings."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ambagai.logging.finished_run import FinishedRun
from ambagai.study import code_versions, origin_check
from ambagai.study.origin_check import check_origin
from tests.made_up_results import PROVENANCE, MadeUpRun, made_up_run

REPOSITORY = Path(__file__).resolve().parents[1]


def run_from(
    seed: int, commit: str | None = "c0", dirty: bool | None = False, experiment: str = "exp1"
) -> FinishedRun:
    """A made-up run of the baseline from one commit, in the folder of an experiment."""
    made_up = made_up_run("S0", seed)
    run = MadeUpRun(Path("runs", experiment, "baseline_S0", f"seed_{seed}"), made_up.summary)
    run.__dict__.update(made_up.__dict__ | {"folder": run.folder})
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
    assert origin.runs == 2 and origin.versions.runs == {"c0": {"exp1": 2}}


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


def give_changed(monkeypatch: pytest.MonkeyPatch, *answers: list[str] | None) -> None:
    """Let git name these files, one list for each pair of commits that it is asked about."""
    left = iter(answers)
    monkeypatch.setattr(code_versions, "changed_code", lambda *_: next(left))


def test_commits_with_the_same_code_are_a_remark_and_no_doubt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Committing the results between two experiments changes no code."""
    give_changed(monkeypatch, [])
    origin = check_origin([run_from(0, "c0"), run_from(1, "c1")], REPOSITORY)
    assert origin.is_clean and origin.versions.is_one
    assert origin.remarks == [
        "the runs come from 2 commits, and no file that can change a run differs between them"
    ]


def test_runs_from_different_code_are_a_doubt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each version is named with its experiments, and each file once."""
    give_changed(monkeypatch, ["uv.lock", "configs/base.yaml"], ["uv.lock"])
    one, two, three = "a" * 40, "b" * 40, "c" * 40
    runs = [
        run_from(0, one),
        run_from(1, one),
        run_from(0, one, experiment="exp2"),
        run_from(1, two, experiment="exp2"),
        run_from(0, three, experiment="exp3"),
    ]
    origin = check_origin(runs, REPOSITORY)
    assert origin.doubts == [
        "the runs come from 3 versions of the code. Files that can change a run and differ "
        "between them: 2"
    ]
    assert not origin.is_clean and not origin.remarks
    assert origin.versions.changed == ["configs/base.yaml", "uv.lock"]
    assert origin.versions.by_commit == [
        "aaaaaaaa ran exp1 (2 runs), exp2 (1 runs)",
        "bbbbbbbb ran exp2 (1 runs)",
        "cccccccc ran exp3 (1 runs)",
    ]


def test_commits_that_this_clone_does_not_have_are_a_doubt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nobody can then say that it was one version of the code."""
    give_changed(monkeypatch, None)
    origin = check_origin([run_from(0, "c0"), run_from(1, "c1")], REPOSITORY)
    [found] = origin.doubts
    assert "this clone does not have all of them, so they cannot be compared" in found
    assert origin.versions.changed is None
