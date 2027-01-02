"""Data and run output stay out of git (T-SETUP-02)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)


def in_git_repo() -> bool:
    return git("rev-parse", "--is-inside-work-tree").returncode == 0


@pytest.mark.parametrize(
    "path",
    [
        "data/raw/workbook.xlsx",
        "runs/eda-snapshots/01-lrd-eda.pdf",
        "notebooks/snapshots/01-lrd-eda.pdf",
        "data/raw/anything",
        "data/raw/records.csv",
        "data/interim/cells.parquet",
        "data/processed/labelled.parquet",
        "data/variants/0123456789ab/data/raw/workbook",
        "results/exp1/trial/tables/T-exp1.md",
        "runs/exp1/seed0/config.resolved.yaml",
        "runs/exp1/participation.csv",
        "results/tables/client_characterization.md",
        "results/tables/client_characterization.csv",
        "results/validation/check2.md",
        "results/validation/check2.csv",
        "results/validation/check2.png",
        "results/exp1/trial/figures/F-2.png",
        "results/exp1/trial/tables/T-exp1.md",
        "results/exp1/runs.parquet",
        "results/exp1/runs.meta.json",
        "results/run-summaries/exp1.zip",
        "results/thesis-tables.html",
        "results/thesis-tables_trial.html",
        "results/run-summaries/trial/exp1.csv",
        "results/run-summaries/trial/exp1.meta.json",
        "results/exp1/logs/results-report_2026-12-27T000000Z/log.txt",
        "data/interim/station_ids.csv",
        "some/dir/scratch.xlsx",
        "some/dir/scratch.csv",
        "data/log.txt",
        "results/events.jsonl",
        "docs/plan/log.txt",
        "my-run/unfinished_seed_0/events.jsonl",
        ".venv/bin/python",
    ],
)
def test_path_is_ignored(path: str) -> None:
    if not in_git_repo():
        pytest.skip("not a git checkout")
    result = git("check-ignore", "--no-index", "-q", path)
    assert result.returncode == 0, f"{path} is not git-ignored"


@pytest.mark.parametrize(
    "path",
    [
        "configs/base.yaml",
        "src/ambagai/data/ingest.py",
        "docs/spec/technical-spec.tex",
        "data/reference/medicine_groups.csv",
        "results/exp1.csv",
        "results/README.md",
        "results/run-summaries/exp1.csv",
        "results/run-summaries/exp1.meta.json",
    ],
)
def test_source_is_not_ignored(path: str) -> None:
    if not in_git_repo():
        pytest.skip("not a git checkout")
    assert git("check-ignore", "--no-index", "-q", path).returncode == 1


def test_gitignore_lists_the_patterns() -> None:
    lines = {line.strip() for line in (ROOT / ".gitignore").read_text().splitlines()}
    for pattern in ("data/raw/", "data/interim/", "data/processed/", "runs/", "*.xlsx", ".venv/"):
        assert pattern in lines, pattern


def test_no_tracked_data_files() -> None:
    if not in_git_repo():
        pytest.skip("not a git checkout")
    assert git("ls-files", "data/raw").stdout.strip() == ""
    tracked = git("ls-files").stdout.splitlines()
    banned = (".xlsx", ".xls", ".parquet", ".npy", ".npz", ".pkl", ".pt", ".pth", ".ckpt")
    offenders = [f for f in tracked if f.lower().endswith(banned)]
    assert offenders == []
    assert [
        f for f in tracked if f.startswith(("data/raw/", "data/interim/", "data/processed/"))
    ] == []
