"""What the log of a plan says about where its runs come from."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ambagai.experiments.plan_events import log_origins
from ambagai.logging.events import EVENT_DATA


def run_from(folder: Path, commit: str = "a", processor: str = "x", dirty: bool = False) -> Path:
    """Write a run folder with a provenance record and nothing else."""
    folder.mkdir()
    record = {
        "git": {"commit": commit, "dirty": dirty},
        "arithmetic": {"processor": processor},
    }
    (folder / "provenance.json").write_text(json.dumps(record))
    return folder


@pytest.mark.parametrize(
    ("other", "level"),
    [
        ({}, "INFO"),
        ({"commit": "b"}, "WARNING"),
        ({"processor": "y"}, "WARNING"),
        ({"dirty": True}, "WARNING"),
    ],
)
def test_runs_that_may_not_be_comparable_are_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, other: dict[str, Any], level: str
) -> None:
    folders = [run_from(tmp_path / "0"), run_from(tmp_path / "1", **other)]
    with caplog.at_level("INFO", logger="ambagai"):
        log_origins(folders)
    [record] = caplog.records
    assert record.levelname == level
    assert sum(getattr(record, EVENT_DATA)["commits"].values()) == 2
