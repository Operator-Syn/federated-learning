"""The warning when the runs of a table come from different computers or versions."""

from __future__ import annotations

import logging

import pytest

from ambagai.logging.finished_run import FinishedRun
from ambagai.reporting.sources import differing_sources, warn_of_sources
from tests.made_up_results import PROVENANCE, made_up_run


def run_with(seed: int, **changed: object) -> FinishedRun:
    """A made-up run with other parts of its provenance."""
    run = made_up_run("S0", seed)
    run.__dict__["provenance"] = PROVENANCE | changed
    return run


def test_runs_made_in_the_same_way_need_no_warning(caplog: pytest.LogCaptureFixture) -> None:
    """Nothing to say and nothing in the log."""
    assert warn_of_sources([run_with(0), run_with(1)]) == []
    assert not caplog.records


@pytest.mark.parametrize(
    ("part", "value", "words"),
    [
        ("arithmetic", {"processor": "Q", "torch": {"instructions": "AVX2"}}, "kinds of processor"),
        (
            "arithmetic",
            {"processor": "P", "torch": {"instructions": "AVX512"}},
            "kinds of processor",
        ),
        ("versions", {"torch": "3"}, "sets of package versions"),
        ("git", {"commit": "c1", "dirty": False}, "versions of the code"),
        ("git", {"commit": "c0", "dirty": True}, "versions of the code"),
    ],
)
def test_each_difference_is_named(
    caplog: pytest.LogCaptureFixture, part: str, value: object, words: str
) -> None:
    """Two runs of one kind and one of another; the processor's name stays in the log."""
    runs = [run_with(0), run_with(1), run_with(2, **{part: value})]
    assert list(differing_sources(runs)) == [words]
    [text] = warn_of_sources(runs)
    assert f"2 {words} (2 and 1 runs)" in text
    [record] = caplog.records
    assert record.levelno == logging.WARNING and words in record.getMessage()
