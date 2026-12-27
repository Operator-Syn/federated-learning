"""``summary.json`` and ``final_model.pt`` (plan chapters 10 and 12)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from ambagai.logging.final_model import read_final_model, write_final_model
from ambagai.logging.summary import (
    MAY_BE_EMPTY,
    METRIC_FIELDS,
    RunSummary,
    SummaryError,
    empty_metrics,
    write_summary,
)
from ambagai.logging.training_failures import FailureCounts

SUMMARY = RunSummary(
    condition_id="baseline_fedavg_S2_K10_00000000",
    config_hash="0" * 64,
    seed=3,
    T=150,
    D=12.5,
    n_stations_d_gt_D=2,
    final_model_hash="f" * 64,
    metrics={"overall_val_ba_final": 0.6},
)


def test_every_field_is_there_and_null_until_computed(tmp_path: Path) -> None:
    """The run's own fields, the given metric, and null for the others."""
    stored = json.loads(write_summary(tmp_path, SUMMARY).read_text())
    assert stored["final_model_hash"] == "f" * 64
    assert (stored["seed"], stored["T"], stored["D"], stored["n_stations_d_gt_D"]) == (
        3, 150, 12.5, 2,
    )  # fmt: skip
    assert stored["overall_val_ba_final"] == 0.6
    empty = set(METRIC_FIELDS) - {"overall_val_ba_final"}
    assert all(stored[name] is None for name in empty)


@pytest.mark.parametrize("skipped", [0, 2])
def test_the_failures_are_counted_and_a_skip_marks_the_run(tmp_path: Path, skipped: int) -> None:
    """A run is marked for a skipped station only, not for one that recovered."""
    counts = FailureCounts(attempts=5 + 2 * skipped, recovered=5, skipped=skipped)
    stored = json.loads(write_summary(tmp_path, replace(SUMMARY, failures=counts)).read_text())
    assert (stored["n_failed_attempts"], stored["n_recovered_trainings"]) == (5 + 2 * skipped, 5)
    assert stored["n_skipped_trainings"] == skipped
    assert stored["has_skipped_trainings"] is (skipped > 0)


def test_an_empty_metric_needs_a_reason() -> None:
    """The ones that can be empty come with why; any other one is named as forgotten."""
    full: dict[str, object] = dict.fromkeys(METRIC_FIELDS, 0)
    assert empty_metrics(full) == {}
    assert empty_metrics(full | dict.fromkeys(MAY_BE_EMPTY)) == MAY_BE_EMPTY
    with pytest.raises(SummaryError, match="did not work out u, total_time"):
        empty_metrics(full | {"u": None, "total_time": None})


def test_a_misspelled_metric_is_refused(tmp_path: Path) -> None:
    """It would otherwise leave the real field empty without a word."""
    with pytest.raises(SummaryError, match="overal_test_ba"):
        write_summary(tmp_path, replace(SUMMARY, metrics={"overal_test_ba": 0.6}))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_value_that_is_not_a_number_is_refused(tmp_path: Path, bad: float) -> None:
    """NaN is not valid JSON, and other programs would fail to read the file."""
    with pytest.raises(SummaryError, match="not a finite number"):
        write_summary(tmp_path, replace(SUMMARY, metrics={"total_time": bad}))


def test_the_final_model_reads_back_exactly(tmp_path: Path) -> None:
    """Names, types and every bit; the same model gives the same file."""
    layer = torch.nn.Linear(3, 2)
    path = write_final_model(tmp_path, layer.state_dict())
    first = path.read_bytes()
    back = read_final_model(tmp_path)
    assert list(back) == ["weight", "bias"]
    assert all(torch.equal(back[name], value) for name, value in layer.state_dict().items())
    write_final_model(tmp_path, layer.state_dict())
    assert path.read_bytes() == first
