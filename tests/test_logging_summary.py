"""``summary.json`` and ``final_model.pt`` (plan chapters 10 and 12)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from ambagai.logging.final_model import read_final_model, write_final_model
from ambagai.logging.summary import METRIC_FIELDS, RunSummary, SummaryError, write_summary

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
    """The run's own fields, the given metric, and null for the metrics of M4 and M5."""
    stored = json.loads(write_summary(tmp_path, SUMMARY).read_text())
    assert stored["final_model_hash"] == "f" * 64
    assert (stored["seed"], stored["T"], stored["D"], stored["n_stations_d_gt_D"]) == (
        3, 150, 12.5, 2,
    )  # fmt: skip
    assert stored["overall_val_ba_final"] == 0.6
    empty = set(METRIC_FIELDS) - {"overall_val_ba_final"}
    assert all(stored[name] is None for name in empty)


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
