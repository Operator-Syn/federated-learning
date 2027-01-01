"""What two runs must share before the baseline and the mechanism are compared (Ch3 3.4.2)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ambagai.logging.finished_run import FinishedRun
from ambagai.reporting.run_groups import GroupError, RunGroup
from ambagai.reporting.run_pairs import PairedGroup, pair_groups
from tests.made_up_pairs import SETUP, TIMING, conditions_of, paired_run

NAMES = ("S2, baseline", "S2, rbcs_f")


def sides(
    root: Path, *changed: str, seeds: tuple[list[int], list[int]] = ([0, 1], [0, 1])
) -> tuple[RunGroup, RunGroup]:
    """Both approaches under S2; ``changed`` are settings that only the mechanism's runs have."""
    baseline = conditions_of(SETUP, ["S2"])[NAMES[0]]
    adapted = conditions_of(SETUP, ["S2"], *changed)[NAMES[1]]
    return (
        RunGroup(NAMES[0], [paired_run(root, baseline, seed) for seed in seeds[0]], []),
        RunGroup(NAMES[1], [paired_run(root, adapted, seed) for seed in seeds[1]], []),
    )


def pair(*groups: RunGroup) -> PairedGroup:
    """Pair the two approaches of S2."""
    [found] = pair_groups(["S2"], [NAMES], groups)
    return found


def test_equal_conditions_are_paired_by_seed(tmp_path: Path) -> None:
    baseline, adapted = sides(tmp_path)
    found = pair(adapted, baseline)
    assert [run.seed for run in found.baseline.runs] == [run.seed for run in found.adapted.runs]
    assert len(found.runs) == 4


def test_a_seed_with_one_side_only_is_left_out(tmp_path: Path) -> None:
    found = pair(*sides(tmp_path, seeds=([0, 1, 2], [2, 0])))
    assert {run.seed for run in found.runs} == {0, 2}
    assert found.baseline.missing_seeds == [1]


def test_without_any_pair_it_stops(tmp_path: Path) -> None:
    with pytest.raises(GroupError, match="no seed has both"):
        pair(*sides(tmp_path, seeds=([0], [1])))


@pytest.mark.parametrize(
    ("change", "named"),
    [("train.lr=0.1", "train.lr is 0.01 and 0.1"), ("train.local_epochs=1", "train.local_epochs")],
)
def test_another_setting_is_refused(tmp_path: Path, change: str, named: str) -> None:
    with pytest.raises(GroupError, match=named):
        pair(*sides(tmp_path, change))


def test_another_k_is_refused(tmp_path: Path) -> None:
    """The baseline of Experiment 1 with K = 10 is no partner for a mechanism with K = 5."""
    baseline, _ = sides(tmp_path)
    five = conditions_of(type(SETUP)("rbcs_f", 5, 0.1), ["S2"])[NAMES[1]]
    with pytest.raises(GroupError, match=r"fl\.K is 10 and 5"):
        pair(baseline, RunGroup(NAMES[1], [paired_run(tmp_path, five, 0)], []))


def _other_stations(run: FinishedRun) -> None:
    np.save(run.folder / "availability.npy", np.zeros((3, 4), dtype=bool))


def _other_times(run: FinishedRun) -> None:
    (run.folder / "timing.json").write_text(json.dumps(TIMING | {"deadline": 13.0}))


def _other_model(run: FinishedRun) -> None:
    built = {"event": "model_built", "data": {"first_weights_sha256": "b" * 64}}
    (run.folder / "events.jsonl").write_text(json.dumps(built) + "\n")


@pytest.mark.parametrize(
    ("spoil", "named"),
    [
        (_other_stations, "other stations were online"),
        (_other_times, "station times differ .deadline."),
        (_other_model, "started from different models"),
    ],
)
def test_other_circumstances_are_refused(tmp_path: Path, spoil: object, named: str) -> None:
    assert callable(spoil)
    baseline, adapted = sides(tmp_path)
    spoil(adapted.runs[1])
    with pytest.raises(GroupError, match=f"S2, seed 1: .*{named}"):
        pair(baseline, adapted)


def test_a_quiet_log_does_not_stop_it(tmp_path: Path) -> None:
    """With ``log.level`` WARNING no run says its first weights; seed and settings fix them."""
    baseline, adapted = sides(tmp_path)
    (adapted.runs[0].folder / "events.jsonl").write_text("")
    assert len(pair(baseline, adapted).runs) == 4
