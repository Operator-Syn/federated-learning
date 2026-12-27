"""The script behind the training and validation scores in ``docs/thesis-additions``.

It runs here on made-up data, so the tests need no partner data.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from ambagai.engine.evaluate import score_validation
from ambagai.engine.native import NativeEngine
from ambagai.engine.simulation import load_simulation
from ambagai.experiments.planner import Condition, PlanError, list_jobs
from ambagai.logging.final_model import read_final_model
from ambagai.logging.finished_run import open_run
from tests.small_dataset import small_config
from tests.small_plans import small_overrides

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "measure_overfitting.py"


@pytest.fixture
def script() -> Iterator[ModuleType]:
    """Load the script as a module; scripts/ is not a package."""
    spec = importlib.util.spec_from_file_location("measure_overfitting", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # A dataclass looks its own module up by name while it is being made.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


def test_it_plays_the_same_rounds_as_a_run(
    script: ModuleType, small_dataset: Path, tmp_path: Path
) -> None:
    config = small_config(small_dataset, "fl.T=10", experiment="pilot")
    curves = script.play_and_score(3, config, small_dataset)
    summary = NativeEngine(small_dataset).run(config, 3, tmp_path / "seed_3")
    assert curves.model_at == {10: summary.final_model_hash}
    recorded = open_run(tmp_path / "seed_3").rounds(["val_ba", "val_loss_weighted"])
    assert curves.val_ba.tolist() == recorded["val_ba"].tolist()
    assert curves.val_loss.tolist() == recorded["val_loss_weighted"].tolist()
    assert len(curves.train_ba) == 10


def test_the_training_rows_of_all_stations_are_pooled(
    script: ModuleType, small_dataset: Path
) -> None:

    stations = load_simulation(
        small_config(small_dataset, experiment="pilot"), 0, small_dataset
    ).data.train
    pooled = script.pool(stations)
    assert len(pooled.examples.labels) == sum(len(one.labels) for one in stations)
    own = pooled.stations == 5
    assert np.array_equal(pooled.examples.labels[own], stations[5].labels)
    assert np.array_equal(pooled.examples.inputs[0][own], stations[5].inputs[0])


def test_the_table_by_hand(script: ModuleType) -> None:
    """Two seeds of 25 rounds. The last ten rounds of the training score average 0.8 and 0.6."""
    flat = np.full(25, 0.5)
    curves = [
        script.Curves(seed, np.r_[np.zeros(15), np.full(10, last)], flat, flat, flat + 0.1, {})
        for seed, last in ((0, 0.8), (1, 0.6))
    ]
    lines = script.table(curves).splitlines()
    assert lines[2] == "| 1 to 10 | 0.000 | 0.500 | -0.500 | 0.500 | 0.600 | 0.100 |"
    assert lines[3] == "| 16 to 25 | 0.700 | 0.500 | 0.200 | 0.500 | 0.600 | 0.100 |"
    assert len(lines) == 4
    assert "no model" in script.models(curves, 25)


def test_a_saved_model_is_scored_on_both_sets(
    script: ModuleType, small_dataset: Path, tmp_path: Path
) -> None:
    # Trained enough that the model no longer gives every row the same class.
    learned = small_overrides(small_dataset, "fl.T=10", "train.lr=0.1")
    [job] = list_jobs("tuning", [Condition("learned")], [0], tmp_path, learned)
    NativeEngine(small_dataset).run(job.config, job.seed, job.folder)
    scores = script.score_final_model((job, small_dataset))
    curves = script.play_and_score(job.seed, job.config, small_dataset)
    assert (scores.train_ba, scores.val_ba) == (curves.train_ba[-1], curves.val_ba[-1])
    # Scored once more by hand, so that no set can stand in for the other.
    simulation = load_simulation(job.config, job.seed, small_dataset)
    simulation.model.load_state_dict(read_final_model(job.folder))
    by_hand = score_validation(simulation.model, script.pool(simulation.data.train)).ba
    assert scores.train_ba == by_hand != scores.val_ba
    path = job.folder / "summary.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"overall_val_ba_final": 0.1}))
    with pytest.raises(PlanError, match="something else"):
        script.score_final_model((job, small_dataset))


def test_the_finished_table_by_hand(script: ModuleType) -> None:
    """Two learning rates with two seeds each: the gaps are 0.2 and 0."""
    conditions = [Condition(f"lr {rate}", {"train.lr": rate}) for rate in (0.1, 0.01)]
    jobs = list_jobs("tuning", conditions, [0, 1], Path("nowhere"), [])
    train = {0.1: 0.8, 0.01: 0.6}
    scores = [script.FinalScores(job, train[job.config.train.lr], 0.6) for job in jobs]
    lines = script.finished_table(scores).splitlines()
    assert lines[2:] == [
        "| mlp | 2 | 0.01 | 2 | 0.600 | 0.600 | 0.000 |",
        "| mlp | 2 | 0.1 | 2 | 0.800 | 0.600 | 0.200 |",
    ]


def test_runs_that_are_not_there_are_one_message(
    script: ModuleType, small_dataset: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert script.main(["--root", str(small_dataset), "--finished", "tuning"]) == 1
    assert "324 runs of tuning are not finished" in capsys.readouterr().err


def test_missing_data_is_one_message(
    script: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    status = script.main(["--root", str(tmp_path), "--seeds", "0", "--set", "fl.Kk=1"])
    assert status == 1 and "unknown config key" in capsys.readouterr().err
    assert script.main(["--rounds", "5"]) == 1
