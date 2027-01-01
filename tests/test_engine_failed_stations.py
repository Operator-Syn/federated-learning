"""What a mechanism learns about a station whose training failed twice (plan chapter 09).

F3AST, RBCS-F and E3CS keep a history of who answered and give the answers their weights (M5). They
would favour or punish the wrong stations if the round loop told them that a failed one answered.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ambagai.config.schema import TrainConfig
from ambagai.engine import updates
from ambagai.engine.native import play_round
from ambagai.engine.simulation import Simulation
from ambagai.models.base import Classifier
from ambagai.models.params import Params
from ambagai.selection.base import SelectionError
from ambagai.training.examples import Examples
from ambagai.training.local import LocalUpdate
from ambagai.training.saved_state import TrainingPoints
from tests.engine_faults import fails_at_bhs05, trains_badly
from tests.test_engine_native import baseline_config, prepared

NO_COUNTS = np.zeros(47, dtype=np.int64)
WITHOUT_BHS05 = [station for station in range(47) if station != 4]


def fails_at_bhs05_and_breaks_at_bhs06(
    model: Classifier,
    params: Params,
    examples: Examples,
    config: TrainConfig,
    rng: np.random.Generator,
    points: TrainingPoints | None = None,
) -> LocalUpdate:
    """Station 4 (BHS05) has nothing to send. Station 5 (BHS06) answers, with a broken model."""
    train = trains_badly if examples.name == "BHS06" else fails_at_bhs05
    return train(model, params, examples, config, rng, points)


@pytest.fixture
def simulation(small_dataset: Path, monkeypatch: pytest.MonkeyPatch) -> Simulation:
    """A run that selects all 47 stations, every one of them online, with those two faults."""
    monkeypatch.setattr(updates, "local_train", fails_at_bhs05_and_breaks_at_bhs06)
    config = baseline_config(small_dataset, "fl.K=47", "availability.scenario=S0")
    return prepared(small_dataset, config)


def test_the_mechanism_is_not_told_that_a_failed_station_answered(
    simulation: Simulation, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It hears that station 4 was selected and did not answer. Station 5 did answer, although its
    model cannot be used."""
    heard: list[tuple[int, list[int], list[int], dict[int, float]]] = []
    monkeypatch.setattr(
        simulation.selector, "observe", lambda t, s, r, d: heard.append((t, list(s), list(r), d))
    )
    _, record = play_round(simulation, 1, simulation.first_params, NO_COUNTS)
    assert (record.failed, record.rejected) == ([4], [5])
    times = {station: record.round_times[station] for station in WITHOUT_BHS05}
    assert heard == [(1, list(range(47)), WITHOUT_BHS05, times)]


def test_the_mechanism_gets_no_model_of_a_failed_station(
    simulation: Simulation, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Neither among the models to average nor in the list of stations that sent one."""
    averaged: list[tuple[list[int], list[int]]] = []

    def aggregate(
        w_global: Params, models: dict[int, Params], selected: list[int], returned: list[int]
    ) -> Params:
        """Note whose models came in and keep w(t)."""
        averaged.append((list(models), list(returned)))
        return w_global

    monkeypatch.setattr(simulation.selector, "aggregate", aggregate)
    play_round(simulation, 1, simulation.first_params, NO_COUNTS)
    usable = [station for station in WITHOUT_BHS05 if station != 5]
    assert averaged == [(usable, usable)]


def test_a_weight_for_a_failed_station_stops_the_run(
    simulation: Simulation, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The records would show an average that never happened, so the mistake is named at once."""
    monkeypatch.setattr(simulation.selector, "state_for_log", lambda: {"weights": {3: 0.5, 4: 0.5}})
    with pytest.raises(SelectionError, match=r"round 1: stations \[4\] have an averaging weight"):
        play_round(simulation, 1, simulation.first_params, NO_COUNTS)
