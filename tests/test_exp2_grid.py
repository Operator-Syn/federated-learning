"""The configurations of Experiment 2: 13 for each mechanism, the pilot, and past the edge."""

from __future__ import annotations

from pathlib import Path

import pytest

from ambagai.config.loader import load_config
from ambagai.experiments.exp2.grid import Cell, cells_beyond, pilot_cells, planned_cells
from ambagai.experiments.planner import PlanError
from ambagai.experiments.runner import plan_jobs

CONFIG = load_config("exp2")
GRID = planned_cells(CONFIG.exp2)


def of(mechanism: str) -> set[tuple[int, float]]:
    """The K and floors of one mechanism in the grid."""
    return {(cell.K, cell.rho) for cell in GRID if cell.mechanism == mechanism}


def test_thirteen_configurations_for_each_of_three_mechanisms() -> None:
    """5 / 47 = 0.106, so K = 5 has no floor of 0.15 or 0.20; 10 / 47 = 0.213 allows all five."""
    floors = {0.0, 0.05, 0.10, 0.15, 0.20}
    wanted = {(k, rho) for k in (5, 10, 15) for rho in floors} - {(5, 0.15), (5, 0.20)}
    assert len(GRID) == len(set(GRID)) == 39
    assert all(of(mechanism) == wanted for mechanism in ("f3ast", "rbcs_f", "e3cs"))


def test_the_runs_differ_in_nothing_but_the_configuration(tmp_path: Path) -> None:
    """390 runs in 390 folders, all under S2 on Flower with the same model and training."""
    jobs = plan_jobs("exp2", tmp_path, [])
    assert len(jobs) == len({job.folder for job in jobs}) == 390
    alike = set()
    for job in jobs:
        settings = job.config.to_dict()
        del settings["selection"], settings["fl"]["K"]
        alike.add(str(settings))
    assert len(alike) == 1
    assert jobs[0].config.availability.scenario == "S2" and jobs[0].config.engine.name == "flower"


def test_the_pilot_is_part_of_the_grid() -> None:
    """K = 10 with a floor of 0.10, once for each mechanism."""
    pilot = pilot_cells(CONFIG)
    assert [(cell.mechanism, cell.K, cell.rho) for cell in pilot] == [
        ("f3ast", 10, 0.10), ("rbcs_f", 10, 0.10), ("e3cs", 10, 0.10)
    ]  # fmt: skip
    assert set(pilot) <= set(GRID)


def test_it_waits_for_the_bandwidth(tmp_path: Path) -> None:
    with pytest.raises(PlanError, match="median_bandwidth is not set"):
        plan_jobs("exp2", tmp_path, ["timing.median_bandwidth=1.0"])


@pytest.mark.parametrize(
    ("k", "rho", "added"),
    [
        (10, 0.10, set()),
        # A lower K or floor does not exist.
        (5, 0.0, set()),
        # The largest floor that K = 5 allows is no edge of the grid.
        (5, 0.10, set()),
        (15, 0.05, {(20, 0.0), (20, 0.05), (20, 0.10), (20, 0.15), (20, 0.20)}),
        # 0.25 x 47 = 11.75, so it needs K = 15.
        (10, 0.20, {(15, 0.25)}),
        (15, 0.20, {(20, r) for r in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25)} | {(15, 0.25)}),
    ],
)
def test_one_step_past_the_edge(k: int, rho: float, added: set[tuple[int, float]]) -> None:
    """Only the mechanism of the chosen configuration goes on, with a full row or column."""
    beyond = cells_beyond(Cell("rbcs_f", k, rho), GRID, CONFIG.exp2)
    assert {(cell.K, cell.rho) for cell in beyond} == added
    assert {cell.mechanism for cell in beyond} <= {"rbcs_f"}


def test_nothing_is_added_that_cannot_be() -> None:
    """There are 47 stations, and a grid of one value goes on to both sides."""
    [alone] = planned_cells(
        load_config("exp2", overrides=[
            "exp2.mechanisms=[f3ast]", "exp2.K_grid=[47]", "exp2.rho_grid=[0.05]"
        ]).exp2
    )  # fmt: skip
    beyond = cells_beyond(alone, [alone], CONFIG.exp2)
    assert {(cell.K, cell.rho) for cell in beyond} == {
        (42, 0.0), (42, 0.05), (42, 0.10), (47, 0.0), (47, 0.10)
    }  # fmt: skip
