"""F3AST and the floor against the simulation behind Chapter 3, on the real stations (T-SEL-06).

Needs the prepared data (``ambagai data build``), which is made from the partner's files and never
committed. Where it is missing, as in CI, these tests are skipped and
``tests/test_selection_floor.py`` makes the same comparison on made-up stations. A failure names no
station.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from ambagai.availability.draw import draw_availability
from ambagai.config.loader import load_config
from ambagai.config.schema import ResolvedConfig
from ambagai.engine.seeds import derive_streams
from ambagai.selection.f3ast import F3AST
from ambagai.selection.floor import ParticipationFloor
from ambagai.training.prepared import PreparedDataError, find_prepared_data
from ambagai.training.stations import load_run_data
from tests.floor_sim_reference import reference_availability, reference_run
from tests.selection_only import play_selections

ROOT = Path(__file__).resolve().parents[1]


def config_of(scenario: str, k: int = 10, rho: float = 0.10) -> ResolvedConfig:
    """The study's settings with F3AST; ties go by station, as in the older simulation."""
    return load_config(
        overrides=[
            "selection.mechanism=f3ast",
            f"availability.scenario={scenario}",
            f"fl.K={k}",
            f"selection.floor.rho={rho}",
            "selection.floor.tie_break=station_index",
        ],
    )


@cache
def real_stations() -> tuple[NDArray[np.int64], dict[str, list[float]]]:
    """The training rows of the 47 stations and their chances to be online under S0 and S2."""
    config = config_of("S2")
    try:
        data = load_run_data(find_prepared_data(config, ROOT), "flat")
    except PreparedDataError:
        pytest.skip("the prepared data is not here; run `ambagai data build`")
    chances = {
        scenario: draw_availability(
            config_of(scenario), data.shares, derive_streams(0).availability
        ).probabilities.tolist()
        for scenario in ("S0", "S2")
    }
    return data.n_train, chances


@pytest.mark.parametrize("scenario", ["S0", "S2"])
@pytest.mark.parametrize(("k", "rho"), [(10, 0.05), (10, 0.10), (5, 0.10), (15, 0.20)])
@pytest.mark.parametrize("seed", range(3))
def test_the_real_shares_and_tiers_give_the_same_run(
    scenario: str, k: int, rho: float, seed: int
) -> None:
    """Same selections and rates per station, same share of places filled by the floor."""
    rows, chances = real_stations()
    config = config_of(scenario, k, rho)
    expected = reference_run(rows.tolist(), chances[scenario], k, rho, config.fl.T, seed)
    online = reference_availability(chances[scenario], config.fl.T, seed)
    floor = ParticipationFloor(F3AST(config.selection), config.selection.floor)
    played = play_selections(floor, online, rows, k)
    assert np.array_equal(played.counts / config.fl.T, expected["share"])
    assert np.allclose(floor.state_to_save()["rates"], expected["r"], rtol=1e-9, atol=0)
    filled = sum(map(len, played.picks)) / (k * config.fl.T)
    assert filled == pytest.approx(expected["fl"])
