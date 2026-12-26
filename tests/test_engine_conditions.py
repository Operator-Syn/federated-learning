"""What both approaches share before round 1: the same for every mechanism (T-ENG-05)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ambagai.availability.draw import draw_availability
from ambagai.config.registry import MECHANISMS
from ambagai.config.schema import ResolvedConfig
from ambagai.engine.conditions import (
    RunConditions,
    StationOrderError,
    check_same_stations,
    draw_conditions,
    write_conditions,
)
from ambagai.engine.seeds import derive_streams
from ambagai.timing.round_noise import draw_round_times
from ambagai.timing.run_timing import build_run_timing

STATIONS = [f"S{i:02d}" for i in range(47)]
N_TRAIN = np.arange(100, 147)


def made_up_shares(stations: list[str] = STATIONS) -> pd.DataFrame:
    """A zero-allocation share per made-up station."""
    return pd.DataFrame({"station_id": stations, "zero_share": np.linspace(0.05, 0.9, 47)})


def conditions_config(jitter: float = 0.0, mechanism: str = "f3ast") -> ResolvedConfig:
    """The config of a 12-round run with a model of 1,000 parameters."""
    return ResolvedConfig.model_validate(
        {
            "fl": {"T": 12},
            "timing": {"per_round_jitter": jitter},
            "selection": {"mechanism": mechanism},
        }
    ).with_model_size(1000)


def draw(seed: int = 0, jitter: float = 0.0, mechanism: str = "f3ast") -> RunConditions:
    """Draw the conditions of that run."""
    config = conditions_config(jitter, mechanism)
    return draw_conditions(config, made_up_shares(), STATIONS, N_TRAIN, derive_streams(seed))


def written(folder: Path, conditions: RunConditions) -> dict[str, bytes]:
    """Write the conditions and return every file's bytes by name."""
    write_conditions(folder, conditions)
    return {path.name: path.read_bytes() for path in folder.iterdir()}


@pytest.mark.parametrize("jitter", [0.0, 0.5])
def test_every_mechanism_writes_the_same_files(tmp_path: Path, jitter: float) -> None:
    """Under one seed the files are the same bytes whichever mechanism runs."""
    files = [written(tmp_path / name, draw(3, jitter, name)) for name in MECHANISMS]
    assert all(other == files[0] for other in files[1:])
    expected = {"availability.npy", "tiers.json", "timing.json"}
    noise = {"round_times.npy", "round_noise.json"} if jitter else set()
    assert set(files[0]) == expected | noise


def test_another_seed_gives_other_conditions(tmp_path: Path) -> None:
    """The comparison above would pass on constant files; these are not constant."""
    first, second = written(tmp_path / "a", draw(0)), written(tmp_path / "b", draw(1))
    assert first["availability.npy"] != second["availability.npy"]
    assert first["timing.json"] != second["timing.json"]


def test_each_draw_uses_its_own_random_stream() -> None:
    """Availability, times and noise come from the streams with their names. A draw from another
    stream would still repeat, but would move whenever that stream's own use changes."""
    conditions = draw(seed=3, jitter=0.5)
    config, streams = conditions_config(jitter=0.5), derive_streams(3)
    availability = draw_availability(config, made_up_shares(), streams.availability)
    np.testing.assert_array_equal(conditions.availability.online, availability.online)
    timing = build_run_timing(config, N_TRAIN, streams.timing)
    np.testing.assert_array_equal(conditions.timing.round_times, timing.round_times)
    noisy = draw_round_times(config, N_TRAIN, timing, streams.round_noise)
    np.testing.assert_array_equal(conditions.round_times.in_round(12), noisy.in_round(12))


def test_rounds_count_from_one() -> None:
    """Round 1 is the first row, and a round outside the run is refused."""
    conditions = draw()
    assert conditions.n_rounds == 12
    np.testing.assert_array_equal(conditions.online_in_round(1), conditions.availability.online[0])
    np.testing.assert_array_equal(
        conditions.online_in_round(12), conditions.availability.online[11]
    )
    for outside in (0, 13):
        with pytest.raises(IndexError, match="not in 1 to 12"):
            conditions.online_in_round(outside)


def test_records_of_other_stations_stop_the_run() -> None:
    """The records list a station that the training data does not have, and the reverse."""
    config = ResolvedConfig().with_model_size(1000)
    shares = made_up_shares([*STATIONS[:-1], "S99"])
    with pytest.raises(StationOrderError, match=r"training data: \[46\].*records: \[46\]"):
        draw_conditions(config, shares, STATIONS, N_TRAIN, derive_streams(0))


def test_the_same_stations_in_another_order_are_refused() -> None:
    """Arrays are matched by position, so the order has to agree too."""
    check_same_stations(["a", "b"], ("a", "b"))
    with pytest.raises(StationOrderError, match="another order"):
        check_same_stations(["a", "b"], ["b", "a"])
