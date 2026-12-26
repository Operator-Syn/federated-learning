"""The Flower engine against the native one, without worker processes (T-ENG-06, #71).

The client app, the strategy and the waiting are the real ones; only Flower's transport is replaced
(:mod:`tests.in_process_grid`). ``test_engine_flower_processes.py`` repeats the main points with
Flower's own simulation.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from threading import Event

import numpy as np
import pandas as pd
import pytest

from ambagai.config.registry import MECHANISMS
from ambagai.config.schema import ResolvedConfig
from ambagai.engine import flower_adapter, updates
from ambagai.engine.flower.grid import SimulationStoppedError, WaitingGrid
from ambagai.engine.flower.messages import (
    StationFailedError,
    pack_task,
    pack_update,
    unpack_task,
    unpack_update,
)
from ambagai.engine.flower.runtime import count_workers
from ambagai.engine.flower.station import build_client_app
from ambagai.engine.flower_adapter import FlowerEngine
from ambagai.engine.native import NativeEngine
from ambagai.training import stations
from ambagai.training.examples import Examples
from ambagai.training.local import LocalUpdate, local_train
from tests.engine_faults import breaks_at_bhs05, crashes, trains_badly
from tests.in_process_grid import InProcessGrid, InProcessSimulation
from tests.needs_ray import RAY_IS_MISSING, WITHOUT_RAY, needs_ray
from tests.run_folders import differing_files
from tests.small_dataset import small_config
from tests.stand_in_selector import STAND_IN, registered_stand_in

# These say which engine ran, when and where, and which config that makes.
ENGINE_FILES = {"config.resolved.yaml", "log.txt", "provenance.json", "summary.json"}


@pytest.fixture
def in_process(monkeypatch: pytest.MonkeyPatch) -> InProcessSimulation:
    """Let the Flower engine run its clients in this process.

    The engine checks for Ray before it starts, so every test with this fixture needs it.
    """
    if RAY_IS_MISSING:
        pytest.skip(WITHOUT_RAY)
    simulation = InProcessSimulation()
    monkeypatch.setattr(flower_adapter, "simulate", simulation)
    return simulation


def config_for(root: Path, engine: str, *overrides: str) -> ResolvedConfig:
    """A 10-round baseline run on the small dataset, as #71 asks."""
    baseline = ("selection.mechanism=baseline_fedavg", "fl.T=10")
    return small_config(root, *baseline, f"engine.name={engine}", *overrides)


def run_both(root: Path, out: Path, *overrides: str) -> tuple[Path, Path]:
    """Run one config and seed on both engines."""
    NativeEngine(root).run(config_for(root, "native", *overrides), 3, out / "native")
    FlowerEngine(root).run(config_for(root, "flower", *overrides), 3, out / "flower")
    return out / "native", out / "flower"


# ------------------------------------------------------------------------- the same as native
@pytest.mark.parametrize(
    "overrides",
    [
        (),
        ("model.name=lstm", "fl.T=4"),
        ("fl.K=47", "availability.scenario=S0", "fl.T=3"),
        ("timing.per_round_jitter=0.5", "timing.timeout_reachable=true"),
        ("model.dropout=0.3", "fl.T=4"),
        ("metrics.eval_every=3",),
    ],
    ids=["S2", "lstm", "everyone", "late_dropped", "dropout", "fewer_scores"],
)
def test_both_engines_write_the_same_results(
    small_dataset: Path, tmp_path: Path, in_process: InProcessSimulation, overrides: tuple[str, ...]
) -> None:
    """Stations, times, losses, scores and the final model agree byte for byte."""
    native, flower = run_both(small_dataset, tmp_path, *overrides)
    assert differing_files(native, flower) <= ENGINE_FILES
    results = [pd.read_json(folder / "summary.json", typ="series") for folder in (native, flower)]
    changed = [key for key in results[0].index if results[0][key] != results[1][key]]
    assert changed == ["condition_id", "config_hash"]


@pytest.mark.parametrize("mechanism", [STAND_IN, *MECHANISMS])
def test_every_mechanism_gives_the_same_results(
    small_dataset: Path, tmp_path: Path, in_process: InProcessSimulation, mechanism: str
) -> None:
    """A mechanism with a history and a state behaves the same, and each one from the day it is
    built."""
    overrides = [f"selection.mechanism={mechanism}"]
    if mechanism == STAND_IN:
        overrides.append("selection.floor.rho=0")
    with registered_stand_in():
        try:
            native, flower = run_both(small_dataset, tmp_path, *overrides)
        except NotImplementedError:
            pytest.skip(f"{mechanism} is not built yet")
    assert differing_files(native, flower) <= ENGINE_FILES


def test_the_order_of_the_replies_does_not_matter(
    small_dataset: Path, tmp_path: Path, in_process: InProcessSimulation
) -> None:
    """Two runs whose stations answer in different orders write the same files."""
    config = config_for(small_dataset, "flower", "fl.K=20")
    for order_seed in (1, 2):
        in_process.order_seed = order_seed
        FlowerEngine(small_dataset).run(config, 0, tmp_path / str(order_seed))
    assert differing_files(tmp_path / "1", tmp_path / "2") <= {"log.txt", "provenance.json"}


# ------------------------------------------------------------------------------- who trains
def test_only_the_returning_stations_train(
    small_dataset: Path, tmp_path: Path, in_process: InProcessSimulation
) -> None:
    """Offline and late stations never get a message, and nobody is asked twice."""
    noisy = ("timing.per_round_jitter=1.0", "timing.timeout_reachable=true", "fl.K=20")
    config = config_for(small_dataset, "flower", *noisy)
    FlowerEngine(small_dataset).run(config, 0, tmp_path / "run")
    rounds = pd.read_parquet(tmp_path / "run/rounds.parquet")
    assert rounds["timeouts"].map(len).sum() > 0 and rounds["unreachable"].map(len).sum() > 0
    returned = [(row.round, station) for row in rounds.itertuples() for station in row.returned]
    assert in_process.grid is not None
    assert sorted(in_process.grid.trained) == sorted(returned)


def test_rounds_without_answers_carry_the_model_over(
    small_dataset: Path, tmp_path: Path, in_process: InProcessSimulation
) -> None:
    """With every station offline all rounds are played, last until D and leave the model alone."""
    offline = ("tiers.probabilities=[0.0,0.0,0.0]", "fl.T=3")
    native, flower = run_both(small_dataset, tmp_path, *offline)
    assert differing_files(native, flower) <= ENGINE_FILES
    rounds = pd.read_parquet(flower / "rounds.parquet")
    assert rounds["round"].tolist() == [1, 2, 3] and rounds["returned"].map(len).sum() == 0
    assert rounds["val_loss"].nunique() == 1
    assert in_process.grid is not None and in_process.grid.trained == []


# ------------------------------------------------------------------------------ broken stations
def test_a_broken_update_is_rejected_and_the_run_goes_on(
    small_dataset: Path, tmp_path: Path, in_process: InProcessSimulation
) -> None:
    """Station 4 sends a NaN every round: logged as rejected, never averaged."""
    config = config_for(small_dataset, "flower", "fl.K=47", "availability.scenario=S0", "fl.T=2")
    FlowerEngine(small_dataset, train=breaks_at_bhs05).run(config, 0, tmp_path / "run")
    rounds = pd.read_parquet(tmp_path / "run/rounds.parquet")
    assert all(list(stations) == [4] for stations in rounds["rejected"])
    assert all(len(stations) == 46 for stations in rounds["aggregated"])
    assert np.isfinite(rounds["val_loss"]).all()
    assert "left out the updates of stations [4]" in (tmp_path / "run/log.txt").read_text()


def test_a_mechanism_learns_the_same_from_a_broken_station_on_both_engines(
    small_dataset: Path,
    tmp_path: Path,
    in_process: InProcessSimulation,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The mechanism hears that station 4 answered, gets its earlier selections and gives it no
    weight. Its logged state is the same, so nothing about that depends on the engine."""
    monkeypatch.setattr(updates, "local_train", breaks_at_bhs05)
    everyone_online = ("fl.K=20", "fl.T=5", "availability.scenario=S0")
    with registered_stand_in():
        stand_in = (f"selection.mechanism={STAND_IN}", "selection.floor.rho=0")
        overrides = (*everyone_online, *stand_in)
        native, flower = tmp_path / "native", tmp_path / "flower"
        NativeEngine(small_dataset).run(config_for(small_dataset, "native", *overrides), 3, native)
        engine = FlowerEngine(small_dataset, train=breaks_at_bhs05)
        engine.run(config_for(small_dataset, "flower", *overrides), 3, flower)
    assert differing_files(native, flower) <= ENGINE_FILES
    assert pd.read_parquet(flower / "rounds.parquet")["rejected"].map(len).sum() > 0


def test_a_station_without_rows_has_no_say_on_either_engine(
    small_dataset: Path,
    tmp_path: Path,
    in_process: InProcessSimulation,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It answers with the model it got and n(s) = 0, so its weight is 0."""
    real = stations._station_rows

    def without_bhs05(files, view, station_id: str) -> Examples:  # noqa: ANN001
        """Read the rows, and none for station 4."""
        rows = real(files, view, station_id)
        keep = 0 if station_id == "BHS05" else rows.n_rows
        return Examples(rows.name, tuple(part[:keep] for part in rows.inputs), rows.labels[:keep])

    monkeypatch.setattr(stations, "_station_rows", without_bhs05)
    everyone = ("fl.K=47", "availability.scenario=S0", "fl.T=2")
    native, flower = run_both(small_dataset, tmp_path, *everyone)
    assert differing_files(native, flower) <= ENGINE_FILES
    table = pd.read_parquet(flower / "station_rounds.parquet")
    empty = table[table["station"] == 4]
    assert empty["returned"].all() and (empty["weight"] == 0).all()


def test_only_broken_updates_carry_the_model_over(
    small_dataset: Path, tmp_path: Path, in_process: InProcessSimulation
) -> None:
    """With every update broken the model stays as it was."""
    config = config_for(small_dataset, "flower", "fl.T=3")
    FlowerEngine(small_dataset, train=trains_badly).run(config, 0, tmp_path / "run")
    rounds = pd.read_parquet(tmp_path / "run/rounds.parquet")
    assert rounds["aggregated"].map(len).sum() == 0 and rounds["val_loss"].nunique() == 1


def test_a_failing_station_stops_the_run_and_is_named(
    small_dataset: Path, tmp_path: Path, in_process: InProcessSimulation
) -> None:
    """An error in a station's code is not taken for a station that did not return."""
    config = config_for(small_dataset, "flower")
    with pytest.raises(StationFailedError, match=r"(?s)round 1: station \d+ failed: .*made up"):
        FlowerEngine(small_dataset, train=crashes).run(config, 0, tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_a_station_with_another_number_of_rows_stops_the_run(
    small_dataset: Path, tmp_path: Path, in_process: InProcessSimulation
) -> None:
    """The averaging weights use the server's counts, so both sides must have the same data."""

    def loses_a_row(model, params, examples: Examples, config, rng) -> LocalUpdate:  # noqa: ANN001
        """Train normally and report one row less."""
        update = local_train(model, params, examples, config, rng)
        return LocalUpdate(update.params, update.n_rows - 1, update.mean_loss)

    config = config_for(small_dataset, "flower")
    with pytest.raises(StationFailedError, match="prepared data changed during the run"):
        FlowerEngine(small_dataset, train=loses_a_row).run(config, 0, tmp_path / "run")


# ------------------------------------------------------------------------ messages and waiting
def test_numbers_arrive_exactly() -> None:
    """The bits of a model survive the trip, NaN and infinity included, and so does a NaN loss."""
    params = [np.array([[0.1, np.nan], [np.inf, -0.0]], dtype=np.float32), np.ones(3, np.float32)]
    sent, round_number = unpack_task(pack_task(params, 7))
    back = unpack_update(pack_update(LocalUpdate(params, 0, float("nan"))))
    assert round_number == 7 and back.n_rows == 0 and np.isnan(back.mean_loss)
    for arrived in (sent, back.params):
        assert [a.tobytes() for a in arrived] == [p.tobytes() for p in params]


class SilentGrid(InProcessGrid):
    """Clients that take every message and never answer."""

    def pull_messages(self, *args: object, **kwargs: object) -> list:  # type: ignore[override]
        """Nothing has come in."""
        return []


def test_waiting_ends_when_a_station_stays_silent_or_the_simulation_is_over() -> None:
    """A run never hangs: it gives up after its patience, or at once when Flower has stopped."""
    silent, stopped = SilentGrid(build_client_app(None), 3), Event()  # type: ignore[arg-type]
    grid = WaitingGrid(silent, stopped, patience_s=0.05)
    with pytest.raises(StationFailedError, match="gave up after 0.05 s without the replies of 2"):
        grid.pull_messages(["a", "b"])
    with pytest.raises(StationFailedError, match="1 stations to connect"):
        grid.wait_until_connected(4)
    stopped.set()
    with pytest.raises(SimulationStoppedError, match="the replies of 1 stations"):
        WaitingGrid(silent, stopped, patience_s=60).pull_messages(["a"])


# --------------------------------------------------------------------------------- the settings
@needs_ray
def test_usage_reports_are_off_even_when_the_computer_turns_them_on() -> None:
    """Flower and Ray both report their use by default; the adapter alone switches that off."""
    script = (
        "import ambagai.engine.flower_adapter\n"
        "from flwr.supercore import telemetry\n"
        "from ray._common.usage.usage_lib import usage_stats_enabled\n"
        "import urllib.request\n"
        "urllib.request.urlopen = lambda *a, **k: print('SENT')\n"
        "print(telemetry.create_event(telemetry.EventType.PING, None), usage_stats_enabled())"
    )
    turned_on = {"FLWR_TELEMETRY_ENABLED": "1", "RAY_USAGE_STATS_ENABLED": "1"}
    done = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, **turned_on},
    )
    assert done.stdout.strip() == "disabled False"


def test_the_number_of_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    """One less than the cores by default, at least one, and never more than K."""
    monkeypatch.setattr(os, "process_cpu_count", lambda: 8)
    with_values = lambda workers, k: ResolvedConfig.model_validate(  # noqa: E731
        {"engine": {"workers": workers}, "fl": {"K": k}, "selection": {"floor": {"rho": 0}}}
    )
    assert count_workers(with_values(None, 10)) == 7
    assert count_workers(with_values(None, 5)) == 5
    assert count_workers(with_values(2, 10)) == 2
    monkeypatch.setattr(os, "process_cpu_count", lambda: 1)
    assert count_workers(with_values(None, 10)) == 1


def test_ray_is_missing_only_on_windows() -> None:
    """Elsewhere the tests that need it must run, so a missing Ray is a failure and not a skip."""
    assert sys.platform == "win32" or not RAY_IS_MISSING


def test_a_missing_ray_is_explained(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the check Flower would end the whole program."""
    monkeypatch.setattr(flower_adapter, "find_spec", lambda name: None)
    with pytest.raises(NotImplementedError, match="uv sync --locked"):
        FlowerEngine(tmp_path)
