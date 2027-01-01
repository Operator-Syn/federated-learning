"""The Flower engine against the native one, without worker processes (T-ENG-06, #71).

The client app, the strategy and the waiting are the real ones; only Flower's transport is replaced
(:mod:`tests.in_process_grid`). ``test_engine_flower_processes.py`` repeats the main points with
Flower's own simulation.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from threading import Event

import numpy as np
import pandas as pd
import pytest

from ambagai.config.registry import MECHANISMS
from ambagai.config.schema import ResolvedConfig
from ambagai.engine import flower_adapter, updates
from ambagai.engine.attempts import StationTraining
from ambagai.engine.flower import attempt_files, runtime
from ambagai.engine.flower.grid import SimulationStoppedError, WaitingGrid
from ambagai.engine.flower.messages import (
    StationFailedError,
    pack_task,
    pack_training,
    unpack_task,
    unpack_training,
)
from ambagai.engine.flower.runtime import count_workers
from ambagai.engine.flower.station import TrainStation, build_client_app
from ambagai.engine.flower_adapter import FlowerEngine
from ambagai.engine.native import NativeEngine
from ambagai.logging.read_events import read_events, without_clock
from ambagai.logging.training_failures import FailedAttempt
from ambagai.training import stations
from ambagai.training.examples import Examples
from ambagai.training.local import LocalUpdate
from tests.engine_faults import (
    FailsAtFirst,
    always_fails,
    breaks_at_bhs05,
    fails_at_bhs05,
    loses_a_row_at_bhs05,
    trains_badly,
)
from tests.in_process_grid import InProcessGrid, InProcessSimulation
from tests.needs_ray import RAY_IS_MISSING, WITHOUT_RAY, needs_ray
from tests.run_folders import differing_files
from tests.small_dataset import small_config
from tests.stand_in_selector import STAND_IN, registered_stand_in

# These say which engine ran, when and where, and which config that makes.
ENGINE_FILES = {
    "config.resolved.yaml",
    "events.jsonl",
    "log.txt",
    "provenance.json",
    "summary.json",
}
COUNTS = [
    "n_failed_attempts",
    "n_recovered_trainings",
    "n_skipped_trainings",
    "has_skipped_trainings",
]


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
    timed = {"events.jsonl", "log.txt", "provenance.json"}
    assert differing_files(tmp_path / "1", tmp_path / "2") <= timed
    # Even the logs say the same once the times are left out.
    logs = [without_clock(read_events(tmp_path / name / "events.jsonl")) for name in "12"]
    assert logs[0] == logs[1]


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
    by_round = zip(rounds["round"], rounds["returned"], strict=True)
    returned = [(number, station) for number, stations in by_round for station in stations]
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


@pytest.mark.parametrize(
    ("train", "column"),
    [(breaks_at_bhs05, "rejected"), (fails_at_bhs05, "failed")],
    ids=["broken_update", "failure"],
)
def test_a_mechanism_learns_the_same_from_a_broken_station_on_both_engines(
    small_dataset: Path,
    tmp_path: Path,
    in_process: InProcessSimulation,
    monkeypatch: pytest.MonkeyPatch,
    train: TrainStation,
    column: str,
) -> None:
    """The mechanism hears whether station 4 answered, gets its earlier selections and gives it no
    weight. Its logged state is the same, so nothing about that depends on the engine."""
    monkeypatch.setattr(updates, "local_train", train)
    everyone_online = ("fl.K=20", "fl.T=5", "availability.scenario=S0")
    with registered_stand_in():
        stand_in = (f"selection.mechanism={STAND_IN}", "selection.floor.rho=0")
        overrides = (*everyone_online, *stand_in)
        native, flower = tmp_path / "native", tmp_path / "flower"
        NativeEngine(small_dataset).run(config_for(small_dataset, "native", *overrides), 3, native)
        engine = FlowerEngine(small_dataset, train=train)
        engine.run(config_for(small_dataset, "flower", *overrides), 3, flower)
    assert differing_files(native, flower) <= ENGINE_FILES
    assert pd.read_parquet(flower / "rounds.parquet")[column].map(len).sum() > 0


def test_a_station_without_rows_has_no_say_on_either_engine(
    small_dataset: Path,
    tmp_path: Path,
    in_process: InProcessSimulation,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It answers with the model it got and n(s) = 0, so its weight is 0."""
    real = stations._station_rows

    def without_bhs05(files, view, station_ids, position: int) -> Examples:  # noqa: ANN001
        """Read the rows, and none for station 4."""
        rows = real(files, view, station_ids, position)
        keep = 0 if position == 4 else rows.n_rows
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


# ----------------------------------------------------------------------------- failing stations
FAILURES_FILE = "training_failures.parquet"
EVERYONE = ("fl.K=47", "availability.scenario=S0", "fl.T=3")


def run_both_with(
    train: Callable[[], TrainStation],
    root: Path,
    out: Path,
    monkeypatch: pytest.MonkeyPatch,
    *overrides: str,
) -> tuple[Path, Path]:
    """Run both engines with another training function, a new one for each."""
    with monkeypatch.context() as patch:
        patch.setattr(updates, "local_train", train())
        NativeEngine(root).run(config_for(root, "native", *overrides), 3, out / "native")
    config = config_for(root, "flower", *overrides)
    FlowerEngine(root, train=train()).run(config, 3, out / "flower")
    return out / "native", out / "flower"


def test_a_station_that_fails_twice_is_skipped_and_the_run_goes_on(
    small_dataset: Path,
    tmp_path: Path,
    in_process: InProcessSimulation,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Station 4 fails in every round. The others are averaged, the round lasts until D, and both
    engines record it the same way in every table."""
    native, flower = run_both_with(
        lambda: fails_at_bhs05, small_dataset, tmp_path, monkeypatch, *EVERYONE
    )
    assert differing_files(native, flower) <= ENGINE_FILES
    rounds = pd.read_parquet(flower / "rounds.parquet")
    summary = pd.read_json(flower / "summary.json", typ="series")
    assert all(list(stations) == [4] for stations in rounds["failed"])
    assert all(len(stations) == 46 for stations in rounds["returned"])
    assert (rounds["duration"] == summary["D"]).all()
    table = pd.read_parquet(flower / "station_rounds.parquet")
    failed = table[table["station"] == 4]
    assert set(failed["reason"]) == {"failed"} and not failed["returned"].any()
    assert (failed["weight"] == 0).all()


def test_every_failed_try_is_on_record(
    small_dataset: Path,
    tmp_path: Path,
    in_process: InProcessSimulation,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The table has a row per try and the log a traceback, both without folder names. The summary
    marks the run and the log says at the end that it should be repeated."""
    folders = run_both_with(lambda: fails_at_bhs05, small_dataset, tmp_path, monkeypatch, *EVERYONE)
    message = "made up in 'code.py'"
    for folder in folders:
        failures = pd.read_parquet(folder / FAILURES_FILE)
        assert failures["round"].tolist() == [1, 1, 2, 2, 3, 3]
        assert failures["attempt"].tolist() == [1, 2] * 3
        for column, value in [
            ("station", 4),
            ("kind", "error"),
            ("error", "ArithmeticError"),
            ("message", message),
            ("outcome", "skipped"),
        ]:
            assert set(failures[column]) == {value}
        summary = pd.read_json(folder / "summary.json", typ="series")
        assert summary[COUNTS].tolist() == [6, 0, 3, True]
        log = (folder / "log.txt").read_text()
        tried = f"round 1: station 4, try 1 failed (ArithmeticError: {message}); trying again"
        assert tried in log and "try 2 failed" in log and "skipped in this round" in log
        assert 'File "engine_faults.py"' in log and "someone" not in log
        assert "3 times a round went on without a station" in log


def test_a_passing_problem_leaves_every_result_as_it_was(
    small_dataset: Path,
    tmp_path: Path,
    in_process: InProcessSimulation,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every first try fails after it used the random stream; the second gives what the first would
    have given, so only the record of the failures differs from a run without any."""
    plain = tmp_path / "plain"
    NativeEngine(small_dataset).run(config_for(small_dataset, "native"), 3, plain)
    native, flower = run_both_with(FailsAtFirst, small_dataset, tmp_path, monkeypatch)
    assert differing_files(native, flower) <= ENGINE_FILES
    # provenance.json holds the time in whole seconds, so it can be the same for two quick runs.
    different = differing_files(plain, native) - {"provenance.json"}
    assert different == {"log.txt", "events.jsonl", "summary.json", FAILURES_FILE}
    results = [pd.read_json(f / "summary.json", typ="series") for f in (plain, native)]
    trained = int(pd.read_parquet(plain / "rounds.parquet")["returned"].map(len).sum())
    assert results[0][COUNTS].tolist() == [0, 0, 0, False]
    assert results[1][COUNTS].tolist() == [trained, trained, 0, False]
    assert results[0].drop(COUNTS).to_dict() == results[1].drop(COUNTS).to_dict()
    log = (flower / "log.txt").read_text()
    assert "the next try worked" in log and "went on without a station" not in log


def test_the_model_carries_over_when_every_station_fails(
    small_dataset: Path,
    tmp_path: Path,
    in_process: InProcessSimulation,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Like a round in which nobody is online."""
    native, flower = run_both_with(
        lambda: always_fails, small_dataset, tmp_path, monkeypatch, "fl.T=3"
    )
    assert differing_files(native, flower) <= ENGINE_FILES
    rounds = pd.read_parquet(flower / "rounds.parquet")
    assert rounds["returned"].map(len).sum() == 0 and rounds["failed"].map(len).sum() > 0
    assert rounds["val_loss"].nunique() == 1 and (rounds["weight_sum"] == 0).all()


def test_a_station_with_another_number_of_rows_is_skipped(
    small_dataset: Path,
    tmp_path: Path,
    in_process: InProcessSimulation,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The averaging weights use the server's counts, so its update would get the wrong weight."""
    native, flower = run_both_with(
        lambda: loses_a_row_at_bhs05, small_dataset, tmp_path, monkeypatch, *EVERYONE
    )
    assert differing_files(native, flower) <= ENGINE_FILES
    failures = pd.read_parquet(flower / FAILURES_FILE)
    assert set(failures["error"]) == {"RowCountError"} and set(failures["station"]) == {4}
    assert failures["message"].str.contains("the prepared data changed").all()


def test_an_error_around_the_training_still_stops_the_run(
    small_dataset: Path,
    tmp_path: Path,
    in_process: InProcessSimulation,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A full disk, for example, is not a station's failure. No folder looks finished."""

    def disk_is_full(path: Path) -> None:
        """Refuse to make a file."""
        raise OSError("no space left on device")

    monkeypatch.setattr(attempt_files.Path, "touch", disk_is_full)
    with pytest.raises(StationFailedError, match=r"(?s)round 1: station \d+ failed: .*no space"):
        FlowerEngine(small_dataset).run(config_for(small_dataset, "flower"), 0, tmp_path / "run")
    assert not (tmp_path / "run").exists()


# ------------------------------------------------------------------------ messages and waiting
LOST = FailedAttempt(2, "worker_died", "the worker process ended during the training")


def test_a_failed_training_arrives_without_an_update() -> None:
    """All that a skipped station sends is what went wrong."""
    training = StationTraining(None, (LOST, LOST))
    assert unpack_training(pack_training(training)) == training


def test_numbers_arrive_exactly() -> None:
    """The bits of a model survive the trip, NaN and infinity included, and so does a NaN loss."""
    params = [np.array([[0.1, np.nan], [np.inf, -0.0]], dtype=np.float32), np.ones(3, np.float32)]
    sent, round_number, n_rows = unpack_task(pack_task(params, 7, 120))
    training = StationTraining(LocalUpdate(params, 0, float("nan")), (LOST,))
    received = unpack_training(pack_training(training))
    back = received.update
    assert (round_number, n_rows) == (7, 120) and received.failures == (LOST,)
    assert back is not None and back.n_rows == 0 and np.isnan(back.mean_loss)
    for arrived in (sent, back.params):
        assert [a.tobytes() for a in arrived] == [p.tobytes() for p in params]


class SilentGrid(InProcessGrid):
    """Clients that take every message and never answer."""

    def pull_messages(self, *args: object, **kwargs: object) -> list:  # type: ignore[override]
        """Nothing has come in."""
        return []


def test_waiting_ends_when_a_station_stays_silent_or_the_simulation_is_over() -> None:
    """A run never hangs. Silent workers are replaced twice, once per try, before it gives up, and
    it ends at once when Flower has stopped."""
    silent, stopped = SilentGrid(build_client_app(None), 3), Event()  # type: ignore[arg-type]
    replaced: list[str] = []
    grid = WaitingGrid(silent, stopped, 0.05, lambda: replaced.append("workers"))
    with pytest.raises(StationFailedError, match="gave up after 0.15 s without the replies of 2"):
        grid.pull_messages(["a", "b"])
    assert len(replaced) == 2
    with pytest.raises(StationFailedError, match="1 stations to connect"):
        grid.wait_until_connected(4)
    stopped.set()
    with pytest.raises(SimulationStoppedError, match="the replies of 1 stations"):
        WaitingGrid(silent, stopped, 60, lambda: None).pull_messages(["a"])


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


# ---------------------------------------------------------------------------------------- the log
def test_both_engines_log_the_same_events(
    small_dataset: Path, tmp_path: Path, in_process: InProcessSimulation
) -> None:
    """Only the first event differs, because it says which engine was asked for."""
    engines = {"native": NativeEngine, "flower": FlowerEngine}
    logs = []
    for name, engine in engines.items():
        engine(small_dataset).run(config_for(small_dataset, name), 0, tmp_path / name)
        logs.append(without_clock(read_events(tmp_path / name / "events.jsonl")))
    assert logs[0][1:] == logs[1][1:]
    assert len([event for event in logs[0] if event["event"] == "round_finished"]) == 10


def test_an_error_of_flower_reaches_the_log(caplog: pytest.LogCaptureFixture) -> None:
    """Its progress lines do not. Afterwards Flower prints by itself again."""
    flower = logging.getLogger("flwr")
    before = flower.level, flower.handlers
    with caplog.at_level(logging.INFO, "ambagai"), runtime._errors_of_flower_in_the_log():
        flower.info("starting")
        flower.error("the superlink is gone")
    [record] = [r for r in caplog.records if r.name.startswith("ambagai")]
    assert (record.levelname, record.getMessage()) == ("ERROR", "the superlink is gone")
    assert (flower.level, flower.handlers) == before


def test_a_run_keeps_what_flower_reports(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The simulation is started where the log listens."""

    def reports_an_error(*_: object) -> None:
        """Stand in for a simulation that Flower complains about."""
        logging.getLogger("flwr").error("the superlink is gone")

    monkeypatch.setattr(runtime, "run_to_the_end", reports_an_error)
    with caplog.at_level(logging.INFO, "ambagai"), pytest.raises(IndexError):
        runtime.simulate(ResolvedConfig(), runtime.ClientApp(), 47, lambda grid: None, tmp_path)
    assert "the superlink is gone" in [
        record.getMessage() for record in caplog.records if record.name.startswith("ambagai")
    ]
