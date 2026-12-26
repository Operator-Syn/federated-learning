"""What the log says about everything a run fixes before round 1 (plan chapter 12, "Event log")."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ambagai.availability.draw import RunAvailability
from ambagai.availability.events import log_availability, longest_outages
from ambagai.config.schema import ResolvedConfig, TimingConfig, TrainConfig
from ambagai.engine.seeds import derive_streams
from ambagai.engine.simulation import Simulation, load_simulation
from ambagai.logging.log_files import EVENTS_FILE, LOG_FILE, LogFiles
from ambagai.logging.read_events import Event, read_events, without_clock
from ambagai.models.params import params_hash
from ambagai.timing.draws import StationSpeeds, draw_station_speeds, lognormal_bounds
from ambagai.timing.events import log_speeds
from ambagai.training.centralized import CentralizedRun, train_centralized
from ambagai.training.events import log_run_data
from ambagai.training.stations import PooledExamples, RunData
from tests.small_dataset import small_config
from tests.test_centralized_training import SHUFFLE_STATION, STATIONS, VALIDATION, new_model
from tests.training_fixtures import flat_examples

BASELINE = ("engine.name=native", "selection.mechanism=baseline_fedavg", "fl.T=20")
NOISY = ("timing.per_round_jitter=0.5", "timing.timeout_reachable=true")
START_EVENTS = [
    "prepared_data_checked",
    "model_built",
    "run_data_loaded",
    "class_weights_set",
    "mechanism_built",
    "availability_drawn",
    "speeds_drawn",
    "deadline_set",
    "round_times_fixed",
]


def config_of(root: Path, *overrides: str) -> ResolvedConfig:
    """A baseline run on the made-up dataset."""
    return small_config(root, *BASELINE, *overrides)


def logged_start(root: Path, folder: Path, *overrides: str) -> tuple[Simulation, list[Event]]:
    """Prepare a run with a log open and return what it prepared and logged."""
    folder.mkdir(exist_ok=True)
    with LogFiles(folder):
        simulation = load_simulation(config_of(root, *overrides), 0, root)
    return simulation, read_events(folder / EVENTS_FILE)


def data_of(events: list[Event], name: str) -> Event:
    """The values of the one event with this name."""
    [event] = [event for event in events if event["event"] == name]
    return event["data"]


# ------------------------------------------------------------------------------- the start of a run
def test_every_part_logs_once_in_the_order_it_happens(small_dataset: Path, tmp_path: Path) -> None:
    """One event per part, so nobody has to guess which of two is the run's."""
    _, events = logged_start(small_dataset, tmp_path)
    assert [event["event"] for event in events if event["level"] == "INFO"] == START_EVENTS


def test_the_log_agrees_with_what_the_run_uses(small_dataset: Path, tmp_path: Path) -> None:
    """The logged numbers are the run's own, recomputed here from the prepared run."""
    simulation, events = logged_start(small_dataset, tmp_path, "availability.scenario=S2")
    data, conditions = simulation.data, simulation.conditions
    loaded = data_of(events, "run_data_loaded")
    assert [sum(levels) for levels in loaded["training_levels_by_station"]] == list(data.n_train)
    assert sum(loaded["validation_levels"]) == data.validation.examples.n_rows
    built = data_of(events, "model_built")
    assert built["first_weights_sha256"] == params_hash(simulation.first_params)
    assert built["bytes"] == simulation.config.timing.model_size
    drawn = data_of(events, "availability_drawn")
    online = conditions.availability.online
    assert drawn["rounds_online_by_station"] == list(online.sum(axis=0))
    assert sum(len(tier["stations"]) for tier in drawn["tiers"].values()) == online.shape[1]
    assert data_of(events, "deadline_set")["deadline"] == pytest.approx(conditions.timing.deadline)


def test_a_log_changes_nothing_a_run_starts_with(small_dataset: Path, tmp_path: Path) -> None:
    """The same data, draws and weights with and without a log, and every stream at one place."""
    logged, _ = logged_start(small_dataset, tmp_path, *NOISY)
    silent = load_simulation(config_of(small_dataset, *NOISY), 0, small_dataset)
    assert params_hash(logged.first_params) == params_hash(silent.first_params)
    first, second = logged.conditions, silent.conditions
    np.testing.assert_array_equal(first.availability.online, second.availability.online)
    np.testing.assert_array_equal(first.round_times.times, second.round_times.times)
    for name in ("model_init", "availability", "timing", "baseline_select", "round_noise"):
        after_log, after_silence = getattr(logged.streams, name), getattr(silent.streams, name)
        assert after_log.bit_generator.state == after_silence.bit_generator.state


def test_equal_starts_give_equal_logs(small_dataset: Path, tmp_path: Path) -> None:
    """Without the times, the two logs are the same."""
    _, first = logged_start(small_dataset, tmp_path / "first")
    _, second = logged_start(small_dataset, tmp_path / "second")
    assert without_clock(first) == without_clock(second)


def test_the_log_names_no_station(small_dataset: Path, tmp_path: Path) -> None:
    """A run's log can be shared: stations are positions in it."""
    simulation, _ = logged_start(small_dataset, tmp_path)
    text = (tmp_path / EVENTS_FILE).read_text() + (tmp_path / LOG_FILE).read_text()
    assert not [station for station in simulation.data.station_ids if station in text]


def test_noise_is_logged_only_when_it_is_on(small_dataset: Path, tmp_path: Path) -> None:
    """The main runs say that the times stay the same; the sensitivity run counts late stations."""
    _, plain = logged_start(small_dataset, tmp_path / "plain")
    assert data_of(plain, "round_times_fixed") == {"noise_level": 0.0, "noise": {}}
    simulation, noisy = logged_start(small_dataset, tmp_path / "noisy", *NOISY)
    noise = data_of(noisy, "round_times_fixed")["noise"]
    assert noise["late_station_rounds"] == simulation.conditions.round_times.late().sum()
    assert data_of(noisy, "deadline_set")["late_updates_dropped"] is True


# ------------------------------------------------------------------------------------- availability
def availability_of(online: np.ndarray) -> RunAvailability:
    """A made-up draw of a few stations, the first of them in the low tier."""
    n_stations = online.shape[1]
    return RunAvailability(
        scenario="S2",
        assignment="records",
        station_ids=tuple(f"BHS{i:02d}" for i in range(n_stations)),
        tiers=("low",) + ("high",) * (n_stations - 1),
        probabilities=np.full(n_stations, 0.5),
        online=online,
    )


def test_the_longest_outage_is_counted_in_rounds() -> None:
    """At the start, in the middle and at the end of a run; 0 for a station that never failed."""
    offline = np.array([[1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 0], [1, 1, 0]], dtype=bool)
    assert longest_outages(~offline).tolist() == [2, 2, 0]


def test_what_no_mechanism_can_make_up_for_is_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    """A round without any station, and a station without any round."""
    online = np.array([[1, 0], [0, 0], [1, 0]], dtype=bool)
    with caplog.at_level(logging.INFO):
        log_availability(availability_of(online))
    warnings = {
        record.event_name: record.event_data  # pyright: ignore[reportAttributeAccessIssue]
        for record in caplog.records
        if record.levelno == logging.WARNING
    }
    assert warnings["rounds_with_nobody_online"]["rounds"].tolist() == [2]
    assert warnings["stations_never_online"]["stations"].tolist() == [1]


# ------------------------------------------------------------------------------------------- speeds
def test_clipped_stations_are_named(caplog: pytest.LogCaptureFixture) -> None:
    """The stations on a bound are the ones whose value was moved there."""
    config = TimingConfig(clip_percentiles=(40, 60))
    speeds = draw_station_speeds(config, 47, derive_streams(0).timing)
    with caplog.at_level(logging.INFO):
        log_speeds(speeds, config)
    clipped = caplog.records[-1].event_data["drawn_from"]["clipped"]["bandwidth"]  # pyright: ignore[reportAttributeAccessIssue]
    low, high = lognormal_bounds(config.median_bandwidth, config.sigma, config.clip_percentiles)
    inside = (speeds.bandwidth > low) & (speeds.bandwidth < high)
    assert clipped["low"].size and clipped["high"].size
    assert clipped["low"].size + clipped["high"].size == (~inside).sum()


def test_measured_speeds_name_their_file(caplog: pytest.LogCaptureFixture) -> None:
    """The trace option has no distribution, so nothing is said about clipping."""
    config = TimingConfig(option="trace", trace_file="devices.csv")
    with caplog.at_level(logging.INFO):
        log_speeds(StationSpeeds(np.array([1.0, 2.0]), np.array([3.0, 4.0])), config)
    assert caplog.records[-1].event_data["drawn_from"] == {"trace_file": "devices.csv"}  # pyright: ignore[reportAttributeAccessIssue]


# --------------------------------------------------------------------------------------------- data
def test_a_station_without_rows_is_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    """Its updates have no weight, which is easy to miss among 47 stations."""
    pooled = PooledExamples(VALIDATION, np.zeros(VALIDATION.n_rows, dtype=np.int64))
    data = RunData(
        station_ids=("BHS01", "BHS02"),
        train=(flat_examples(6), flat_examples(0)),
        validation=pooled,
        test=pooled,
        shares=pd.DataFrame(),
    )
    with caplog.at_level(logging.INFO):
        log_run_data(data, "flat")
    loaded, warning = caplog.records
    lacking = loaded.event_data["stations_lacking_a_level"]  # pyright: ignore[reportAttributeAccessIssue]
    assert lacking == {"below_usual": [1], "usual": [1], "surge": [1]}
    assert warning.levelno == logging.WARNING
    assert warning.event_data["stations"].tolist() == [1]  # pyright: ignore[reportAttributeAccessIssue]


# ---------------------------------------------------------------------------------- pooled training
def pooled_run(epochs: int) -> CentralizedRun:
    """Train the reference model on a few made-up stations."""
    model = new_model()
    start = [values.detach().numpy().copy() for values in model.parameters()]
    stream = derive_streams(0).local(SHUFFLE_STATION, 0)
    return train_centralized(model, start, STATIONS, VALIDATION, TrainConfig(), epochs, stream)


def test_pooled_training_logs_every_epoch_and_changes_nothing(tmp_path: Path) -> None:
    """The curve in the log is the curve of the result, and the weights are those without a log."""
    with LogFiles(tmp_path):
        run = pooled_run(epochs=3)
    events = read_events(tmp_path / EVENTS_FILE)
    epochs = [event["data"] for event in events if event["event"] == "pooled_epoch_finished"]
    assert [epoch["train_loss"] for epoch in epochs] == pytest.approx(
        [record.train_loss for record in run.epochs]
    )
    assert data_of(events, "pooled_training_started")["rows"] == 51
    last_weights = data_of(events, "pooled_training_finished")["weights_sha256"]
    assert last_weights == params_hash(run.params) == params_hash(pooled_run(epochs=3).params)
