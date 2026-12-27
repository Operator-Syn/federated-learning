"""What the log says about everything a run fixes before round 1 (plan chapter 12, "Event log")."""

from __future__ import annotations

import logging
import pickle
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
from ambagai.models.build import build_model
from ambagai.models.events import log_model
from ambagai.models.inputs import InputShape
from ambagai.models.params import get_params, params_hash
from ambagai.timing.draws import draw_station_speeds, lognormal_bounds
from ambagai.timing.events import log_deadline, log_round_times, log_speeds
from ambagai.training.centralized import CentralizedRun, EpochRecord, train_centralized
from ambagai.training.events import log_pooled_end, log_run_data
from ambagai.training.prepared import find_prepared_data
from ambagai.training.stations import PooledExamples, RunData, read_input_shape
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


def values_of(record: logging.LogRecord) -> Event:
    """The values of an event that was not written to a file."""
    return record.event_data  # pyright: ignore[reportAttributeAccessIssue]


# ------------------------------------------------------------------------------- the start of a run
def test_every_part_logs_once_in_the_order_it_happens(small_dataset: Path, tmp_path: Path) -> None:
    """One event per part, so nobody has to guess which of two is the run's."""
    _, events = logged_start(small_dataset, tmp_path)
    assert [event["event"] for event in events if event["level"] == "INFO"] == START_EVENTS


def test_the_log_agrees_with_what_the_run_uses(small_dataset: Path, tmp_path: Path) -> None:
    """The logged numbers are the run's own, worked out here once more from the prepared run."""
    simulation, events = logged_start(small_dataset, tmp_path, "availability.scenario=S2", "fl.K=7")
    data, conditions = simulation.data, simulation.conditions
    loaded = data_of(events, "run_data_loaded")
    # Codes and names written out, and counted without the code under test.
    assert loaded["level_names"] == ["below_usual", "usual", "surge"]
    for levels, station in zip(loaded["training_levels_by_station"], data.train, strict=True):
        assert levels == [int((station.labels == code).sum()) for code in (0, 1, 2)]
    assert loaded["training_levels"] == np.sum(loaded["training_levels_by_station"], 0).tolist()
    for name, pooled in (("validation_levels", data.validation), ("test_levels", data.test)):
        assert loaded[name] == [int((pooled.examples.labels == code).sum()) for code in (0, 1, 2)]
    mechanism = data_of(events, "mechanism_built")
    assert (mechanism["K"], mechanism["stream"]) == (7, "baseline_select")
    # The baseline does not know who is online, and the line for the reader says so too.
    assert mechanism["sees_availability"] is False
    [line] = [e["message"] for e in events if e["event"] == "mechanism_built"]
    assert line.endswith("may choose every station")
    built = data_of(events, "model_built")
    assert built["first_weights_sha256"] == params_hash(simulation.first_params)
    assert built["bytes"] == simulation.config.timing.model_size
    drawn = data_of(events, "availability_drawn")
    online = conditions.availability.online
    assert drawn["rounds_online_by_station"] == list(online.sum(axis=0))
    assert drawn["longest_outage_by_station"] == longest_outages(online).tolist()
    assert drawn["online_per_round"]["min"] == online.sum(axis=1).min()
    assert drawn["online_per_round"]["max"] == online.sum(axis=1).max()
    chances = {"high": 0.878, "medium": 0.791, "low": 0.469}
    assert {name: tier["assigned"] for name, tier in drawn["tiers"].items()} == chances
    for name, tier in drawn["tiers"].items():
        members = [s for s, own in enumerate(conditions.availability.tiers) if own == name]
        assert tier["stations"] == members
        assert tier["observed"] == pytest.approx(online[:, members].mean())
        assert tier["observed"] != tier["assigned"]


def test_the_log_explains_every_station_time(small_dataset: Path, tmp_path: Path) -> None:
    """d(s) = n(s) x E x u(s) + B / b(s) with the logged numbers alone, and who is over D."""
    short = ("timing.deadline_scale=0.5", "train.local_epochs=3")
    _, events = logged_start(small_dataset, tmp_path, *short)
    speeds, set_ = data_of(events, "speeds_drawn"), data_of(events, "deadline_set")
    rows = np.sum(data_of(events, "run_data_loaded")["training_levels_by_station"], axis=1)
    training = rows * set_["local_epochs"] * np.array(speeds["time_per_sample_by_station"])
    upload = set_["model_size"] / np.array(speeds["bandwidth_by_station"])
    assert set_["local_epochs"] == 3
    np.testing.assert_allclose(set_["training_time_by_station"], training, rtol=1e-4)
    np.testing.assert_allclose(set_["upload_time_by_station"], upload, rtol=1e-6)
    np.testing.assert_allclose(set_["round_time_by_station"], training + upload, rtol=1e-6)
    assert set_["upload_share"]["median"] == pytest.approx(np.median(upload / (training + upload)))
    assert set_["deadline"] == pytest.approx(0.5 * 1.5 * np.percentile(training + upload, 90))
    assert (
        set_["slower_than_deadline"]
        == np.flatnonzero(training + upload > set_["deadline"]).tolist()
    )
    assert 0 < len(set_["slower_than_deadline"]) < 47


def test_the_log_says_that_the_bandwidth_is_not_set_yet(
    small_dataset: Path, tmp_path: Path
) -> None:
    """With the starting value the upload takes nearly all the time. Any other says nothing."""
    _, events = logged_start(small_dataset, tmp_path / "placeholder", "timing.median_bandwidth=1.0")
    [warning] = [e for e in events if e["event"] == "bandwidth_is_a_placeholder"]
    assert warning["level"] == "WARNING" and "M4" in warning["message"]
    assert data_of(events, "speeds_drawn")["drawn_from"]["median_bandwidth"] == 1
    _, events = logged_start(small_dataset, tmp_path / "set", "timing.median_bandwidth=70")
    assert not [e for e in events if e["event"] == "bandwidth_is_a_placeholder"]


def test_the_settings_behind_the_speeds_are_the_runs_own(
    small_dataset: Path, tmp_path: Path
) -> None:
    """Every one gets another value than the default and than the others."""
    settings = {"median_time_per_sample": 2.0, "median_bandwidth": 70.0, "sigma": 0.6}
    overrides = [f"timing.{name}={value}" for name, value in settings.items()]
    _, events = logged_start(small_dataset, tmp_path, *overrides)
    origin = data_of(events, "speeds_drawn")["drawn_from"]
    assert {name: origin[name] for name in settings} == settings
    assert origin["clip_percentiles"] == [5, 95]


def test_the_log_holds_the_setting_behind_long_outages(small_dataset: Path, tmp_path: Path) -> None:
    """S3 makes an offline station tend to stay offline."""
    overrides = ("availability.scenario=S3", "availability.S3_stickiness=0.8")
    _, events = logged_start(small_dataset, tmp_path, *overrides)
    drawn = data_of(events, "availability_drawn")
    assert drawn["settings"]["availability"]["S3_stickiness"] == 0.8
    assert drawn["settings"]["tiers"]["probabilities"] == [0.878, 0.791, 0.469]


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


def test_an_event_changes_nothing_it_is_given(small_dataset: Path) -> None:
    """Every function that logs gets the same start twice. What it is given stays bit for bit."""
    config = config_of(small_dataset, *NOISY)
    simulation = load_simulation(config, 0, small_dataset)
    conditions, data = simulation.conditions, simulation.data

    def arrays() -> bytes:
        """Everything that the functions could reach, as one text of bytes."""
        rows = [*data.train, data.validation.examples, data.test.examples]
        parts = [array for own in rows for array in (*own.inputs, own.labels)]
        parts += [conditions.availability.online, conditions.availability.probabilities]
        parts += [*conditions.timing.speeds, conditions.timing.round_times]
        parts += [conditions.round_times.times, *get_params(simulation.model)]
        return pickle.dumps([np.array(part) for part in parts])

    before = arrays()
    shape = InputShape(flat=1, step=1, static=1)
    log_run_data(data, "flat")
    log_model(simulation.model, config.model, shape)
    log_availability(conditions.availability, config)
    log_speeds(conditions.timing.speeds, "lognormal", {})
    log_deadline(conditions.timing, config)
    log_round_times(conditions.round_times)
    assert arrays() == before


def test_the_stations_do_not_log_the_start_again(
    small_dataset: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The Flower stations find the data and build the model too, in the same process here."""
    config = config_of(small_dataset)
    with caplog.at_level(logging.INFO):
        files = find_prepared_data(config, small_dataset)
        build_model(config.model, read_input_shape(files), derive_streams(0).model_init)
    assert not caplog.records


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
    late = simulation.conditions.round_times.late()
    assert noise["late_station_rounds"] == late.sum()
    assert noise["late_rounds_by_station"] == late.sum(axis=0).tolist()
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
        log_availability(availability_of(online), ResolvedConfig())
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
    config = TimingConfig(clip_percentiles=(30, 60))
    with caplog.at_level(logging.INFO):
        speeds = draw_station_speeds(config, 47, derive_streams(0).timing)
    clipped = values_of(caplog.records[-1])["drawn_from"]["clipped"]["bandwidth"]
    low, high = lognormal_bounds(config.median_bandwidth, config.sigma, config.clip_percentiles)
    assert clipped["low"].tolist() == np.flatnonzero(speeds.bandwidth <= low).tolist() != []
    assert clipped["high"].tolist() == np.flatnonzero(speeds.bandwidth >= high).tolist() != []


def test_measured_speeds_name_their_file(caplog: pytest.LogCaptureFixture, tmp_path: Path) -> None:
    """The trace option has no distribution, so nothing is said about clipping."""
    trace = tmp_path / "devices.csv"
    trace.write_text("time_per_sample,bandwidth\n1,3\n2,4\n")
    config = TimingConfig(option="trace", trace_file=str(trace))
    with caplog.at_level(logging.INFO):
        draw_station_speeds(config, 2, derive_streams(0).timing)
    assert values_of(caplog.records[-1])["drawn_from"] == {"trace_file": str(trace)}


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


def test_the_best_pooled_epoch_is_the_one_with_the_highest_score(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Of the scores 0.5, 0.7 and 0.6 the second is the best, and neither the first nor the last."""
    curve = [EpochRecord(epoch, 1.0, 0.9, ba) for epoch, ba in ((1, 0.5), (2, 0.7), (3, 0.6))]
    with caplog.at_level(logging.INFO):
        log_pooled_end(CentralizedRun([np.zeros(2)], curve), seconds=1.0)
    logged = values_of(caplog.records[-1])
    assert (logged["best_epoch"], logged["best_val_ba"], logged["epochs"]) == (2, 0.7, 3)


def test_pooled_training_logs_every_epoch_and_changes_nothing(tmp_path: Path) -> None:
    """The curve in the log is the curve of the result, and the weights are those without a log."""
    with LogFiles(tmp_path):
        run = pooled_run(epochs=3)
    events = read_events(tmp_path / EVENTS_FILE)
    epochs = [event["data"] for event in events if event["event"] == "pooled_epoch_finished"]
    for name in ("train_loss", "val_ba"):
        curve = [getattr(record, name) for record in run.epochs]
        assert [epoch[name] for epoch in epochs] == pytest.approx(curve)
    assert data_of(events, "pooled_training_started")["rows"] == 51
    last_weights = data_of(events, "pooled_training_finished")["weights_sha256"]
    assert last_weights == params_hash(run.params) == params_hash(pooled_run(epochs=3).params)
