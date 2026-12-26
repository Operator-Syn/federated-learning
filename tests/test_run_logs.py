"""What a run's log says about its rounds, stations and end (plan chapter 12, "Event log")."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from ambagai.cli import EXIT_DATA, app
from ambagai.config.schema import ResolvedConfig
from ambagai.engine import native
from ambagai.engine.native import NativeEngine, run_rounds
from ambagai.engine.simulation import load_simulation
from ambagai.logging.log_files import EVENTS_FILE, LOG_FILE
from ambagai.logging.outputs import PACKAGE_LOGGER, ScreenHandler, detach
from ambagai.logging.read_events import Event, read_events, without_clock
from ambagai.models.params import distance, params_hash
from tests.small_dataset import data_overrides, small_config

BASELINE = ("engine.name=native", "selection.mechanism=baseline_fedavg", "fl.T=4")


def config_of(root: Path, *overrides: str) -> ResolvedConfig:
    """A short baseline run on the made-up dataset, with some stations offline."""
    return small_config(root, *BASELINE, "availability.scenario=S2", *overrides)


def finished_run(root: Path, folder: Path, *overrides: str) -> list[Event]:
    """Do a run and return the events of its log."""
    NativeEngine(root).run(config_of(root, *overrides), 0, folder)
    return read_events(folder / EVENTS_FILE)


def of_kind(events: list[Event], name: str) -> list[Event]:
    """The values of every event with this name."""
    return [event["data"] for event in events if event["event"] == name]


# ------------------------------------------------------------------------------------- the rounds
def test_the_log_and_the_tables_tell_the_same_rounds(small_dataset: Path, tmp_path: Path) -> None:
    """Who was selected, offline and averaged, with which weight, loss and update size."""
    events = of_kind(finished_run(small_dataset, tmp_path / "run"), "round_finished")
    rounds = pd.read_parquet(tmp_path / "run/rounds.parquet")
    stations = pd.read_parquet(tmp_path / "run/station_rounds.parquet")
    assert [event["round"] for event in events] == rounds["round"].tolist() == [1, 2, 3, 4]
    for event, (_, row) in zip(events, rounds.iterrows(), strict=True):
        assert event["online"] == list(row["available_all"])
        assert event["selected"] == list(row["selected"])
        assert event["offline"] == list(row["unreachable"])
        assert event["averaged"] == list(row["aggregated"])
        assert event["model_change"] == pytest.approx(row["model_change"])
        assert event["validation"]["ba"] == pytest.approx(row["val_ba"])
        own = stations[stations["round"] == row["round"]].set_index("station")
        for station in event["averaged"]:
            logged = event["epoch_losses"][str(station)]
            assert logged == pytest.approx(list(own.loc[station, "epoch_losses"]))
            assert event["update_sizes"][str(station)] == pytest.approx(
                own.loc[station, "update_size"]
            )
            assert event["mechanism"]["weights"][str(station)] == pytest.approx(
                own.loc[station, "weight"]
            )


def test_a_line_names_the_stations_of_a_round(small_dataset: Path, tmp_path: Path) -> None:
    """So a station can be followed in ``log.txt`` alone."""
    events = finished_run(small_dataset, tmp_path / "run")
    for event in [event for event in events if event["event"] == "round_finished"]:
        now = event["data"]
        for outcome in ("averaged", "offline"):
            names = f"{outcome} {', '.join(map(str, now[outcome]))}"
            assert (names in event["message"]) == bool(now[outcome])
        assert "failed" not in event["message"] and "rejected" not in event["message"]


def test_losses_and_distances_are_the_trainings_own(small_dataset: Path, tmp_path: Path) -> None:
    """Checked against a run with one epoch, which starts the same way, and against the models."""
    [two] = of_kind(finished_run(small_dataset, tmp_path / "2", "fl.T=1"), "round_finished")
    one_epoch = ("fl.T=1", "train.local_epochs=1")
    [one] = of_kind(finished_run(small_dataset, tmp_path / "1", *one_epoch), "round_finished")
    assert two["averaged"] == one["averaged"] != []
    for station, (first, second) in two["epoch_losses"].items():
        assert one["epoch_losses"][station] == [first] and second != first
    simulation = load_simulation(config_of(small_dataset, "fl.T=1"), 0, small_dataset)
    last = run_rounds(simulation)[0]
    start = simulation.first_params
    squares = sum(
        float(((a.astype(float) - b) ** 2).sum()) for a, b in zip(last, start, strict=True)
    )
    assert two["model_change"] == pytest.approx(squares**0.5) and squares > 0


def test_a_station_has_one_loss_per_local_epoch(small_dataset: Path, tmp_path: Path) -> None:
    """The stored mean is their mean. A station that did not train has none and no update size."""
    finished_run(small_dataset, tmp_path / "run", "train.local_epochs=3")
    stations = pd.read_parquet(tmp_path / "run/station_rounds.parquet")
    trained = stations[stations["returned"]]
    assert set(trained["epoch_losses"].map(len)) == {3}
    np.testing.assert_allclose(trained["epoch_losses"].map(np.mean), trained["train_loss"])
    assert (trained["update_size"] > 0).all()
    idle = stations[~stations["returned"]]
    assert len(idle) and set(idle["epoch_losses"].map(len)) == {0}
    assert idle["update_size"].isna().all()


def test_the_distance_between_two_models_is_one_number() -> None:
    """Differences of 3 and 4 in two different arrays give sqrt(9 + 16) = 5."""
    left = [np.array([4.0], np.float32), np.array([[6.0]], np.float32)]
    right = [np.array([1.0], np.float32), np.array([[2.0]], np.float32)]
    assert distance(left, right) == 5.0
    broken = [np.array([np.inf], np.float32), right[1]]
    assert not np.isfinite(distance(broken, right))


def test_the_end_counts_what_happened_to_every_station(small_dataset: Path, tmp_path: Path) -> None:
    """A station's outcomes add up to how often it was selected."""
    events = finished_run(small_dataset, tmp_path / "run")
    [end] = of_kind(events, "rounds_finished")
    outcomes = end["rounds_by_station_and_outcome"]
    stations = pd.read_parquet(tmp_path / "run/station_rounds.parquet")
    selected = stations["station"].value_counts().reindex(range(47), fill_value=0)
    assert np.sum(list(outcomes.values()), axis=0).tolist() == selected.tolist()
    averaged = set(stations.loc[stations["reason"] == "ok", "station"])
    assert end["never_averaged"] == sorted(set(range(47)) - averaged)
    [scores] = of_kind(events, "final_model_scored")
    summary = pd.read_json(tmp_path / "run/summary.json", typ="series")
    assert scores["test_ba"] == pytest.approx(summary["overall_test_ba"])
    assert scores["test_ba_by_station"] == summary["station_test_ba"]
    assert len([ba for ba in scores["test_ba_by_station"] if ba is not None]) > 0


# ----------------------------------------------------------------------------- the log as a whole
def test_a_log_begins_with_the_request_and_ends_with_the_run(
    small_dataset: Path, tmp_path: Path
) -> None:
    """Every setting that was changed is there, so the log can be read on its own."""
    events = finished_run(small_dataset, tmp_path / "run")
    assert (events[0]["event"], events[-1]["event"]) == ("command_started", "command_finished")
    asked = events[0]["data"]
    assert asked["options"]["seed"] == 0 and asked["options"]["try"] == 1
    assert asked["changed_settings"]["fl.T"] == {"base": 150, "used": 4}
    assert "python" in asked["versions"] and events[-1]["clock"]["seconds"] > 0


def test_equal_runs_give_equal_logs_and_the_level_changes_no_result(
    small_dataset: Path, tmp_path: Path
) -> None:
    """The events are the same once the times are left out. With DEBUG there are more of them, and
    with or without any log the final model is the same."""
    first, second = (finished_run(small_dataset, tmp_path / name) for name in "ab")
    assert without_clock(first) == without_clock(second)
    detailed = finished_run(small_dataset, tmp_path / "c", "log.level=DEBUG")
    assert len(of_kind(detailed, "round_opened")) == 4
    silent = run_rounds(load_simulation(config_of(small_dataset), 0, small_dataset))[0]
    hashes = {
        pd.read_json(tmp_path / name / "summary.json", typ="series")["final_model_hash"]
        for name in "abc"
    }
    assert hashes == {params_hash(silent)}


def test_a_stopped_run_keeps_every_round_it_played(
    small_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tables are written only at the end, so the log is all that is left of such a run."""
    real_round = native.play_round

    def stops_in_round_three(*arguments: object) -> object:
        """Play two rounds and break down."""
        if arguments[1] == 3:
            raise MemoryError("made up")
        return real_round(*arguments)  # type: ignore[arg-type]

    monkeypatch.setattr(native, "play_round", stops_in_round_three)
    with pytest.raises(MemoryError):
        finished_run(small_dataset, tmp_path / "run")
    events = read_events(tmp_path / "unfinished_run" / EVENTS_FILE)
    assert [event["round"] for event in of_kind(events, "round_finished")] == [1, 2]
    assert events[-1]["event"] == "stopped" and "play_round" in events[-1]["error"]["traceback"]


def test_a_run_names_no_station(small_dataset: Path, tmp_path: Path) -> None:
    """Stations are positions, so a run's log can be shown to anyone."""
    finished_run(small_dataset, tmp_path / "run")
    text = "".join((tmp_path / "run" / name).read_text() for name in (LOG_FILE, EVENTS_FILE))
    ids = load_simulation(config_of(small_dataset), 0, small_dataset).data.station_ids
    assert not [station for station in ids if station in text]


@pytest.mark.parametrize("damage", ["missing", "changed"])
def test_a_problem_with_one_station_names_its_position(
    small_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    """Its id is in the path of its file, but not in the message and the log."""
    root = tmp_path / "project"
    shutil.copytree(small_dataset, root)
    monkeypatch.chdir(root)
    file = root / "data/processed/clients/BHS13/train.parquet"
    file.unlink() if damage == "missing" else file.write_bytes(b"cut off")
    # The settings of the first dataset, because the copy was built with those.
    code, output = run_command(small_dataset, tmp_path / "seed_0")
    assert code == EXIT_DATA and "station 12 " in output and "BHS" not in output
    folder = tmp_path / "unfinished_seed_0"
    text = "".join((folder / name).read_text() for name in (LOG_FILE, EVENTS_FILE))
    assert "stopped: PreparedDataError" in text and "station 12 " in text and "BHS" not in text


def test_the_recipe_for_one_station_works(
    small_dataset: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The program in chapter 12 is run as it stands there, on another run and station."""
    [event, *_] = of_kind(finished_run(small_dataset, tmp_path / "run"), "round_finished")
    chapter = Path(__file__).parents[1] / "docs/plan/12-logging-outputs-reporting.md"
    text = chapter.read_text(encoding="utf-8").split("**Following one station.**")[1]
    recipe = text.split("```python\n")[1].split("```")[0]
    station = event["averaged"][0]
    recipe = recipe.replace("runs/exp1/CONDITION/seed_0", (tmp_path / "run").as_posix())
    recipe = recipe.replace("STATION = 12", f"STATION = {station}")
    exec(compile(recipe, str(chapter), "exec"), {})  # noqa: S102 (the project's own text)
    lines = capsys.readouterr().out.splitlines()
    losses = event["epoch_losses"][str(station)]
    assert len(lines) == 4 and lines[0].startswith(f"1 online averaged losses {losses} moved")


def test_class_weights_are_those_the_stations_use(small_dataset: Path, tmp_path: Path) -> None:
    """A level that a station lacks has weight 0; the others weigh the station's rows in total."""
    [event] = of_kind(finished_run(small_dataset, tmp_path / "run"), "class_weights_set")
    data = load_simulation(config_of(small_dataset), 0, small_dataset).data
    for weights, station in zip(event["weights_by_station"], data.train, strict=True):
        counts = np.bincount(station.labels, minlength=3)
        assert np.dot(weights, counts) == pytest.approx(station.n_rows)


# ------------------------------------------------------------------------------- the command line
def run_command(root: Path, out: Path, *arguments: str) -> tuple[int, str]:
    """Run ``ambagai run`` in the current folder with the settings of ``root``."""
    config = root / "run.yaml"
    config.write_text("fl: {T: 2}\n")
    sets = [part for item in (*data_overrides(root), *BASELINE[:2]) for part in ("--set", item)]
    result = CliRunner().invoke(
        app, ["run", "-c", str(config), "--seed", "0", "--out-dir", str(out), *sets, *arguments]
    )
    return result.exit_code, result.output


def test_verbose_shows_the_rounds_on_the_screen(
    small_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without it a run prints only its result."""
    monkeypatch.chdir(small_dataset)
    _, quiet = run_command(small_dataset, tmp_path / "quiet")
    code, verbose = run_command(small_dataset, tmp_path / "verbose", "--verbose")
    for handler in list(logging.getLogger(PACKAGE_LOGGER).handlers):
        if isinstance(handler, ScreenHandler):
            detach(handler)
    assert code == 0
    assert "ambagai: round 2:" in verbose and "ambagai: round 2:" not in quiet


def test_a_run_that_cannot_start_says_where_its_log_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Here the data was never built."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "groups.csv").write_text("medicine,display_name,group\n")
    code, output = run_command(tmp_path, tmp_path / "seed_0")
    assert code == EXIT_DATA and "data build" in output
    log = tmp_path / "unfinished_seed_0" / LOG_FILE
    assert f"log: {log}" in output
    assert "stopped: PreparedDataError" in log.read_text()
