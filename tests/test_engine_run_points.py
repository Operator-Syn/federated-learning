"""A run that was stopped goes on and ends like one that was never stopped (plan chapter 09)."""

from __future__ import annotations

import itertools
import json
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from ambagai.checkpoints.point_file import PointError
from ambagai.config.registry import MECHANISMS
from ambagai.config.schema import ResolvedConfig
from ambagai.engine import flower_adapter, run_identity, run_points, updates
from ambagai.engine.flower_adapter import FlowerEngine
from ambagai.engine.native import NativeEngine
from ambagai.engine.simulation import Simulation, load_simulation
from ambagai.logging.read_events import Event, read_events
from tests.engine_faults import fails_at_bhs05
from tests.in_process_grid import InProcessSimulation
from tests.needs_ray import needs_ray
from tests.stand_in_selector import registered_stand_in
from tests.stopped_runs import (
    MOMENTS,
    POWER_CUT,
    ROUNDS,
    assert_same_results,
    points,
    rounds_played,
    stop_at,
    stoppable_config,
    unfinished,
)

ENGINES = [pytest.param("native"), pytest.param("flower", marks=needs_ray)]
IN_EVERY_ROUND = ("selection", "averaging", "scoring", "log")
AFTER_THE_LAST_ROUND = ("summary", "tables", "model", "last_step")

Play = Callable[..., Path]


def start(root: Path, out: Path, *overrides: str, engine: str = "native", seed: int = 0) -> Path:
    """Start a run, or start it again, and return its folder.

    Flower's clients run in this process. The real worker processes are in
    ``test_engine_flower_processes.py``.
    """
    config = stoppable_config(root, f"engine.name={engine}", *overrides)
    engines = {"native": NativeEngine, "flower": FlowerEngine}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(flower_adapter, "simulate", InProcessSimulation())
        engines[engine](root).run(config, seed, out)
    return out


@pytest.fixture(scope="module")
def never_stopped(small_dataset: Path, tmp_path_factory: pytest.TempPathFactory) -> Play:
    """Return a function that gives the folder of a run without a break. Each is played once."""

    @cache
    def play_once(*overrides: str, engine: str = "native", seed: int = 0) -> Path:
        """Play the run, unless a test before has done it."""
        out = tmp_path_factory.mktemp("never") / "seed_0"
        return start(small_dataset, out, *overrides, engine=engine, seed=seed)

    return play_once


@pytest.fixture
def play(small_dataset: Path, tmp_path: Path) -> Play:
    """Return a function that plays a run into ``<name>/seed_0`` and returns that folder."""

    def play_run(name: str, *overrides: str, engine: str = "native", seed: int = 0) -> Path:
        """Start the run, or start it again."""
        out = tmp_path / name / "seed_0"
        return start(small_dataset, out, *overrides, engine=engine, seed=seed)

    return play_run


@pytest.fixture
def play_until(play: Play, tmp_path: Path) -> Play:
    """Return a function that plays the run ``stopped`` until a moment and stops it there."""

    def play_and_stop(moment: str, call: int, *overrides: str, engine: str = "native") -> Path:
        """Start the run and press Ctrl+C at the n-th time that the moment comes."""
        with pytest.MonkeyPatch.context() as patch:
            stop_at(patch, *MOMENTS[moment], call)
            with pytest.raises(KeyboardInterrupt):
                play("stopped", *overrides, engine=engine)
        return tmp_path / "stopped" / "seed_0"

    return play_and_stop


def events_of(folder: Path, name: str) -> list[Event]:
    """Return the events with one name from a run's log, their values beside the rest."""
    events = read_events(folder / "events.jsonl")
    return [event | event.get("data", {}) for event in events if event["event"] == name]


def continued(folder: Path) -> list[dict[str, Any]]:
    """Return what the run's record says about where it went on."""
    return json.loads((folder / "provenance.json").read_text())["continued"]


# --------------------------------------------------------------------------- stopped in good order
@pytest.mark.parametrize(
    ("engine", "moment", "round_number"),
    [
        *itertools.product(["native"], IN_EVERY_ROUND, range(1, ROUNDS + 1)),
        # Flower plays its rounds with the same steps, so the first, the middle and the last do.
        *(
            pytest.param("flower", *where, marks=needs_ray)
            for where in itertools.product(IN_EVERY_ROUND, [1, 3, ROUNDS])
        ),
    ],
)
def test_a_run_stopped_in_any_round_plays_only_the_rounds_that_are_left(
    never_stopped: Play,
    play: Play,
    play_until: Play,
    monkeypatch: pytest.MonkeyPatch,
    engine: str,
    moment: str,
    round_number: int,
) -> None:
    """The round that was going on is played again from its start, and no other one."""
    play_until(moment, round_number, engine=engine)
    played = rounds_played(monkeypatch)
    went_on = play("stopped", engine=engine)
    assert played == list(range(round_number, ROUNDS + 1))
    assert_same_results(went_on, never_stopped(engine=engine))
    assert [entry["after_round"] for entry in continued(went_on)] == (
        [round_number - 1] if round_number > 1 else []
    )


@pytest.mark.parametrize("moment", AFTER_THE_LAST_ROUND)
@pytest.mark.parametrize("engine", ENGINES)
def test_a_run_stopped_after_its_last_round_plays_none_again(
    never_stopped: Play,
    play: Play,
    play_until: Play,
    monkeypatch: pytest.MonkeyPatch,
    engine: str,
    moment: str,
) -> None:
    """Only the scoring and the writing of the files are done again."""
    play_until(moment, 1, engine=engine)
    played = rounds_played(monkeypatch)
    assert_same_results(play("stopped", engine=engine), never_stopped(engine=engine))
    assert not played


@pytest.mark.parametrize("engine", ENGINES)
def test_a_run_that_is_stopped_in_every_try_still_gets_to_the_end(
    never_stopped: Play, play: Play, play_until: Play, engine: str
) -> None:
    """Every try finishes one round and is stopped in the next. The record lists every break."""
    for _ in range(ROUNDS - 1):
        play_until("averaging", 2, engine=engine)
    went_on = play("stopped", engine=engine)
    assert_same_results(went_on, never_stopped(engine=engine))
    breaks = continued(went_on)
    assert [entry["after_round"] for entry in breaks] == [1, 2, 3, 4]
    assert [entry["saved_by_try"] for entry in breaks] == [1, 2, 3, 4]
    assert len(list((went_on / "earlier_tries").iterdir())) == ROUNDS - 1


def test_a_stop_before_a_try_got_further_loses_nothing(
    never_stopped: Play, play: Play, play_until: Play
) -> None:
    """Stopped in round 4, then twice before that round is over: the third try is still at 4."""
    play_until("averaging", 4)
    play_until("selection", 1)
    play_until("averaging", 1)
    went_on = play("stopped")
    assert_same_results(went_on, never_stopped())
    assert [entry["after_round"] for entry in continued(went_on)] == [3]


@pytest.mark.parametrize("round_number", [2, 4, 5])
def test_a_stop_while_a_point_is_written(
    never_stopped: Play, play: Play, tmp_path: Path, round_number: int
) -> None:
    """The half-written file never gets the name of a point, and the point is written once more."""
    call = {2: 1, 4: 2, 5: 3}[round_number]
    with pytest.MonkeyPatch.context() as patch:
        stop_at(patch, run_points, "write_point", call)
        with pytest.raises(KeyboardInterrupt):
            play("stopped")
    went_on = play("stopped")
    assert_same_results(went_on, never_stopped())
    assert continued(went_on)[0]["after_round"] == round_number


# --------------------------------------------------------------------------------- without warning
@pytest.mark.parametrize(
    ("place", "name", "call", "goes_on_after"),
    [
        ("ambagai.engine.round_steps", "check_updates", 1, 0),
        ("ambagai.engine.round_steps", "check_updates", 4, 2),
        # The point of round 4 is written but has not taken its name yet.
        ("ambagai.logging.whole_files", "flush_file", 2, 2),
        # It has its name, but the disk may not know it yet.
        ("ambagai.logging.whole_files", "flush_names", 2, 4),
        ("ambagai.engine.run", "run_measures", 1, 5),
    ],
    ids=["round_1", "round_4", "half_a_point", "a_new_point", "after_the_last_round"],
)
def test_a_run_whose_power_is_cut_goes_on_from_the_last_point(
    never_stopped: Play,
    small_dataset: Path,
    tmp_path: Path,
    play: Play,
    place: str,
    name: str,
    call: int,
    goes_on_after: int,
) -> None:
    """The program ends on the spot, so nothing can be saved in the last moment."""
    out = tmp_path / "stopped" / "seed_0"
    arguments = [str(small_dataset), str(out), place, name, str(call)]
    program = subprocess.run([sys.executable, "-m", "tests.stopped_runs", *arguments], check=False)
    assert program.returncode == POWER_CUT and not out.exists()
    went_on = play("stopped")
    assert_same_results(went_on, never_stopped())
    assert [entry["after_round"] for entry in continued(went_on)] == (
        [goes_on_after] if goes_on_after else []
    )


# ----------------------------------------------------------------------------- everything it needs
@pytest.mark.parametrize("rho", [0.0, 0.2])
@pytest.mark.parametrize("name", [*MECHANISMS.names(), "stand_in"])
def test_every_mechanism_goes_on_with_what_it_had_learned(
    play: Play, play_until: Play, name: str, rho: float
) -> None:
    """The stand-in draws random numbers and scores the stations. The real ones join when built.

    With a floor, the order of stations that are equally far behind goes on as well.
    """
    settings = (f"selection.mechanism={name}", f"selection.floor.rho={rho}")
    with registered_stand_in():
        try:
            never_stopped = play("never", *settings)
        except NotImplementedError:
            pytest.skip(f"{name} is not built yet")
        play_until("scoring", 4, *settings)
        assert_same_results(play("stopped", *settings), never_stopped)


@pytest.mark.parametrize(
    "settings",
    [
        ("model.name=lstm",),
        ("timing.per_round_jitter=0.5", "timing.timeout_reachable=true"),
        ("metrics.eval_every=3",),
        ("availability.scenario=S3",),
    ],
    ids=["lstm", "round_noise", "few_scores", "correlated"],
)
def test_other_settings_go_on_too(
    never_stopped: Play, play: Play, play_until: Play, settings: tuple[str, ...]
) -> None:
    """Whatever the model, the times, the scores and the scenario."""
    play_until("averaging", 4, *settings)
    assert_same_results(play("stopped", *settings), never_stopped(*settings))


def test_failed_stations_of_the_rounds_before_are_not_forgotten(
    play: Play, play_until: Play, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The list of failures and the counts in the summary cover both tries."""
    settings = ("fl.K=47", "availability.scenario=S0")
    monkeypatch.setattr(updates, "local_train", fails_at_bhs05)
    never_stopped = play("never", *settings)
    play_until("averaging", 4, *settings)
    went_on = play("stopped", *settings)
    assert_same_results(went_on, never_stopped)
    assert len(pd.read_parquet(went_on / "training_failures.parquet")) == 2 * ROUNDS


# ------------------------------------------------------------------------- points that are not used
def damage(path: Path) -> None:
    """Change one bit in the middle of a file."""
    content = bytearray(path.read_bytes())
    content[len(content) // 2] ^= 1
    path.write_bytes(content)


def cut_off(path: Path) -> None:
    """Keep the first half of a file."""
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])


def empty(path: Path) -> None:
    """Leave the name of a file and nothing in it."""
    path.write_bytes(b"")


@pytest.mark.parametrize("break_file", [damage, cut_off, empty])
def test_a_damaged_point_is_refused_and_the_one_before_it_is_used(
    never_stopped: Play, play: Play, play_until: Play, break_file: Callable[[Path], None]
) -> None:
    """With both damaged the run starts from the beginning. The log names each and says why."""
    out = play_until("averaging", 5)
    assert [path.name for path in points(out)] == ["round_00002.point", "round_00004.point"]
    break_file(points(out)[1])
    play_until("averaging", 2)
    [refused] = events_of(unfinished(out), "point_refused")
    assert refused["file"] == "round_00004.point" and refused["level"] == "WARNING"
    assert events_of(unfinished(out), "run_continued")[0]["after_round"] == 2

    for path in points(out):
        break_file(path)
    went_on = play("stopped")
    assert_same_results(went_on, never_stopped())
    assert len(events_of(went_on, "point_refused")) == 2 and continued(went_on) == []


def test_a_point_of_other_settings_or_another_seed_is_refused(play: Play, play_until: Play) -> None:
    """Someone may use the same folder for another run. It is not mixed with the stopped one."""
    others: dict[str, tuple[tuple[str, ...], int]] = {
        "other settings": (("fl.K=4",), 0),
        "another seed": ((), 1),
    }
    for reason, (settings, seed) in others.items():
        out = play_until("averaging", 4)
        changed = play("stopped", *settings, seed=seed)
        assert_same_results(changed, play(reason, *settings, seed=seed))
        [refused, _] = events_of(changed, "point_refused")
        assert reason in refused["reason"]
        out.rename(out.with_name(reason))


@pytest.mark.parametrize(
    "reason",
    [
        "another version of the code",
        "another processor",
        "another build of the prepared data",
        "another start of round 1",
    ],
)
def test_a_point_from_other_code_data_or_another_computer_is_refused(
    never_stopped: Play, play: Play, play_until: Play, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    """Half a run with the old code and half with the new one could never be repeated."""
    play_until("averaging", 4)
    real = run_identity.run_identity

    def changed(simulation: Any, provenance: Mapping[str, Any]) -> dict[str, Any]:
        """Describe the run as if this one thing were new."""
        return {**real(simulation, provenance), reason: "something else"}

    monkeypatch.setattr("ambagai.engine.run.run_identity", changed)
    went_on = play("stopped")
    assert_same_results(went_on, never_stopped())
    refused = events_of(went_on, "point_refused")
    assert [event["reason"] for event in refused] == [f"it comes from {reason}"] * 2


def with_another_first_model(simulation: Simulation) -> Simulation:
    """Change one weight of the model round 1 starts with, by very little."""
    first, *others = simulation.first_params
    moved = first.copy()
    moved.flat[0] += 1e-6
    return replace(simulation, first_params=[moved, *others])


def with_another_availability(simulation: Simulation) -> Simulation:
    """Turn one station around in one round, from online to offline or back."""
    conditions = simulation.conditions
    online = conditions.availability.online.copy()
    online[-1, -1] = not online[-1, -1]
    turned = replace(conditions.availability, online=online)
    return replace(simulation, conditions=replace(conditions, availability=turned))


def with_other_station_times(simulation: Simulation) -> Simulation:
    """Make one station slower by a millisecond in one round."""
    conditions = simulation.conditions
    times = conditions.round_times.times.copy()
    times[-1, -1] += 1e-3
    slower = replace(conditions.round_times, times=times)
    return replace(simulation, conditions=replace(conditions, round_times=slower))


@pytest.fixture
def before_round_1(small_dataset: Path, never_stopped: Play) -> tuple[Simulation, dict[str, Any]]:
    """Return what a run is described from: everything before round 1, and its record."""
    simulation = load_simulation(stoppable_config(small_dataset), 0, small_dataset)
    return simulation, json.loads((never_stopped() / "provenance.json").read_text())


@pytest.mark.parametrize(
    "change", [with_another_first_model, with_another_availability, with_other_station_times]
)
def test_the_description_of_a_run_sees_another_start_of_round_1(
    before_round_1: tuple[Simulation, dict[str, Any]], change: Callable[[Simulation], Simulation]
) -> None:
    """The real values are compared here, not made-up ones as above."""
    simulation, provenance = before_round_1
    saved = run_identity.run_identity(simulation, provenance)
    run_identity.check_identity(saved, run_identity.run_identity(simulation, provenance))
    with pytest.raises(PointError, match="^it comes from another start of round 1$"):
        run_identity.check_identity(
            saved, run_identity.run_identity(change(simulation), provenance)
        )


@pytest.mark.parametrize("part", ["processor", "torch", "numpy", "switches"])
def test_the_description_of_a_run_sees_another_processor(
    before_round_1: tuple[Simulation, dict[str, Any]], part: str
) -> None:
    """Its name, its instructions and the switches that change how it calculates."""
    simulation, provenance = before_round_1
    saved = run_identity.run_identity(simulation, provenance)
    provenance["arithmetic"][part] = "something else"
    with pytest.raises(PointError, match="^it comes from another processor$"):
        run_identity.check_identity(saved, run_identity.run_identity(simulation, provenance))


def test_the_description_of_a_run_sees_another_source(
    before_round_1: tuple[Simulation, dict[str, Any]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The next test shows which changes of the source count."""
    saved = run_identity.run_identity(*before_round_1)
    monkeypatch.setattr(run_identity.ambagai, "__file__", str(tmp_path / "__init__.py"))
    with pytest.raises(PointError, match="^it comes from another version of the code$"):
        run_identity.check_identity(saved, run_identity.run_identity(*before_round_1))


def test_the_code_of_the_source_sees_every_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A changed line, a new file and a new name each give another code. Other files do not."""
    package = tmp_path / "package"
    (package / "inner").mkdir(parents=True)
    (package / "__init__.py").write_text("")
    module = package / "inner" / "module.py"
    module.write_text("a = 1\n")
    monkeypatch.setattr(run_identity.ambagai, "__file__", str(package / "__init__.py"))
    codes = [run_identity.source_hash()]
    (package / "notes.md").write_text("not code")
    assert run_identity.source_hash() == codes[0]
    module.write_text("a = 2\n")
    codes.append(run_identity.source_hash())
    module.rename(module.with_name("renamed.py"))
    codes.append(run_identity.source_hash())
    (package / "new.py").write_text("")
    codes.append(run_identity.source_hash())
    assert len(set(codes)) == 4


# -------------------------------------------------------------------------- the disk and the switch
def test_a_disk_that_takes_no_points_does_not_stop_a_run(
    never_stopped: Play, play: Play, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run warns once per point and ends as usual."""

    def full(*_: object, **__: object) -> None:
        """Refuse like a disk without space."""
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(run_points, "write_point", full)
    done = play("full")
    assert_same_results(done, never_stopped())
    warnings = events_of(done, "point_not_saved")
    assert [event["after_round"] for event in warnings] == [2, 4, 5]
    assert "No space left" in warnings[0]["message"] and str(done.parent) not in str(warnings)


def test_a_point_that_cannot_be_deleted_is_no_trouble(
    never_stopped: Play, play: Play, play_until: Play, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On Windows a virus scanner may be reading it. The run saves its points and goes on."""
    out = play_until("averaging", 4)
    damage(points(out)[-1])

    delete = Path.unlink

    def in_use(path: Path, missing_ok: bool = False) -> None:
        """Refuse to delete a point, like Windows does."""
        if path.suffix == ".point":
            raise PermissionError(13, "in use by another process")
        delete(path, missing_ok)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", in_use)
        stop_at(patch, *MOMENTS["summary"], 1)
        with pytest.raises(KeyboardInterrupt):
            play("stopped")
    assert len(points(out)) == 4
    went_on = play("stopped")
    assert_same_results(went_on, never_stopped())


def test_no_points_are_written_or_looked_for_when_they_are_off(
    never_stopped: Play, play: Play, play_until: Play, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``log.save_every: 0`` gives a run that starts again from round 1, also with points there."""
    stopped = play_until("averaging", 4, "log.save_every=0")
    assert not points(stopped)
    play_until("averaging", 4)
    played = rounds_played(monkeypatch)
    went_on = play("stopped", "log.save_every=0")
    assert played == [1, 2, 3, 4, 5]
    assert continued(went_on) == [] and not (went_on / "saved_points").exists()


def test_how_often_a_point_is_saved_does_not_make_another_run(small_dataset: Path) -> None:
    """The results are the same, so the run keeps its id, and a stopped one can go on with it."""
    ids: set[tuple[str, str]] = set()
    for every in (0, 1, 10):
        config: ResolvedConfig = stoppable_config(small_dataset, f"log.save_every={every}")
        ids.add((config.condition_id(), config.config_hash()))
    assert len(ids) == 1


def test_a_run_can_go_on_with_points_saved_more_often(
    never_stopped: Play, play: Play, play_until: Play
) -> None:
    """Only the seconds that a stop costs change with the setting."""
    play_until("averaging", 4, "log.save_every=5")
    assert_same_results(play("stopped", "log.save_every=1"), never_stopped("log.save_every=1"))


# -------------------------------------------------------------------------------- what the log says
def test_the_log_tells_the_whole_story(play: Play, play_until: Play) -> None:
    """Each point, why it was saved, what it cost, and where the run went on."""
    out = play_until("averaging", 4)
    saved = events_of(unfinished(out), "point_saved")
    assert [event["after_round"] for event in saved] == [2, 3]
    assert [event["reason"] for event in saved] == [
        "every few rounds",
        "the run is being stopped",
    ]
    assert saved[0]["clock"]["bytes"] > 0 and saved[0]["clock"]["seconds"] >= 0

    went_on = play("stopped")
    [event] = events_of(went_on, "run_continued")
    assert (event["after_round"], event["rounds"], event["saved_by_try"]) == (3, ROUNDS, 1)
    assert "goes on after round 3 of 5" in event["message"]
    [entry] = continued(went_on)
    assert set(entry) == {"after_round", "saved_by_try", "saved_at"}
    # The rounds of both tries are in one of the two logs, and none is in both.
    logs = [went_on / "earlier_tries" / "1", went_on]
    logged = [event["round"] for log in logs for event in events_of(log, "round_finished")]
    assert logged == list(range(1, ROUNDS + 1))


def test_a_run_without_a_break_says_so(never_stopped: Play) -> None:
    """Its record has an empty list, and its log no word of going on."""
    done = never_stopped()
    assert continued(done) == [] and not events_of(done, "run_continued")
    assert [event["after_round"] for event in events_of(done, "point_saved")] == [2, 4, 5]
