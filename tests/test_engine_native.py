"""The native round loop on a small made-up dataset (T-ENG-02 to T-ENG-04, CP3)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ambagai.config.schema import ResolvedConfig
from ambagai.engine import native, updates
from ambagai.engine import run as engine_run
from ambagai.engine.determinism import pin_determinism
from ambagai.engine.evaluate import score_validation
from ambagai.engine.native import NativeEngine, play_round, run_rounds
from ambagai.engine.run import summarize
from ambagai.engine.seeds import derive_streams
from ambagai.engine.simulation import Simulation, prepare
from ambagai.logging.final_model import read_final_model
from ambagai.logging.round_record import RoundRecord
from ambagai.logging.run_folder import RunFolderError, expected_files
from ambagai.models.build import build_model
from ambagai.models.params import get_params, params_hash, set_params
from ambagai.selection.base import RunContext, SelectionError
from ambagai.selection.baseline import BaselineFedAvg
from ambagai.training.local import LocalUpdate, local_train
from ambagai.training.prepared import find_prepared_data
from ambagai.training.stations import load_run_data, read_input_shape
from tests.small_dataset import small_config
from tests.stand_in_selector import registered_stand_in

BASELINE = ("engine.name=native", "selection.mechanism=baseline_fedavg")


def baseline_config(root: Path, *overrides: str) -> ResolvedConfig:
    """A short baseline run on the small dataset."""
    return small_config(root, *BASELINE, "fl.T=4", *overrides)


def prepared(root: Path, config: ResolvedConfig, seed: int = 0) -> Simulation:
    """Prepare a run the way the engine does, without writing anything."""
    pin_determinism(config.engine)
    files = find_prepared_data(config, root)
    streams = derive_streams(seed)
    model = build_model(config.model, read_input_shape(files), streams.model_init)
    return prepare(config, load_run_data(files, model.input_kind), model, streams)


def read_rounds(folder: Path) -> pd.DataFrame:
    """Read ``rounds.parquet`` of a finished run."""
    return pd.read_parquet(folder / "rounds.parquet")


# -------------------------------------------------------------------------------- the run folder
@pytest.mark.parametrize("model", ["mlp", "lstm"])
def test_a_run_writes_its_whole_folder(small_dataset: Path, tmp_path: Path, model: str) -> None:
    """Every file of plan 12 is there, with T rounds, scores and the hash of the saved model."""
    config = baseline_config(small_dataset, f"model.name={model}")
    out = tmp_path / "seed_0"
    summary = NativeEngine(small_dataset).run(config, 0, out)

    assert sorted(path.name for path in out.iterdir()) == sorted(expected_files(config))
    rounds = read_rounds(out)
    assert rounds["round"].tolist() == [1, 2, 3, 4]
    assert rounds["val_ba"].between(0, 1).all() and rounds["val_loss_weighted"].notna().all()
    saved = [tensor.numpy() for tensor in read_final_model(out).values()]
    assert params_hash(saved) == summary.final_model_hash

    written = json.loads((out / "summary.json").read_text())
    assert written["final_model_hash"] == summary.final_model_hash
    assert written["overall_val_ba_final"] == rounds["val_ba"].iloc[-1]
    assert written["total_time"] == pytest.approx(rounds["duration"].sum())
    assert len(written["station_test_ba"]) == 47
    assert len(written["u"]) == 47 and written["min_u"] == min(written["u"])


def test_the_noise_files_are_written_and_late_updates_dropped(
    small_dataset: Path, tmp_path: Path
) -> None:
    """The noise sensitivity settings: times change per round and a late station does not return."""
    noisy = ("timing.per_round_jitter=1.0", "timing.timeout_reachable=true", "fl.K=47")
    config = baseline_config(small_dataset, "availability.scenario=S0", *noisy)
    NativeEngine(small_dataset).run(config, 0, tmp_path / "run")
    rounds = read_rounds(tmp_path / "run")
    times = np.load(tmp_path / "run" / "round_times.npy")
    deadline = json.loads((tmp_path / "run" / "timing.json").read_text())["D"]
    assert (times > deadline).any()
    for timeouts, returned, late in zip(
        rounds["timeouts"], rounds["returned"], times > deadline, strict=True
    ):
        assert list(timeouts) == np.flatnonzero(late).tolist()
        assert list(returned) == np.flatnonzero(~late).tolist()


def test_a_stopped_run_never_looks_complete(
    small_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that breaks in round 3 leaves no ``seed_0``, and the same run can then be repeated."""
    config, out = baseline_config(small_dataset), tmp_path / "seed_0"
    real = play_round

    def breaks_in_round_3(simulation: Simulation, t: int, *rest: object) -> object:
        """Fail like a computer that runs out of memory."""
        if t == 3:
            raise MemoryError("made up")
        return real(simulation, t, *rest)  # type: ignore[arg-type]

    with monkeypatch.context() as patch:
        patch.setattr(native, "play_round", breaks_in_round_3)
        with pytest.raises(MemoryError):
            NativeEngine(small_dataset).run(config, 0, out)
    assert not out.exists()
    NativeEngine(small_dataset).run(config, 0, out)
    with pytest.raises(RunFolderError, match="never overwritten"):
        NativeEngine(small_dataset).run(config, 0, out)


# ------------------------------------------------------------------------------------ determinism
def test_same_seed_same_rounds_and_model(small_dataset: Path, tmp_path: Path) -> None:
    """Twice here and once in a new process: the same tables byte for byte, and the same model."""
    config = baseline_config(small_dataset)
    engine = NativeEngine(small_dataset)
    first = engine.run(config, 7, tmp_path / "a")
    np.random.default_rng().random(5)  # numbers drawn elsewhere must not matter
    second = engine.run(config, 7, tmp_path / "b")
    script = (
        "import sys; from pathlib import Path; from tests.test_engine_native import *; "
        "root, out = map(Path, sys.argv[1:]); "
        "print(NativeEngine(root).run(baseline_config(root), 7, out).final_model_hash)"
    )
    third = subprocess.run(
        [sys.executable, "-c", script, str(small_dataset), str(tmp_path / "c")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert first.final_model_hash == second.final_model_hash == third.stdout.strip()
    for name in ("rounds.parquet", "station_rounds.parquet", "mechanism_state.parquet"):
        contents = {(tmp_path / run / name).read_bytes() for run in "abc"}
        assert len(contents) == 1, name


def test_another_seed_gives_another_run(small_dataset: Path) -> None:
    """The repeat test would pass on a run that ignores its seed; this one does not."""
    config = baseline_config(small_dataset)
    finals = [run_rounds(prepared(small_dataset, config, seed))[0] for seed in (0, 1)]
    assert params_hash(finals[0]) != params_hash(finals[1])


def test_a_station_shuffles_differently_in_every_round(
    small_dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its random numbers belong to the station and the round, so no round repeats another."""
    used: dict[str, float] = {}

    def note_stream(model, params, examples, config, rng, points=None) -> LocalUpdate:  # noqa: ANN001
        """Keep the first number of the stream instead of training."""
        used[examples.name] = rng.random()
        return LocalUpdate(params, examples.n_rows, 0.0)

    monkeypatch.setattr(updates, "local_train", note_stream)
    config = baseline_config(small_dataset, "fl.K=47", "availability.scenario=S0")
    simulation = prepared(small_dataset, config)
    for t in (1, 2):
        play_round(simulation, t, simulation.first_params, np.zeros(47, dtype=np.int64))
        expected = [derive_streams(0).local(station, t).random() for station in range(47)]
        assert [used[name] for name in simulation.data.station_ids] == expected


def test_the_upload_time_uses_the_size_of_this_model(small_dataset: Path) -> None:
    """B is 4 bytes for every weight of the model that is trained (Eq 3.15)."""
    simulation = prepared(small_dataset, baseline_config(small_dataset))
    n_weights = sum(array.size for array in simulation.first_params)
    assert simulation.conditions.timing.model_size == 4 * n_weights
    assert simulation.config.timing.model_size == 4 * n_weights


# --------------------------------------------------------------------------------- who takes part
def test_all_stations_every_round_under_full_availability(
    small_dataset: Path, tmp_path: Path
) -> None:
    """K = 47 under S0: everyone is selected, returns and is averaged in every round (CP3)."""
    config = baseline_config(small_dataset, "fl.K=47", "availability.scenario=S0")
    NativeEngine(small_dataset).run(config, 0, tmp_path / "run")
    rounds = read_rounds(tmp_path / "run")
    everyone = list(range(47))
    for column in ("selected", "returned", "aggregated"):
        assert all(list(stations) == everyone for stations in rounds[column]), column


def nobody_online(simulation: Simulation, round_number: int) -> None:
    """Take every station offline in one round."""
    simulation.conditions.availability.online[round_number - 1] = False


@pytest.mark.parametrize("empty_round", [1, 2, 4])
def test_a_round_without_answers_carries_the_model_over(
    small_dataset: Path, empty_round: int
) -> None:
    """The model leaves the round bit for bit as it came in, and the round lasts D (CP3)."""
    simulation = prepared(small_dataset, baseline_config(small_dataset))
    nobody_online(simulation, empty_round)
    params, counts = simulation.first_params, np.zeros(47, dtype=np.int64)
    for t in range(1, 5):
        new_params, record = play_round(simulation, t, params, counts)
        assert (params_hash(new_params) == params_hash(params)) == (t == empty_round)
        if t == empty_round:
            assert record.returned == [] and len(record.selected) == 10
            assert record.duration == simulation.conditions.timing.deadline
            assert record.validation.ba is not None
        params = new_params


def test_a_mechanism_that_sees_nobody_selects_nobody(small_dataset: Path) -> None:
    """An adapted mechanism cannot waste a slot: with no station online its selection is empty."""
    with registered_stand_in() as name:
        config = small_config(
            small_dataset, "fl.T=2", f"selection.mechanism={name}", "selection.floor.rho=0"
        )
        simulation = prepared(small_dataset, config)
        nobody_online(simulation, 1)
        _, rounds = run_rounds(simulation)
    assert rounds.n_rounds == 2


def test_the_counts_are_selections_and_not_answers(
    small_dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A station that was selected but offline still used its turn. The participation floor of M5
    compares these counts with its target."""
    seen: list[tuple[np.ndarray, RoundRecord]] = []
    real_round = native.play_round

    def watched(simulation, t, params, counts):  # noqa: ANN001, ANN202
        """Play the round and keep the counts it was given."""
        given = counts.copy()
        new_params, record = real_round(simulation, t, params, counts)
        seen.append((given, record))
        return new_params, record

    monkeypatch.setattr(native, "play_round", watched)
    run_rounds(prepared(small_dataset, baseline_config(small_dataset)))
    expected = np.zeros(47, dtype=np.int64)
    for given, record in seen:
        np.testing.assert_array_equal(given, expected)
        expected[list(record.selected)] += 1
    # The test says something only when some selected station did not answer.
    assert any(len(record.returned) < len(record.selected) for _, record in seen[:-1])


def test_the_mechanism_gets_the_counts_of_earlier_rounds(small_dataset: Path) -> None:
    """The stand-in takes the least selected stations, so 5 rounds of 10 out of 47 never repeat one
    before everyone had a turn."""
    with registered_stand_in() as name:
        config = small_config(
            small_dataset,
            "fl.T=5",
            "availability.scenario=S0",
            f"selection.mechanism={name}",
            "selection.floor.rho=0",
        )
        simulation = prepared(small_dataset, config)
        counts, params = np.zeros(47, dtype=np.int64), simulation.first_params
        for t in range(1, 6):
            params, record = play_round(simulation, t, params, counts)
            counts[list(record.selected)] += 1
    assert counts.min() == 1 and counts.max() == 2 and counts.sum() == 50


# -------------------------------------------------------------------------------- broken updates
def break_stations(monkeypatch: pytest.MonkeyPatch, broken: set[str] | None) -> None:
    """Make the named stations (None: all of them) send a model with one NaN in it."""

    def trains_badly(model, params, examples, config, rng, points=None) -> LocalUpdate:  # noqa: ANN001
        """Train normally, then spoil the result."""
        update = local_train(model, params, examples, config, rng, points)
        if broken is None or examples.name in broken:
            update.params[0][0, 0] = np.nan
        return update

    monkeypatch.setattr(updates, "local_train", trains_badly)


def test_one_broken_update_is_left_out_of_the_average(
    small_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Station 4 answers with a NaN every round: it is logged as rejected, never averaged, and the
    run gives the model that the other 46 stations make."""
    overrides = ("fl.K=47", "availability.scenario=S0")
    config = baseline_config(small_dataset, *overrides)
    break_stations(monkeypatch, {"BHS05"})
    summary = NativeEngine(small_dataset).run(config, 0, tmp_path / "run")
    rounds = read_rounds(tmp_path / "run")
    others = [station for station in range(47) if station != 4]
    assert all(list(stations) == [4] for stations in rounds["rejected"])
    assert all(list(stations) == others for stations in rounds["aggregated"])
    assert all(len(stations) == 47 for stations in rounds["returned"])
    assert rounds["weight_sum"].tolist() == pytest.approx([1.0] * 4)
    stations = pd.read_parquet(tmp_path / "run" / "station_rounds.parquet")
    assert (stations.loc[stations["station"] == 4, "weight"] == 0).all()
    assert (stations.loc[stations["station"] != 4, "weight"] > 0).all()
    assert np.isfinite(rounds["val_loss"]).all() and summary.metrics["overall_test_ba"]
    assert "left out the updates of stations [4]" in (tmp_path / "run/log.txt").read_text()


def test_the_mechanism_hears_of_every_answer_also_a_broken_one(
    small_dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``observe`` is about who is reachable, and a station that sent a broken model was."""
    config = baseline_config(small_dataset, "fl.K=47", "availability.scenario=S0")
    simulation = prepared(small_dataset, config)
    break_stations(monkeypatch, {"BHS05"})
    heard: list[tuple[int, list[int], list[int]]] = []
    monkeypatch.setattr(
        simulation.selector, "observe", lambda t, s, r, _: heard.append((t, list(s), list(r)))
    )
    _, record = play_round(simulation, 1, simulation.first_params, np.zeros(47, dtype=np.int64))
    assert record.rejected == [4]
    assert heard == [(1, list(range(47)), list(range(47)))]


def test_only_broken_updates_carry_the_model_over(
    small_dataset: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """With every update broken the model stays as it was, and the run says so and goes on."""
    simulation = prepared(small_dataset, baseline_config(small_dataset))
    break_stations(monkeypatch, None)
    final, rounds = run_rounds(simulation)
    assert params_hash(final) == params_hash(simulation.first_params)
    assert rounds.n_rounds == 4 and "round 4: left out" in caplog.text


def test_a_weight_for_a_rejected_station_stops_the_run(
    small_dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mechanism that reports a share for a model that was never averaged has a mistake in it."""
    config = baseline_config(small_dataset, "fl.K=47", "availability.scenario=S0")
    simulation = prepared(small_dataset, config)
    break_stations(monkeypatch, {"BHS05"})
    monkeypatch.setattr(simulation.selector, "state_for_log", lambda: {"weights": {3: 0.5, 4: 0.5}})
    with pytest.raises(SelectionError, match=r"round 1: stations \[4\] have an averaging weight"):
        run_rounds(simulation)


# ------------------------------------------------------------------------------------- the scores
def test_skipped_validation_rounds_stay_empty_except_the_last(
    small_dataset: Path, tmp_path: Path
) -> None:
    """``metrics.eval_every: 3`` scores round 3 and the last round, 4."""
    config = baseline_config(small_dataset, "metrics.eval_every=3")
    NativeEngine(small_dataset).run(config, 0, tmp_path / "run")
    assert read_rounds(tmp_path / "run")["val_ba"].notna().tolist() == [False, False, True, True]


def test_a_round_is_scored_on_the_validation_months(small_dataset: Path) -> None:
    """The scores of a round are those of its new model on the validation rows, and would differ on
    the test rows. The tuning of M4 leans on it."""
    simulation = prepared(small_dataset, baseline_config(small_dataset))
    new_params, record = play_round(
        simulation, 1, simulation.first_params, np.zeros(47, dtype=np.int64)
    )
    set_params(simulation.model, new_params)
    assert record.validation == score_validation(simulation.model, simulation.data.validation)
    assert record.validation != score_validation(simulation.model, simulation.data.test)


def test_the_summary_keeps_validation_and_test_apart(small_dataset: Path) -> None:
    """Each final score is that of the final model on the months it is named after."""
    simulation = prepared(small_dataset, baseline_config(small_dataset))
    final, rounds = run_rounds(simulation)
    scores = summarize(simulation, 0, final, rounds).metrics
    set_params(simulation.model, final)
    on_validation = score_validation(simulation.model, simulation.data.validation).ba
    on_test = score_validation(simulation.model, simulation.data.test).ba
    assert (scores["overall_val_ba_final"], scores["overall_test_ba"]) == (on_validation, on_test)
    assert on_validation != on_test


def test_the_test_months_are_scored_once_after_the_last_round(
    small_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Looking at the test months earlier could steer a choice towards them."""
    calls: list[str] = []
    real_test, real_round = engine_run.score_test, native.play_round
    monkeypatch.setattr(engine_run, "score_test", lambda *a: calls.append("test") or real_test(*a))
    monkeypatch.setattr(native, "play_round", lambda *a: calls.append("round") or real_round(*a))
    NativeEngine(small_dataset).run(baseline_config(small_dataset), 0, tmp_path / "run")
    assert calls == ["round"] * 4 + ["test"]


def test_scoring_does_not_change_the_training(small_dataset: Path) -> None:
    """A run scored every round and one scored only at the end finish with the same model."""
    finals = [
        run_rounds(prepared(small_dataset, baseline_config(small_dataset, step)))[0]
        for step in ("metrics.eval_every=1", "metrics.eval_every=4")
    ]
    assert params_hash(finals[0]) == params_hash(finals[1])


def test_the_first_model_is_not_changed_by_the_run(small_dataset: Path) -> None:
    """The paired comparison reads it after the run."""
    simulation = prepared(small_dataset, baseline_config(small_dataset))
    before = params_hash(get_params(simulation.model))
    run_rounds(simulation)
    assert params_hash(simulation.first_params) == before


def test_a_mechanism_is_told_the_median_time_and_only_the_times_of_who_answered(
    small_dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The median is a unit and names no station. The server sees when an answer arrives, and never
    the time of an offline station, so a mechanism that got one would know more than a server."""
    contexts: list[RunContext] = []
    monkeypatch.setattr(BaselineFedAvg, "reset", lambda self, ctx: contexts.append(ctx))
    simulation = prepared(small_dataset, baseline_config(small_dataset, "fl.K=47"))
    monkeypatch.undo()
    simulation.selector.reset(contexts[0])
    heard: list[dict[int, float]] = []
    monkeypatch.setattr(simulation.selector, "observe", lambda t, s, r, times: heard.append(times))
    _, record = play_round(simulation, 1, simulation.first_params, np.zeros(47, dtype=np.int64))
    assert contexts[0].median_time == np.median(simulation.conditions.timing.round_times)
    assert len(record.returned) < 47
    assert heard == [{station: record.round_times[station] for station in record.returned}]
