"""The three per-round tables of a whole run (plan chapter 12, T-LOG-02)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ambagai.engine.seeds import derive_streams
from ambagai.logging.round_record import RoundRecord, RoundRecordError, RunFacts
from ambagai.logging.runlog import RunLog, round_files, table_bytes
from ambagai.logging.schemas import MECHANISM_STATE, ROUNDS, STATION_ROUNDS, TRAINING_FAILURES
from tests.made_up_run import STATIONS, baseline_config, draw_run, noisy_config, play_rounds
from tests.run_folders import differing_files

FACTS = RunFacts(
    n_stations=3, n_rounds=2, deadline=10.0, sees_availability=False, timeout_reachable=False
)


def simple_round(t: int, duration: float = 4.0) -> RoundRecord:
    """Station 1 of 3 is selected, online and returns."""
    return RoundRecord(
        round=t,
        available=[1],
        selected=[1],
        returned=[1],
        duration=duration,
        round_times=np.array([1.0, 4.0, 2.0]),
        state={"weights": {1: 1.0}},
    )


def test_the_schemas_have_the_columns_of_the_plan() -> None:
    """Every column named in plan chapter 12."""
    assert ROUNDS.names == [
        "round", "n_checked_in", "checked_in", "available_all", "selected", "floor_set_size",
        "floor_picks", "returned", "rejected", "aggregated", "timeouts", "unreachable", "failed",
        "duration", "cum_time", "val_ba", "val_recall_below", "val_recall_usual",
        "val_recall_surge", "val_loss", "val_loss_weighted", "h_r", "floor_deficit", "weight_sum",
        "model_change",
    ]  # fmt: skip
    assert STATION_ROUNDS.names == [
        "round", "station", "returned", "reason", "round_time", "train_loss", "epoch_losses",
        "update_size", "weight",
    ]  # fmt: skip
    assert MECHANISM_STATE.names == [
        "round", "station", "rate", "queue", "probability", "score",
        "time_expected", "time_lowest", "weight_sum",
    ]  # fmt: skip
    assert TRAINING_FAILURES.names == [
        "round", "station", "attempt", "kind", "error", "message", "outcome", "epochs_kept",
    ]  # fmt: skip


def test_a_run_gives_t_rounds_and_a_row_per_selection(tmp_path: Path) -> None:
    """T = 12 and K = 10: 12 rounds, 12 x 10 = 120 selections, 12 x 47 = 564 state rows."""
    config, streams = baseline_config(), derive_streams(1)
    availability, _, times = draw_run(config, streams)
    log, _ = play_rounds(config, streams, availability.online, times)
    log.write(tmp_path)
    rounds, stations, states, failures = (
        pq.read_table(tmp_path / name) for name in round_files("full")
    )
    assert failures.num_rows == 0 and failures.schema == TRAINING_FAILURES
    assert (rounds.num_rows, stations.num_rows, states.num_rows) == (12, 120, 564)
    assert (rounds.schema, stations.schema, states.schema) == (
        ROUNDS, STATION_ROUNDS, MECHANISM_STATE,
    )  # fmt: skip
    # The tables agree with the availability matrix they came from.
    for row in rounds.to_pylist():
        online = set(np.flatnonzero(availability.online[row["round"] - 1]).tolist())
        assert set(row["available_all"]) == online
        assert set(row["returned"]) == set(row["selected"]) & online
        assert set(row["unreachable"]) == set(row["selected"]) - online
        assert row["weight_sum"] == pytest.approx(1.0 if row["aggregated"] else 0.0)
    assert rounds["cum_time"].to_pylist() == pytest.approx(
        np.cumsum(rounds["duration"].to_pylist()).tolist()
    )


def test_the_same_seed_gives_the_same_bytes_and_another_seed_does_not(tmp_path: Path) -> None:
    """Also with noisy times, where late updates are dropped."""
    for config in (baseline_config(), noisy_config(0.5)):
        written = []
        for number, seed in enumerate((3, 3, 4)):
            streams = derive_streams(seed)
            availability, _, times = draw_run(config, streams)
            folder = tmp_path / f"{config.config_hash()[:6]}-{number}"
            folder.mkdir()
            paths = play_rounds(config, streams, availability.online, times)[0].write(folder)
            written.append([path.read_bytes() for path in paths])
        assert written[0] == written[1]
        assert written[0] != written[2]


def test_dropped_late_stations_are_timeouts_in_both_tables(tmp_path: Path) -> None:
    """With noise 0.5 some stations are late; none of them returns or gets a weight."""
    config, streams = noisy_config(0.5), derive_streams(0)
    availability, _, times = draw_run(config, streams)
    play_rounds(config, streams, availability.online, times)[0].write(tmp_path)
    rounds, stations, *_ = (pq.read_table(tmp_path / name) for name in round_files("full"))
    late = {(r["round"], s) for r in rounds.to_pylist() for s in r["timeouts"]}
    dropped = [row for row in stations.to_pylist() if row["reason"] == "timeout"]
    assert late and late == {(row["round"], row["station"]) for row in dropped}
    assert not any(row["returned"] or row["weight"] for row in dropped)


def test_k_47_under_s0_records_every_station_as_returned(tmp_path: Path) -> None:
    """The CP3 case: everyone online, everyone selected, everyone averaged."""
    data = baseline_config(K=47).to_dict()
    data["availability"]["scenario"] = "S0"
    config, streams = type(baseline_config()).model_validate(data), derive_streams(0)
    availability, _, times = draw_run(config, streams)
    play_rounds(config, streams, availability.online, times)[0].write(tmp_path)
    for row in pq.read_table(tmp_path / "rounds.parquet").to_pylist():
        assert row["selected"] == row["returned"] == row["aggregated"] == list(range(STATIONS))
        assert row["unreachable"] == []


def test_the_summary_level_writes_the_rounds_and_the_failures_only(tmp_path: Path) -> None:
    """``log.round_level: summary``."""
    log = RunLog(replace(FACTS, n_rounds=1))
    log.add(simple_round(1))
    log.write(tmp_path, "summary")
    assert {path.name for path in tmp_path.iterdir()} == {
        "rounds.parquet",
        "training_failures.parquet",
    }


@pytest.mark.parametrize("rounds", [[2], [1, 1], [1, 3], [1, 2, 3]])
def test_rounds_must_arrive_in_order(rounds: list[int]) -> None:
    """A skipped, repeated or extra round is refused."""
    log = RunLog(FACTS)
    for t in rounds[:-1]:
        log.add(simple_round(t))
    with pytest.raises(RoundRecordError, match=f"got round {rounds[-1]} after"):
        log.add(simple_round(rounds[-1]))


def test_a_refused_round_leaves_no_trace() -> None:
    """After the refusal the corrected round can still be added."""
    log = RunLog(FACTS)
    with pytest.raises(RoundRecordError):
        log.add(simple_round(1, duration=99.0))
    assert (log.n_rounds, log.total_time) == (0, 0.0)
    log.add(simple_round(1))
    assert (log.n_rounds, log.total_time) == (1, 4.0)


@pytest.mark.parametrize("last", [0, 1, 7, 12])
def test_a_log_goes_on_from_the_rows_of_the_rounds_before(tmp_path: Path, last: int) -> None:
    """The rows go through JSON, as in a saved point, and the tables get the same bytes."""
    config, streams = noisy_config(0.5), derive_streams(1)
    availability, _, times = draw_run(config, streams)
    whole, _ = play_rounds(config, streams, availability.online, times)
    everything = whole.rows_until(whole.n_rounds)

    again = RunLog(whole.facts)
    again.restore(json.loads(json.dumps(whole.rows_until(last))))
    assert again.n_rounds == last
    again.restore(
        {name: rows[len(again.rows_until(last)[name]) :] for name, rows in everything.items()}
    )
    assert (again.n_rounds, again.total_time) == (whole.n_rounds, whole.total_time)
    assert again.failure_counts == whole.failure_counts
    for name, log in (("whole", whole), ("again", again)):
        (tmp_path / name).mkdir()
        log.write(tmp_path / name, "full")
    assert differing_files(tmp_path / "whole", tmp_path / "again") == set()


def test_a_run_with_missing_rounds_writes_nothing(tmp_path: Path) -> None:
    """One of two rounds would otherwise look like a run with T = 1."""
    log = RunLog(FACTS)
    log.add(simple_round(1))
    with pytest.raises(RoundRecordError, match="only 1 of 2 rounds"):
        log.write(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_a_required_column_cannot_be_empty() -> None:
    """Parquet itself refuses a missing value where the schema promises one."""
    schema = pa.schema([pa.field("round", pa.int32(), nullable=False)])
    with pytest.raises((pa.ArrowInvalid, ValueError)):
        table_bytes([{"round": None}], schema)
