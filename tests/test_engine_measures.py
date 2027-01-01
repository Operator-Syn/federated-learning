"""The measures in a run's summary, worked out again from the files of the run (T-MET-01 to 06)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ambagai.engine import run as engine_run
from ambagai.engine import updates
from ambagai.engine.measures import floor_fields
from ambagai.engine.native import NativeEngine
from ambagai.logging.finished_run import FinishedRun, open_run
from ambagai.logging.log_files import EVENTS_FILE
from ambagai.logging.read_events import Event, read_events
from ambagai.logging.summary import MAY_BE_EMPTY, METRIC_FIELDS, SummaryError
from tests.engine_faults import fails_at_bhs05
from tests.test_engine_native import baseline_config


def do_run(root: Path, folder: Path, *overrides: str) -> tuple[FinishedRun, list[Event]]:
    """Do a short baseline run and return it with the values of its events by name."""
    NativeEngine(root).run(baseline_config(root, *overrides), 0, folder)
    return open_run(folder), read_events(folder / EVENTS_FILE)


def data_of(events: list[Event], name: str) -> Event:
    """The values of the only event with this name."""
    [event] = [event for event in events if event["event"] == name]
    return event["data"]


def by_tier(run: FinishedRun, values: list[float | None]) -> dict[str, float]:
    """The mean of each tier, worked out with a plain loop."""
    pairs = list(zip(values, run.tiers, strict=True))
    return {
        name: float(np.mean([value for value, tier in pairs if tier == name and value is not None]))
        for name in ("high", "medium", "low")
    }


def test_every_measure_follows_from_the_files(small_dataset: Path, tmp_path: Path) -> None:
    """Counted again from ``rounds.parquet`` and ``tiers.json``."""
    # Another target than 0.10, which is also the share of the lowest stations.
    settings = ("availability.scenario=S2", "exp2.participation_target=0.3")
    run, events = do_run(small_dataset, tmp_path / "run", *settings)
    summary, rounds = run.summary, run.rounds()
    for field, column in (("u", "aggregated"), ("selection_rate", "selected")):
        counted = np.bincount(np.concatenate(rounds[column].tolist()).astype(int), minlength=47)
        assert summary[field] == (counted / 4).tolist()
    rates = summary["u"]
    assert summary["min_u"] == min(rates) == 0
    assert summary["n_below_target"] == sum(rate < 0.3 for rate in rates)
    assert 0 < summary["jain_u"] < 1 and summary["sd_u"] == pytest.approx(np.std(rates))
    for tier, mean in summary["tier_mean_u"].items():
        own = [rate for rate, name in zip(rates, run.tiers, strict=True) if name == tier]
        assert mean == pytest.approx(sum(own) / len(own))
    assert summary["mean_round_duration"] == pytest.approx(rounds["duration"].mean())
    assert summary["total_time"] == rounds["cum_time"].iloc[-1]
    logged = data_of(events, "run_measured")
    assert logged["stations_below_target"] == [s for s, rate in enumerate(rates) if rate < 0.3]
    assert logged["stations_with_lowest_participation"] == [
        station for station, rate in enumerate(rates) if rate == 0
    ]
    assert "nobody_ever_took_part" not in {event["event"] for event in events}


def test_the_scores_agree_with_each_other(small_dataset: Path, tmp_path: Path) -> None:
    """Pooled counts, station counts, recalls, flags and tier means are one story."""
    run, events = do_run(small_dataset, tmp_path / "run")
    summary, scored = run.summary, data_of(events, "final_model_scored")
    pooled = np.array(summary["test_confusion"])
    assert np.array(scored["test_confusion_by_station"]).sum(axis=0).tolist() == pooled.tolist()
    recalls = np.diag(pooled) / pooled.sum(axis=1)
    assert summary["per_class_recall"] == pytest.approx(recalls.tolist())
    assert summary["overall_test_ba"] == pytest.approx(recalls.mean())
    assert summary["tier_mean_ba"] == pytest.approx(by_tier(run, summary["station_test_ba"]))
    means = summary["tier_mean_ba"]
    assert summary["tier_gap_ba"] == pytest.approx(means["high"] - means["low"])
    scores = summary["station_test_ba"]
    lowest = sorted(ba for ba in scores if ba is not None)[:5]
    named = data_of(events, "run_measured")["stations_with_lowest_scores"]
    assert [scores[station] for station in named] == lowest
    assert summary["lowest10_mean_ba"] == pytest.approx(np.mean(lowest))
    flagged = [run.tiers[int(station)] for station in summary["station_ba_flags"]]
    assert summary["tier_n_flagged"] == {t: flagged.count(t) for t in ("high", "medium", "low")}


def test_only_fields_that_may_be_empty_are(small_dataset: Path, tmp_path: Path) -> None:
    """And the log gives the reason for each."""
    run, events = do_run(small_dataset, tmp_path / "run")
    empty = {name for name in METRIC_FIELDS if run.summary[name] is None}
    assert empty == {
        "n_below_rho",
        "floor_slot_share",
        "floor_violations",
        "time_to_tau",
        "reached_tau",
    }
    assert data_of(events, "run_measured")["left_empty"] == {n: MAY_BE_EMPTY[n] for n in empty}


def test_a_run_in_which_nobody_ever_took_part(small_dataset: Path, tmp_path: Path) -> None:
    """Everyone is offline all the time: rates of 0, no evenness, rounds until D, and a warning."""
    offline = ("availability.scenario=S1", "availability.S1_p=0.000001")
    run, events = do_run(small_dataset, tmp_path / "run", *offline)
    summary = run.summary
    assert summary["u"] == [0.0] * 47 and summary["n_below_target"] == 47
    assert summary["jain_u"] is None and max(summary["selection_rate"]) > 0
    assert summary["mean_round_duration"] == pytest.approx(summary["D"])
    assert summary["overall_test_ba"] > 0
    [warning] = [event for event in events if event["event"] == "nobody_ever_took_part"]
    assert warning["level"] == "WARNING"


def test_a_failed_station_did_not_take_part(
    small_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Station 4 is selected in every round and fails in every one, so its rate is 0 of 4."""
    monkeypatch.setattr(updates, "local_train", fails_at_bhs05)
    everyone = ("fl.K=47", "availability.scenario=S0")
    summary = do_run(small_dataset, tmp_path / "run", *everyone)[0].summary
    assert summary["selection_rate"] == [1.0] * 47
    assert summary["u"] == [0.0 if station == 4 else 1.0 for station in range(47)]
    assert summary["min_u"] == 0 and summary["has_skipped_trainings"]
    # A round in which a station failed lasts until the deadline.
    assert summary["mean_round_duration"] == pytest.approx(summary["D"])


class Rounds:
    """Two rounds with three slots each, of which the floor filled one and none."""

    def column(self, name: str) -> list[list[int]]:
        """One of the three columns the floor audit reads."""
        return {
            "available_all": [[0, 1, 2, 3], [0, 1, 2, 3]],
            "floor_picks": [[2], []],
            "selected": [[0, 1, 2], [0, 1, 3]],
        }[name]


def test_the_floor_is_audited_only_when_there_is_one() -> None:
    """With rho 0.5, stations 2 and 3 are below; 1 of 6 slots went to the floor.

    In round 1 all four stations are behind. With three places one of them has to wait. With four
    places station 3 was left out, which breaks the rule in one round.
    """
    rates = np.array([1.0, 0.5, 0.4, 0.0])
    assert floor_fields(Rounds(), rates, 0.0, 3) == {}  # type: ignore[arg-type]
    fields = floor_fields(Rounds(), rates, 0.5, 3)  # type: ignore[arg-type]
    assert fields == {
        "n_below_rho": 2,
        "floor_slot_share": pytest.approx(1 / 6),
        "floor_violations": 0,
    }
    with_room = floor_fields(Rounds(), rates, 0.5, 4)  # type: ignore[arg-type]
    assert with_room["floor_violations"] == 1


def test_a_measure_that_was_forgotten_stops_the_run(
    small_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It would otherwise look like one that does not apply."""
    real = engine_run.run_measures
    monkeypatch.setattr(engine_run, "run_measures", lambda *a: real(*a) | {"min_u": None})
    with pytest.raises(SummaryError, match="did not work out min_u"):
        do_run(small_dataset, tmp_path / "run")
    assert not (tmp_path / "run").exists()
