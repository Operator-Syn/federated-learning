"""One round's record: what follows from it, its table rows and the checks (plan 12, T-LOG-02)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from ambagai.logging.round_record import (
    RoundRecord,
    RoundRecordError,
    RunFacts,
    ValidationScores,
    check_round,
)
from ambagai.logging.round_rows import failure_rows, round_row, state_rows, station_rows
from ambagai.logging.training_failures import FailedAttempt

FACTS = RunFacts(
    n_stations=6, n_rounds=3, deadline=12.0, sees_availability=False, timeout_reachable=False
)
DROPPING_LATE = replace(FACTS, timeout_reachable=True)

# Stations 1, 2, 3 and 4 are selected. 4 is offline, 3 is online but needs 20 > D = 12.
ROUND = RoundRecord(
    round=2,
    available=[0, 1, 2, 3],
    selected=[4, 2, 1, 3],
    returned=[2, 1, 3],
    duration=12.0,
    round_times=np.array([3.0, 4.0, 7.0, 20.0, 5.0, 6.0]),
    train_loss={1: 0.5, 2: float("nan"), 3: 0.25},
    state={"weights": {1: 0.25, 2: 0.25, 3: 0.5}},
)


# ---------------------------------------------------------------------------------- table rows
def test_the_round_row_tells_the_groups_of_stations_apart() -> None:
    """Selected, returned, rejected, aggregated, late and unreachable, each in its own column."""
    record = replace(ROUND, rejected=[2], state={"weights": {1: 1 / 3, 3: 2 / 3}})
    row = round_row(record, FACTS, cum_time=30.0)
    assert row["selected"] == [1, 2, 3, 4]
    assert row["returned"] == [1, 2, 3]
    assert row["rejected"] == [2]
    assert row["aggregated"] == [1, 3]
    assert row["timeouts"] == [3]
    assert row["unreachable"] == [4]
    assert (row["duration"], row["cum_time"], row["weight_sum"]) == (12.0, 30.0, 1.0)


@pytest.mark.parametrize(("sees", "checked_in"), [(True, [0, 1, 2, 3]), (False, [])])
def test_checked_in_is_what_the_mechanism_could_see(sees: bool, checked_in: list[int]) -> None:
    """A blind mechanism saw nobody; who was online is kept beside it either way."""
    row = round_row(ROUND, replace(FACTS, sees_availability=sees), cum_time=0.0)
    assert row["checked_in"] == checked_in
    assert row["available_all"] == [0, 1, 2, 3]
    assert row["n_checked_in"] == 4


def test_scores_are_null_until_they_are_computed() -> None:
    """No score gives null; a given one is kept; NaN is stored as null."""
    assert round_row(ROUND, FACTS, 0.0)["val_ba"] is None
    scored = replace(ROUND, validation=ValidationScores(ba=0.6, loss=float("nan")))
    row = round_row(scored, FACTS, 0.0)
    assert (row["val_ba"], row["val_loss"], row["val_recall_surge"]) == (0.6, None, None)


def test_every_selected_station_gets_a_row_with_its_reason() -> None:
    """A late station that still counts is ``ok``; a loss of NaN is null."""
    rows = {row["station"]: row for row in station_rows(ROUND)}
    assert {s: row["reason"] for s, row in rows.items()} == {
        1: "ok", 2: "ok", 3: "ok", 4: "unavailable",
    }  # fmt: skip
    assert [rows[s]["train_loss"] for s in (1, 2, 3, 4)] == [0.5, None, 0.25, None]
    assert [rows[s]["weight"] for s in (1, 2, 3, 4)] == [0.25, 0.25, 0.5, 0.0]
    assert [rows[s]["round_time"] for s in (1, 2, 3, 4)] == [4.0, 7.0, 20.0, 5.0]


def test_a_dropped_and_a_rejected_station_have_their_own_reason() -> None:
    """Station 3 is late and dropped, station 2 came back unusable. Both weigh 0."""
    record = replace(ROUND, returned=[1, 2], rejected=[2], state={"weights": {1: 1.0}})
    check_round(record, DROPPING_LATE)
    rows = {row["station"]: row for row in station_rows(record)}
    assert (rows[3]["reason"], rows[3]["returned"], rows[3]["weight"]) == ("timeout", False, 0.0)
    assert (rows[2]["reason"], rows[2]["returned"], rows[2]["weight"]) == ("rejected", True, 0.0)


def test_a_failed_and_a_recovered_station_are_told_apart() -> None:
    """Station 2 failed twice and is skipped. Station 1 failed once and counts like any other."""
    first, second = (FailedAttempt(n, "error", "made up", error="ValueError") for n in (1, 2))
    record = replace(
        ROUND,
        returned=[1, 3],
        failures={2: (first, second), 1: (first,)},
        failed=[2],
        state={"weights": {1: 0.5, 3: 0.5}},
    )
    check_round(record, FACTS)
    row = round_row(record, FACTS, cum_time=0.0)
    assert (row["failed"], row["returned"], row["unreachable"]) == ([2], [1, 3], [4])
    reasons = {row["station"]: row["reason"] for row in station_rows(record)}
    assert reasons == {1: "ok", 2: "failed", 3: "ok", 4: "unavailable"}
    rows = [(row["station"], row["attempt"], row["outcome"]) for row in failure_rows(record)]
    assert rows == [(1, 1, "recovered"), (2, 1, "skipped"), (2, 2, "skipped")]


def test_mechanism_state_has_a_row_for_every_station() -> None:
    """What the mechanism reports is filled in; the rest, and a NaN score, is null."""
    rate, score = np.linspace(0.1, 0.6, 6), np.array([np.nan, 1, 2, 3, 4, 5])
    record = replace(ROUND, state={**ROUND.state, "rate": rate, "score": score, "h_r": 1.5})
    rows = state_rows(record, FACTS)
    assert [row["station"] for row in rows] == list(range(6))
    assert [row["rate"] for row in rows] == pytest.approx(rate.tolist())
    assert [row["score"] for row in rows] == [None, 1, 2, 3, 4, 5]
    assert {row["queue"] for row in rows} == {row["probability"] for row in rows} == {None}
    assert {row["weight_sum"] for row in rows} == {1.0}
    assert round_row(record, FACTS, 0.0)["h_r"] == 1.5


def test_floor_picks_are_recorded() -> None:
    """The floor's part of the selection (M5) already has its columns."""
    floor = {"floor_set_size": 4, "floor_picks": [3, 1], "floor_deficit": 1.5}
    record = replace(ROUND, state={**ROUND.state, **floor})
    row = round_row(record, FACTS, 0.0)
    assert (row["floor_set_size"], row["floor_picks"], row["floor_deficit"]) == (4, [1, 3], 1.5)


def test_a_round_without_a_floor_has_no_deficit() -> None:
    """Null and not 0, which would read as a floor that nobody was behind."""
    assert round_row(ROUND, FACTS, 0.0)["floor_deficit"] is None


def test_a_round_with_nobody_selected_has_a_round_row_only() -> None:
    """No station row, and weights that add up to 0."""
    record = replace(ROUND, selected=[], returned=[], train_loss={}, state={})
    check_round(record, FACTS)
    assert station_rows(record) == []
    assert round_row(record, FACTS, 0.0)["weight_sum"] == 0.0


# -------------------------------------------------------------------------------------- checks
def test_a_consistent_round_passes() -> None:
    """The example itself, with late updates counting."""
    check_round(ROUND, FACTS)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"selected": [1, 1, 2, 3, 4]}, "selected lists a station twice"),
        ({"selected": [1, 2, 3, 4, 6]}, "selected has a station outside 0 to 5"),
        ({"available": [-1, 1, 2, 3]}, "available has a station outside"),
        ({"returned": [1, 2]}, r"returned, but .* could answer are \[1, 2, 3\]"),
        ({"returned": [1, 2, 3, 4]}, "recorded as returned"),
        ({"returned": [0, 1, 2, 3]}, "recorded as returned"),
        ({"rejected": [4]}, "did not all return"),
        ({"failed": [2], "returned": [1, 3]}, "skipped without a failed try"),
        ({"failures": {4: ()}}, "not all of them trained"),
        ({"failures": {2: ()}, "failed": [2]}, "recorded as returned"),
        ({"state": {"weights": {0: 1.0}}}, "not selected has an aggregation weight"),
        ({"state": {"floor_picks": [5]}}, "floor pick was not selected"),
        ({"state": {"rate": np.ones(5)}}, "rate needs one value for each of 6"),
        ({"round_times": np.ones(5)}, "round_times needs one time for each of 6"),
        ({"round_times": np.full(6, np.nan)}, "round_times holds a value"),
        ({"duration": 12.5}, "not between 0 and D"),
        ({"duration": float("nan")}, "not between 0 and D"),
        ({"train_loss": {9: 0.1}}, "train_loss has a station outside"),
    ],
)
def test_a_round_that_contradicts_itself_is_refused(
    change: dict[str, object], message: str
) -> None:
    """The message names the round and the problem."""
    with pytest.raises(RoundRecordError, match=f"round 2: .*{message}"):
        check_round(replace(ROUND, **change), FACTS)  # type: ignore[arg-type]


def test_a_late_station_cannot_return_when_late_updates_are_dropped() -> None:
    """The same round is right with the switch off and wrong with it on."""
    with pytest.raises(RoundRecordError, match=r"could answer are \[1, 2\]"):
        check_round(ROUND, DROPPING_LATE)
