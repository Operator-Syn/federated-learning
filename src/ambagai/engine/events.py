"""What a run logs about its rounds and its scores, for every engine alike.

A round is one event with lists in it, written when the round ends. A run that is stopped therefore
still shows every round it played, although the tables are written only at the end of a run.
Stations are positions here, never ids. The rules are in
``docs/plan/12-logging-outputs-reporting.md``.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import TYPE_CHECKING

from ambagai.logging.events import log_event
from ambagai.logging.round_record import (
    RoundRecord,
    RunFacts,
    ValidationScores,
    aggregated_stations,
    late_stations,
    unreachable_stations,
)
from ambagai.logging.runlog import RunLog
from ambagai.models.params import Params, params_hash

if TYPE_CHECKING:
    from ambagai.engine.evaluate import TestScores
    from ambagai.engine.round_steps import OpenRound

_LOG = logging.getLogger(__name__)


# ------------------------------------------------------------------------------------- the rounds
def log_round_opened(opened: OpenRound) -> None:
    """Log who has to train, before anyone does. It is detail, for a round that never ends.

    Args:
        opened: the round after its selection.
    """
    log_event(
        _LOG,
        "round_opened",
        f"round {opened.number}: stations {opened.returned} train",
        level=logging.DEBUG,
        round=opened.number,
        selected=opened.selected,
        training=opened.returned,
    )


def _who_text(outcomes: Mapping[str, Sequence[int]]) -> str:
    """Name the stations of a round by what happened to them.

    Args:
        outcomes: every outcome with its stations.

    Returns:
        For example ``averaged 5, 6, 12; offline 4, 10``, without the outcomes nobody had.
    """
    parts = [
        f"{outcome} {', '.join(map(str, stations))}"
        for outcome, stations in outcomes.items()
        if stations
    ]
    return "; ".join(parts) or "nobody was selected"


def _score_text(scores: ValidationScores) -> str:
    """Say how good the round's model is, or that it was not scored."""
    if scores.ba is None:
        return "not scored"
    return f"validation balanced accuracy {scores.ba:.3f}"


def log_round(record: RoundRecord, facts: RunFacts, seconds: float) -> None:
    """Log everything that happened in a round.

    Args:
        record: the finished round.
        facts: what holds for every round of the run.
        seconds: how long the round took on this computer.
    """
    # Every selected station is in exactly one of these, except that a late one can still answer.
    outcomes = {
        "averaged": aggregated_stations(record),
        "offline": unreachable_stations(record),
        "late": late_stations(record, facts),
        "failed": record.failed,
        "rejected": record.rejected,
    }
    log_event(
        _LOG,
        "round_finished",
        f"round {record.round}: {_who_text(outcomes)}; {_score_text(record.validation)}",
        clock={"seconds": seconds},
        round=record.round,
        online=record.available,
        selected=record.selected,
        **outcomes,
        duration=record.duration,
        epoch_losses=record.epoch_losses,
        update_sizes=record.update_sizes,
        model_change=record.model_change,
        mechanism=record.state,
        validation=asdict(record.validation),
    )


def warn_rejected(record: RoundRecord) -> None:
    """Warn when an update was left out of the average.

    Args:
        record: the finished round.
    """
    if not record.rejected:
        return
    log_event(
        _LOG,
        "updates_rejected",
        f"round {record.round}: left out the updates of stations {list(record.rejected)}, which "
        "hold values that are not finite numbers (training diverged; a lower train.lr is the "
        "usual fix)",
        level=logging.WARNING,
        round=record.round,
        stations=record.rejected,
        epoch_losses={station: record.epoch_losses.get(station) for station in record.rejected},
    )


def _never(counts: Sequence[int]) -> list[int]:
    """List the stations with a count of 0."""
    return [station for station, count in enumerate(counts) if count == 0]


def log_rounds_end(rounds: RunLog, last_params: Params) -> None:
    """Log what the whole run did with every station, before the final model is scored.

    Args:
        rounds: all rounds of the run.
        last_params: the final global model.
    """
    reasons = rounds.reasons_by_station()
    missed = _never(reasons["ok"])
    who = f"{len(missed)} stations were never" if missed else "every station was at least once"
    log_event(
        _LOG,
        "rounds_finished",
        f"played {rounds.n_rounds} rounds; {who} part of the average",
        rounds=rounds.n_rounds,
        total_time=rounds.total_time,
        rounds_by_station_and_outcome=reasons,
        never_averaged=missed,
        last_weights_sha256=params_hash(last_params),
    )


# ------------------------------------------------------------------------------------- the scores
def log_scores(validation: ValidationScores, test: TestScores) -> None:
    """Log how good the final model is, overall and at every station.

    Args:
        validation: its scores on the validation rows.
        test: its scores on the test rows, computed once per run.
    """
    log_event(
        _LOG,
        "final_model_scored",
        f"final model: test balanced accuracy {test.ba:.3f}, validation {validation.ba:.3f}",
        test_ba=test.ba,
        test_recalls=test.recalls,
        test_ba_by_station=test.station_ba,
        levels_missing_at_station=test.station_missing,
        validation=asdict(validation),
    )
