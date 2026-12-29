"""One round as the server sees it: before the stations train, and after (plan chapter 02).

Every engine plays a round in the same three steps:

1. :func:`open_round` lets the mechanism select and works out who answers and how long it takes;
2. the engine trains the stations in ``OpenRound.returned``, in whatever way it does that;
3. :func:`close_round` leaves out the stations that failed, checks the updates, averages, scores
   and describes the round for the log.

The steps never ask which engine, mechanism, scenario or model they serve. An offline or late
station is dropped in step 1, so no engine ever trains it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from ambagai.engine.attempts import StationTraining
from ambagai.engine.evaluate import score_validation
from ambagai.engine.events import log_round, log_round_opened, warn_rejected
from ambagai.engine.rounds import (
    RoundOutcome,
    candidate_stations,
    check_selection,
    check_weights,
    online_stations,
    settle_round,
)
from ambagai.engine.simulation import Simulation
from ambagai.engine.updates import check_updates, skipped_stations
from ambagai.logging.round_record import RoundRecord, ValidationScores
from ambagai.logging.round_rows import Row
from ambagai.logging.runlog import RunLog
from ambagai.logging.stopwatch import Stopwatch
from ambagai.logging.training_failures import warn_failures
from ambagai.models.params import Params, distance, set_params


# ---------------------------------------------------------------------------- before the training
def select_stations(
    simulation: Simulation, round_number: int, checked_in: list[int], counts: NDArray[np.int64]
) -> list[int]:
    """Let the mechanism choose S(t), and check its choice.

    Args:
        simulation: the run.
        round_number: t.
        checked_in: V(t).
        counts: c(s, t), rounds each station was selected in before this one.

    Returns:
        The selected stations.

    Raises:
        SelectionError: when the choice breaks a rule.
    """
    selector, k = simulation.selector, simulation.config.fl.K
    candidates = candidate_stations(selector.sees_availability, checked_in, simulation.n_stations)
    # A copy of the counts, so that a mechanism cannot change the loop's own.
    selected = selector.select(
        round_number, candidates, checked_in, k, counts.copy(), simulation.selection_rng
    )
    check_selection(selected, candidates, k, round_number)
    return selected


@dataclass(frozen=True)
class OpenRound:
    """A round between the selection and the averaging, while the stations train.

    Attributes:
        number: t, from 1.
        checked_in: V(t), every station that is online.
        selected: S(t).
        outcome: who answers and how long the round lasts.
        round_times: d(s, t) of every station.
    """

    number: int
    checked_in: list[int]
    selected: list[int]
    outcome: RoundOutcome
    round_times: NDArray[np.float64]

    @property
    def returned(self) -> list[int]:
        """The stations that have to be trained, in the order they were selected."""
        return self.outcome.returned


def open_round(simulation: Simulation, round_number: int, counts: NDArray[np.int64]) -> OpenRound:
    """Select the stations of a round and work out which of them answer.

    Args:
        simulation: the run.
        round_number: t, from 1.
        counts: c(s, t), rounds each station was selected in before this one; not changed.

    Returns:
        The round, ready for its stations to train.

    Raises:
        SelectionError: when the mechanism's choice breaks a rule.
    """
    conditions = simulation.conditions
    online = conditions.online_in_round(round_number)
    round_times = conditions.round_times.in_round(round_number)

    checked_in = online_stations(online)
    selected = select_stations(simulation, round_number, checked_in, counts)
    outcome = settle_round(
        selected, online, round_times, conditions.timing.deadline, simulation.config.timing
    )
    opened = OpenRound(round_number, checked_in, selected, outcome, round_times)
    log_round_opened(opened)
    return opened


# ----------------------------------------------------------------------------- after the training
def validation_due(simulation: Simulation, round_number: int) -> bool:
    """Say whether this round's model is scored on the validation rows.

    By default every round is (``metrics.eval_every: 1``). With a larger step the last round is
    still scored, because the run's final validation score comes from it.

    Args:
        simulation: the run.
        round_number: t.

    Returns:
        True when it is.
    """
    config = simulation.config
    return round_number % config.metrics.eval_every == 0 or round_number == config.fl.T


def score_round(simulation: Simulation, round_number: int, params: Params) -> ValidationScores:
    """Score the new global model on the validation rows, or skip the round.

    Args:
        simulation: the run.
        round_number: t.
        params: w(t + 1).

    Returns:
        The scores, all empty in a round that is skipped.
    """
    if not validation_due(simulation, round_number):
        return ValidationScores()
    set_params(simulation.model, params)
    return score_validation(simulation.model, simulation.data.validation)


def without_failed(simulation: Simulation, opened: OpenRound, failed: list[int]) -> OpenRound:
    """Settle a round again after some of its stations failed.

    To the server a station that failed looks like one that is offline: no answer comes, so it
    waits until the deadline (``ASSUMPTION``, plan chapter 09).

    Args:
        simulation: the run.
        opened: the round as it was opened.
        failed: the stations that have nothing to send.

    Returns:
        The round without them among the returned stations. The same round when none failed.
    """
    if not failed:
        return opened
    conditions = simulation.conditions
    answering = conditions.online_in_round(opened.number).copy()
    answering[failed] = False
    outcome = settle_round(
        opened.selected,
        answering,
        opened.round_times,
        conditions.timing.deadline,
        simulation.config.timing,
    )
    return replace(opened, outcome=outcome)


def times_of(stations: Sequence[int], opened: OpenRound) -> dict[int, float]:
    """Return how long some stations took in a round.

    Args:
        stations: the stations.
        opened: the round.

    Returns:
        d(s, t) by station position.
    """
    return {station: float(opened.round_times[station]) for station in stations}


def close_round(
    simulation: Simulation,
    opened: OpenRound,
    params: Params,
    trainings: Mapping[int, StationTraining],
) -> tuple[Params, RoundRecord]:
    """Average the updates of a round, score the new model and describe the round.

    Args:
        simulation: the run.
        opened: the round.
        params: w(t); not changed.
        trainings: what became of the training of every station in ``opened.returned``. Their
            order in the mapping does not matter: they are read in the order the stations were
            selected, so an engine may collect them as they come in.

    Returns:
        w(t + 1) and what the log keeps about the round.

    Raises:
        KeyError: when a station that had to train is missing.
        SelectionError: when the mechanism's averaging breaks a rule.
    """
    selector = simulation.selector
    in_order = {station: trainings[station] for station in opened.returned}
    failed = skipped_stations(in_order)
    opened = without_failed(simulation, opened, failed)
    answers = {s: t.update for s, t in in_order.items() if t.update is not None}
    updates = check_updates(answers, params)
    # Only usable updates are averaged. With none, the mechanism keeps w(t) (fl.empty_round_policy).
    new_params = selector.aggregate(params, updates.accepted, opened.selected, updates.aggregated)
    # The mechanism learns who answered: a station with a broken update did, a failed one did not.
    selector.observe(
        opened.number, opened.selected, opened.returned, times_of(opened.returned, opened)
    )
    state = selector.state_for_log()
    check_weights(state.get("weights", {}), [*updates.rejected, *failed], opened.number)
    record = RoundRecord(
        round=opened.number,
        available=opened.checked_in,
        selected=opened.selected,
        returned=opened.returned,
        duration=opened.outcome.duration,
        round_times=opened.round_times,
        rejected=updates.rejected,
        failures={station: t.failures for station, t in in_order.items() if t.failures},
        failed=failed,
        train_loss=updates.train_loss,
        epoch_losses=updates.epoch_losses,
        update_sizes=updates.update_sizes,
        model_change=distance(new_params, params),
        state=state,
        validation=score_round(simulation, opened.number, new_params),
    )
    return new_params, record


# ------------------------------------------------------------------------- what the rounds leave
class RoundBook:
    """What a run remembers from round to round, and all it needs to go on from there.

    Attributes:
        params: the global model after the last finished round; the first model before round 1.
        counts: c(s, t), rounds each station was selected in so far.
        rounds: the record of every finished round.
    """

    def __init__(
        self, simulation: Simulation, after_round: Callable[[RoundBook], None] | None = None
    ) -> None:
        """Start with no round played.

        Args:
            simulation: the run.
            after_round: called with this book after every round, for example to save a point.
        """
        self.params: Params = simulation.first_params
        self.counts: NDArray[np.int64] = np.zeros(simulation.n_stations, dtype=np.int64)
        self.rounds = RunLog(simulation.facts)
        self._after_round = after_round
        self._watch = Stopwatch()

    @property
    def rounds_left(self) -> range:
        """The numbers of the rounds that still have to be played."""
        return range(self.rounds.n_rounds + 1, self.rounds.facts.n_rounds + 1)

    def restore(self, params: Params, rows: Mapping[str, list[Row]]) -> None:
        """Take over the finished rounds of a stopped run.

        Args:
            params: the global model after the last of them.
            rows: their rows, from :meth:`ambagai.logging.runlog.RunLog.rows_until`.
        """
        self.params = params
        self.rounds.restore(rows)
        for selected in self.rounds.column("selected"):
            self.counts[selected] += 1

    def add(self, record: RoundRecord, params: Params) -> None:
        """Keep a finished round and log it.

        Args:
            record: the round, the next one in order.
            params: the global model it ended with.

        Raises:
            RoundRecordError: when its facts contradict each other or the run.
        """
        self.rounds.add(record)
        self.params = params
        warn_failures(record.round, record.failures, record.failed)
        warn_rejected(record)
        log_round(record, self.rounds.facts, self._watch.seconds)
        self._watch = Stopwatch()
        self.counts[list(record.selected)] += 1
        if self._after_round is not None:
            self._after_round(self)
