"""The reference round loop, in plain PyTorch and NumPy (plan chapters 02 and 09, Ch3 3.4.1).

A run has three parts:

1. :func:`prepare` fixes everything before round 1: the data, the first global model, who is online
   in which round, the station times and the deadline.
2. :func:`run_rounds` plays the T rounds. Each round selects, trains, averages, scores and logs.
3. :func:`run_simulation` writes the run folder around the two and scores the test months once.

The loop never asks which mechanism, scenario or model it runs. Those are chosen by config strings
and reached through their interfaces, so a new one needs no change here.

Stations are positions 0 to 46 in sorted station-id order in every list and array.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ambagai.config.schema import ResolvedConfig
from ambagai.engine.conditions import RunConditions, draw_conditions, write_conditions
from ambagai.engine.determinism import pin_determinism
from ambagai.engine.evaluate import (
    TestScores,
    check_every_level,
    score_test,
    score_validation,
)
from ambagai.engine.rounds import (
    candidate_stations,
    check_selection,
    check_weights,
    online_stations,
    settle_round,
)
from ambagai.engine.seeds import SeedStreams, derive_streams
from ambagai.engine.updates import check_updates, train_stations
from ambagai.logging.final_model import write_final_model
from ambagai.logging.provenance import data_manifests
from ambagai.logging.round_record import RoundRecord, RunFacts, ValidationScores
from ambagai.logging.run_folder import start_run
from ambagai.logging.runlog import ROUNDS_FILE, RunLog
from ambagai.logging.summary import RunSummary
from ambagai.models.base import Classifier
from ambagai.models.build import build_model
from ambagai.models.params import Params, count_parameters, get_params, params_hash, set_params
from ambagai.selection.base import RunContext, Selector
from ambagai.selection.build import build_selector, selection_stream
from ambagai.training.prepared import find_prepared_data
from ambagai.training.stations import RunData, load_run_data, read_input_shape

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Simulation:
    """Everything a run has before round 1. Nothing in it is replaced while the rounds run.

    Attributes:
        config: the resolved config, with ``timing.model_size`` filled in.
        data: the stations' training rows and the pooled validation and test rows.
        conditions: who is online in which round, the station times and the deadline.
        streams: the seed's random streams.
        model: the network that every station trains in and that is scored. Its own weights are a
            workspace; the global model is the list of arrays passed from round to round.
        first_params: w(1), the first global model.
        selector: the mechanism, started for this run.
        selection_rng: the random stream the mechanism selects with.
    """

    config: ResolvedConfig
    data: RunData
    conditions: RunConditions
    streams: SeedStreams
    model: Classifier
    first_params: Params
    selector: Selector
    selection_rng: np.random.Generator

    @property
    def n_stations(self) -> int:
        """How many stations the run has (47 in the study)."""
        return len(self.data.station_ids)

    @property
    def facts(self) -> RunFacts:
        """What the run log checks every round against."""
        return RunFacts(
            n_stations=self.n_stations,
            n_rounds=self.config.fl.T,
            deadline=self.conditions.timing.deadline,
            sees_availability=self.selector.sees_availability,
            timeout_reachable=self.config.timing.timeout_reachable,
        )


# ---------------------------------------------------------------------------------- before round 1
def prepare(
    config: ResolvedConfig, data: RunData, model: Classifier, streams: SeedStreams
) -> Simulation:
    """Fix everything a run needs before round 1.

    Args:
        config: the resolved run config.
        data: the run's data, in the view the model takes.
        model: the network with its starting weights.
        streams: the seed's streams; only ``model_init`` may have been used.

    Returns:
        The simulation, ready for :func:`run_rounds`.

    Raises:
        EvaluationError: when the validation or test rows lack a demand level.
        NotImplementedError: when the mechanism or the floor is not built yet.
        ValueError: when a setting or a count cannot be used (the message says which).
    """
    check_every_level(data.validation)
    check_every_level(data.test)
    # The upload time depends on the model's size, which is known only now (Eq 3.15).
    config = config.with_model_size(count_parameters(model))
    selector = build_selector(config)
    selector.reset(RunContext(data.n_train, config.fl.K, config.fl.T, streams))
    return Simulation(
        config=config,
        data=data,
        conditions=draw_conditions(config, data.shares, data.station_ids, data.n_train, streams),
        streams=streams,
        model=model,
        first_params=get_params(model),
        selector=selector,
        selection_rng=selection_stream(config, streams),
    )


# ---------------------------------------------------------------------------------------- one round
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


def play_round(
    simulation: Simulation, round_number: int, params: Params, counts: NDArray[np.int64]
) -> tuple[Params, RoundRecord]:
    """Play one synchronous round (plan chapter 02).

    Args:
        simulation: the run.
        round_number: t, from 1.
        params: w(t); not changed.
        counts: c(s, t); not changed.

    Returns:
        w(t + 1) and what the log keeps about the round.
    """
    config, conditions, selector = simulation.config, simulation.conditions, simulation.selector
    online = conditions.online_in_round(round_number)
    round_times = conditions.round_times.in_round(round_number)

    checked_in = online_stations(online)
    selected = select_stations(simulation, round_number, checked_in, counts)
    outcome = settle_round(selected, online, round_times, conditions.timing.deadline, config.timing)
    updates = check_updates(
        train_stations(
            simulation.model,
            params,
            outcome.returned,
            simulation.data.train,
            config.train,
            simulation.streams,
            round_number,
        )
    )
    # Only usable updates are averaged. With none, the mechanism keeps w(t) (fl.empty_round_policy).
    new_params = selector.aggregate(params, updates.accepted, selected, updates.aggregated)
    # The mechanism learns who answered; a station with a broken update did answer.
    selector.observe(round_number, selected, outcome.returned)
    state = selector.state_for_log()
    check_weights(state.get("weights", {}), updates.rejected, round_number)
    record = RoundRecord(
        round=round_number,
        available=checked_in,
        selected=selected,
        returned=outcome.returned,
        duration=outcome.duration,
        round_times=round_times,
        rejected=updates.rejected,
        train_loss=updates.train_loss,
        state=state,
        validation=score_round(simulation, round_number, new_params),
    )
    return new_params, record


# --------------------------------------------------------------------------------------- the rounds
def warn_rejected(record: RoundRecord, log: logging.Logger) -> None:
    """Say in the run's log and on the screen when an update was left out of the average.

    Args:
        record: the finished round.
        log: the run's own log.
    """
    if not record.rejected:
        return
    message = (
        f"round {record.round}: left out the updates of stations {list(record.rejected)}, which "
        "hold values that are not finite numbers (training diverged; a lower train.lr is the "
        "usual fix)"
    )
    log.warning(message)
    _LOG.warning(message)


def run_rounds(simulation: Simulation, log: logging.Logger) -> tuple[Params, RunLog]:
    """Play rounds 1 to T.

    Args:
        simulation: the run, not used before: its random streams move forward.
        log: the run's own log, for warnings.

    Returns:
        The final global model w(T + 1) and the record of every round.
    """
    params = simulation.first_params
    counts = np.zeros(simulation.n_stations, dtype=np.int64)
    rounds = RunLog(simulation.facts)
    for round_number in range(1, simulation.config.fl.T + 1):
        params, record = play_round(simulation, round_number, params, counts)
        rounds.add(record)
        warn_rejected(record, log)
        counts[list(record.selected)] += 1
    return params, rounds


# ------------------------------------------------------------------------------------- the results
def summary_metrics(
    rounds: RunLog, final_validation: ValidationScores, test: TestScores
) -> dict[str, object]:
    """Collect the chapter 10 fields that a run knows by itself.

    The participation, tier and threshold fields are added in M4 (#78) and stay null until then.

    Args:
        rounds: the finished rounds.
        final_validation: scores of the final model on the validation rows.
        test: scores of the final model on the test rows.

    Returns:
        Field name to value.
    """
    return {
        "overall_test_ba": test.ba,
        "overall_val_ba_final": final_validation.ba,
        "val_ba_curve": ROUNDS_FILE,
        "per_class_recall": test.recalls,
        "station_test_ba": test.station_ba,
        "station_ba_flags": {str(s): levels for s, levels in test.station_missing.items()},
        "mean_round_duration": rounds.total_time / rounds.n_rounds,
        "total_time": rounds.total_time,
    }


def summarize(simulation: Simulation, seed: int, params: Params, rounds: RunLog) -> RunSummary:
    """Score the final model on the test months, once, and describe the run.

    Args:
        simulation: the run.
        seed: its seed.
        params: the final global model.
        rounds: the finished rounds.

    Returns:
        The run's summary.
    """
    config, timing = simulation.config, simulation.conditions.timing
    set_params(simulation.model, params)
    validation = score_validation(simulation.model, simulation.data.validation)
    test = score_test(simulation.model, simulation.data.test, simulation.n_stations)
    return RunSummary(
        condition_id=config.condition_id(),
        config_hash=config.config_hash(),
        seed=seed,
        T=rounds.n_rounds,
        D=timing.deadline,
        n_stations_d_gt_D=timing.n_slower_than_deadline,
        final_model_hash=params_hash(params),
        metrics=summary_metrics(rounds, validation, test),
    )


# ---------------------------------------------------------------------------------------- the run
def run_simulation(
    simulation: Simulation, seed: int, out_dir: Path, manifests: Mapping[str, Path]
) -> RunSummary:
    """Play a prepared run and write its folder.

    The folder gets its final name only when every file is in it, so a run that is stopped at any
    point never looks complete (:mod:`ambagai.logging.run_folder`).

    Args:
        simulation: the prepared run.
        seed: its seed.
        out_dir: the run's final folder.
        manifests: the data manifests for ``provenance.json``; empty for made-up data.

    Returns:
        The run's summary.

    Raises:
        RunFolderError: when ``out_dir`` already holds a run or cannot be completed.
    """
    config = simulation.config
    with start_run(out_dir, config, seed, manifests) as run:
        write_conditions(run.path, simulation.conditions)
        # Two approaches run on one seed must show the same value here (plan chapter 09).
        run.log.info("first model %s", params_hash(simulation.first_params))
        params, rounds = run_rounds(simulation, run.log)
        summary = summarize(simulation, seed, params, rounds)
        rounds.write(run.path, config.log.round_level)
        if config.log.save_final_model:
            write_final_model(run.path, simulation.model.state_dict())
        run.finish(summary)
    return summary


class NativeEngine:
    """Registry entry ``native``: one run in one process, one station after another."""

    name = "native"

    def __init__(self, root: Path) -> None:
        """Create the engine.

        Args:
            root: the repository root, which holds ``data/processed``.
        """
        self.root = root

    def run(self, config: ResolvedConfig, seed: int, out_dir: Path) -> RunSummary:
        """Run one condition for one seed and write one run folder.

        Args:
            config: the resolved run config.
            seed: the run's seed.
            out_dir: the run's final folder.

        Returns:
            The run's summary.

        Raises:
            PreparedDataError: when ``data build`` has to run first.
            RunFolderError: when ``out_dir`` already holds a run.
            NotImplementedError: when the mechanism or the floor is not built yet.
            ValueError: when a setting or a value cannot be used (the message says which).
        """
        pin_determinism(config.engine)
        files = find_prepared_data(config, self.root)
        streams = derive_streams(seed)
        model = build_model(config.model, read_input_shape(files), streams.model_init)
        data = load_run_data(files, model.input_kind)
        simulation = prepare(config, data, model, streams)
        return run_simulation(simulation, seed, out_dir, data_manifests(self.root))
