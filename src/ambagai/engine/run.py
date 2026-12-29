"""A whole run around the rounds: its folder, its summary and the one look at the test months.

Every engine writes its results through :func:`run_simulation` and hands it only a function that
plays the rounds, so the files of two engines have the same names, columns and meaning.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from ambagai.config.schema import ResolvedConfig
from ambagai.engine.conditions import write_conditions
from ambagai.engine.evaluate import score_test, score_validation
from ambagai.engine.events import log_measures, log_rounds_end, log_scores
from ambagai.engine.measures import run_measures
from ambagai.engine.round_steps import RoundBook
from ambagai.engine.run_identity import run_identity
from ambagai.engine.run_points import RunPoints
from ambagai.engine.simulation import Simulation, load_simulation
from ambagai.logging.final_model import write_final_model
from ambagai.logging.provenance import data_manifests
from ambagai.logging.run_folder import RunFolder, start_run
from ambagai.logging.runlog import RunLog
from ambagai.logging.summary import RunSummary, empty_metrics
from ambagai.logging.training_failures import warn_skipped
from ambagai.models.params import Params, params_hash, set_params

# Plays the rounds of a prepared run that its book does not have yet. Returns the final global model
# w(T + 1) and the record of every round.
PlayRounds = Callable[[Simulation, RoundBook], tuple[Params, RunLog]]


# ------------------------------------------------------------------------------------- the results
def summarize(simulation: Simulation, seed: int, params: Params, rounds: RunLog) -> RunSummary:
    """Score the final model on the test months, once, work out every measure and describe the run.

    Args:
        simulation: the run.
        seed: its seed.
        params: the final global model.
        rounds: the finished rounds.

    Returns:
        The run's summary.

    Raises:
        SummaryError: when a measure that every run has was not worked out.
    """
    config, timing = simulation.config, simulation.conditions.timing
    set_params(simulation.model, params)
    validation = score_validation(simulation.model, simulation.data.validation)
    test = score_test(simulation.model, simulation.data.test, simulation.n_stations)
    log_scores(validation, test)
    tiers = simulation.conditions.availability.tiers
    measures = run_measures(config, tiers, rounds, validation, test)
    log_measures(measures, empty_metrics(measures), config, rounds)
    return RunSummary(
        condition_id=config.condition_id(),
        config_hash=config.config_hash(),
        seed=seed,
        T=rounds.n_rounds,
        D=timing.deadline,
        n_stations_d_gt_D=timing.n_slower_than_deadline,
        final_model_hash=params_hash(params),
        failures=rounds.failure_counts,
        metrics=measures,
    )


# ---------------------------------------------------------------------------------------- the run
def play_or_go_on(
    run: RunFolder, simulation: Simulation, play: PlayRounds
) -> tuple[Params, RunLog]:
    """Play the rounds, after the ones that an earlier try of the same run saved.

    Args:
        run: the run's folder, already described.
        simulation: the run, before round 1.
        play: plays the rounds.

    Returns:
        The final global model and the record of every round, the same as from a run that was never
        stopped.
    """
    identity = run_identity(simulation, run.provenance)
    points = RunPoints(run.points_folder, simulation, identity, run.try_number)
    book = points.open_book()
    if points.continued:
        run.note_continued(points.continued)
    if not book.rounds_left:
        # It was stopped after its last round, while the model was scored or the files written.
        return book.params, book.rounds
    with points.saved_when_stopped(book):
        return play(simulation, book)


def run_simulation(
    config: ResolvedConfig, seed: int, root: Path, out_dir: Path, play: PlayRounds
) -> RunSummary:
    """Prepare a run, play it and write its folder.

    The folder and its log are opened before the data is read, so a run that cannot start leaves a
    log that says why.

    The folder gets its final name only when every file is in it, so a run that is stopped at any
    point never looks complete (:mod:`ambagai.logging.run_folder`). Starting it again goes on after
    the last round that was saved (:mod:`ambagai.engine.run_points`).

    Args:
        config: the resolved run config.
        seed: the run's seed.
        root: the repository root, which holds ``data/processed``.
        out_dir: the run's final folder.
        play: plays the rounds that are left; this is where the engines differ.

    Returns:
        The run's summary.

    Raises:
        RunFolderError: when ``out_dir`` already holds a run or cannot be completed.
        PreparedDataError: when ``data build`` has to run first.
        NotImplementedError: when the mechanism or the floor is not built yet.
        ValueError: when a setting or a value cannot be used (the message says which).
    """
    with start_run(out_dir, config, seed) as run:
        simulation = load_simulation(config, seed, root)
        run.describe(simulation.config, data_manifests(root))
        write_conditions(run.path, simulation.conditions)
        params, rounds = play_or_go_on(run, simulation, play)
        log_rounds_end(rounds, params)
        summary = summarize(simulation, seed, params, rounds)
        rounds.write(run.path, config.log.round_level)
        if config.log.save_final_model:
            write_final_model(run.path, simulation.model.state_dict())
        warn_skipped(summary.failures)
        run.finish(summary)
    return summary
