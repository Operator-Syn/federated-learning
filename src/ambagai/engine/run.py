"""A whole run around the rounds: its folder, its summary and the one look at the test months.

Every engine writes its results through :func:`run_simulation` and hands it only a function that
plays the rounds, so the files of two engines have the same names, columns and meaning.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from ambagai.config.schema import ResolvedConfig
from ambagai.engine.conditions import write_conditions
from ambagai.engine.evaluate import TestScores, score_test, score_validation
from ambagai.engine.events import log_rounds_end, log_scores
from ambagai.engine.simulation import Simulation, load_simulation
from ambagai.logging.final_model import write_final_model
from ambagai.logging.provenance import data_manifests
from ambagai.logging.round_record import ValidationScores
from ambagai.logging.run_folder import start_run
from ambagai.logging.runlog import ROUNDS_FILE, RunLog
from ambagai.logging.summary import RunSummary
from ambagai.logging.training_failures import warn_skipped
from ambagai.models.params import Params, params_hash, set_params

# Plays rounds 1 to T of a prepared run. Returns the final global model w(T + 1) and the record of
# every round.
PlayRounds = Callable[[Simulation], tuple[Params, RunLog]]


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
    log_scores(validation, test)
    return RunSummary(
        condition_id=config.condition_id(),
        config_hash=config.config_hash(),
        seed=seed,
        T=rounds.n_rounds,
        D=timing.deadline,
        n_stations_d_gt_D=timing.n_slower_than_deadline,
        final_model_hash=params_hash(params),
        failures=rounds.failure_counts,
        metrics=summary_metrics(rounds, validation, test),
    )


# ---------------------------------------------------------------------------------------- the run
def run_simulation(
    config: ResolvedConfig, seed: int, root: Path, out_dir: Path, play: PlayRounds
) -> RunSummary:
    """Prepare a run, play it and write its folder.

    The folder and its log are opened before the data is read, so a run that cannot start leaves a
    log that says why.

    The folder gets its final name only when every file is in it, so a run that is stopped at any
    point never looks complete (:mod:`ambagai.logging.run_folder`).

    Args:
        config: the resolved run config.
        seed: the run's seed.
        root: the repository root, which holds ``data/processed``.
        out_dir: the run's final folder.
        play: plays the rounds; this is where the engines differ.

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
        params, rounds = play(simulation)
        log_rounds_end(rounds, params)
        summary = summarize(simulation, seed, params, rounds)
        rounds.write(run.path, config.log.round_level)
        if config.log.save_final_model:
            write_final_model(run.path, simulation.model.state_dict())
        warn_skipped(summary.failures)
        run.finish(summary)
    return summary
