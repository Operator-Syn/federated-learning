#!/usr/bin/env python3
"""Compare the global model on the training and the validation months after every round.

A model overfits when it goes on getting better on the months it trains on while it gets no better,
or worse, on months it has not seen. A run records its validation score every round but no score on
the training months, so this script plays the rounds again and scores both. It writes no run folder.

The numbers in ``docs/thesis-additions/tuning-results.md`` come from this script. The rounds are the
ones of ``ambagai exp pilot``: the same settings and seed give the same model, and the script prints
its hash to compare. More rounds than the study uses show what would happen after its last one.

With ``--finished tuning`` it scores the saved final models of a finished experiment instead, one
line for each model, number of local epochs and learning rate.

The test months are never scored. It needs ``ambagai data build`` and prints totals over all
stations only.

Usage:
    measure_overfitting.py [--rounds T] [--seeds SEED [SEED ...]] [--workers N] [--set KEY=VALUE]
    measure_overfitting.py --finished tuning [--workers N]
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ambagai.config.loader import ConfigError, load_config
from ambagai.config.schema import ResolvedConfig
from ambagai.engine.determinism import pin_determinism
from ambagai.engine.evaluate import score_validation
from ambagai.engine.native import play_round
from ambagai.engine.round_steps import RoundBook
from ambagai.engine.simulation import load_simulation
from ambagai.experiments.planner import Job, PlanError
from ambagai.experiments.runner import plan_jobs, prepare_data
from ambagai.experiments.scores import final_score
from ambagai.logging.final_model import read_final_model
from ambagai.logging.round_record import ValidationScores
from ambagai.models.params import params_hash, set_params
from ambagai.training.examples import Examples
from ambagai.training.prepared import PreparedDataError
from ambagai.training.stations import PooledExamples

REPO_ROOT = Path(__file__).resolve().parent.parent
# What is averaged in each line of the table. One round alone jumps around too much.
STRETCH = 10
# The lines of the table: stretches of rounds that end here.
STRETCH_ENDS = (10, 25, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500)
# The columns: balanced accuracy and the class-weighted loss, on both sets.
COLUMNS = ("train BA", "val BA", "gap BA", "train loss", "val loss", "gap loss")


@dataclass(frozen=True)
class Curves:
    """What one run scored after every round.

    Attributes:
        seed: the run's seed.
        train_ba: balanced accuracy on the pooled training months, one value per round.
        val_ba: the same on the pooled validation months.
        train_loss: the loss on the training months, every demand level counting the same.
        val_loss: the same on the validation months.
        model_at: round to the hash of the model after it.
    """

    seed: int
    train_ba: NDArray[np.float64]
    val_ba: NDArray[np.float64]
    train_loss: NDArray[np.float64]
    val_loss: NDArray[np.float64]
    model_at: dict[int, str]


def pool(stations: Sequence[Examples]) -> PooledExamples:
    """Put the training rows of all stations in one table, as the validation rows are.

    Args:
        stations: the training rows of each station.

    Returns:
        The pooled rows.
    """
    return PooledExamples(
        examples=Examples(
            name="pooled training",
            inputs=tuple(
                np.concatenate(parts) for parts in zip(*(s.inputs for s in stations), strict=True)
            ),
            labels=np.concatenate([s.labels for s in stations]),
        ),
        stations=np.repeat(np.arange(len(stations)), [len(s.labels) for s in stations]),
    )


def play_and_score(seed: int, config: ResolvedConfig, root: Path) -> Curves:
    """Play one run and score the model after each round on both sets.

    Args:
        seed: the run's seed.
        config: its settings.
        root: the folder with ``data/processed``.

    Returns:
        The scores of every round.
    """
    pin_determinism(config.engine)
    simulation = load_simulation(config, seed, root)
    train = pool(simulation.data.train)
    params, book = simulation.first_params, RoundBook(simulation)
    on_train: list[ValidationScores] = []
    on_val: list[ValidationScores] = []
    model_at = {}
    for number in range(1, config.fl.T + 1):
        params, record = play_round(simulation, number, params, book.counts)
        book.add(record, params)
        # Training starts from ``params`` in every round, so scoring here changes nothing.
        set_params(simulation.model, params)
        on_train.append(score_validation(simulation.model, train))
        on_val.append(score_validation(simulation.model, simulation.data.validation))
        if number in STRETCH_ENDS:
            model_at[number] = params_hash(params)
    return Curves(
        seed=seed,
        train_ba=np.array([scores.ba for scores in on_train]),
        val_ba=np.array([scores.ba for scores in on_val]),
        train_loss=np.array([scores.loss_weighted for scores in on_train]),
        val_loss=np.array([scores.loss_weighted for scores in on_val]),
        model_at=model_at,
    )


@dataclass(frozen=True)
class FinalScores:
    """What the final model of one finished run scores.

    Attributes:
        job: the run.
        train_ba: balanced accuracy on the pooled training months.
        val_ba: the same on the pooled validation months.
    """

    job: Job
    train_ba: float
    val_ba: float


def score_final_model(place: tuple[Job, Path]) -> FinalScores:
    """Score the saved model of one finished run on both sets.

    Args:
        place: the run and the root of the prepared data it read.

    Returns:
        Its two scores.

    Raises:
        PlanError: when the validation score is not the one the run recorded.
    """
    job, root = place
    simulation = load_simulation(job.config, job.seed, root)
    simulation.model.load_state_dict(read_final_model(job.folder))
    train = score_validation(simulation.model, pool(simulation.data.train))
    val = score_validation(simulation.model, simulation.data.validation)
    assert train.ba is not None and val.ba is not None
    if val.ba != final_score(job.folder):
        raise PlanError(f"{job.name} scored something else on the validation months when it ran")
    return FinalScores(job, train.ba, val.ba)


def score_finished(experiment: str, root: Path, workers: int) -> list[FinalScores]:
    """Score every final model of an experiment.

    Args:
        experiment: its name.
        root: the folder with ``runs/`` and ``data/``.
        workers: how many processes at once.

    Returns:
        The scores in the order of the runs.

    Raises:
        PlanError: when a run is not there.
    """
    jobs = plan_jobs(experiment, root, [])
    missing = [job.name for job in jobs if not job.folder.is_dir()]
    if missing:
        raise PlanError(f"{len(missing)} runs of {experiment} are not finished, e.g. {missing[0]}")
    places = list(zip(jobs, prepare_data(jobs, root), strict=True))
    with multiprocessing.get_context("spawn").Pool(workers) as processes:
        return processes.map(score_final_model, places)


def finished_table(scores: Sequence[FinalScores]) -> str:
    """Average the final scores over everything but the model, E and the learning rate.

    Args:
        scores: one entry per run.

    Returns:
        A Markdown table, the smallest gap first.
    """
    groups: dict[tuple[str, int, float], list[FinalScores]] = {}
    for one in scores:
        config = one.job.config
        key = (config.model.name, config.train.local_epochs, config.train.lr)
        groups.setdefault(key, []).append(one)
    rows = []
    for (model, epochs, rate), members in groups.items():
        train = float(np.mean([one.train_ba for one in members]))
        val = float(np.mean([one.val_ba for one in members]))
        text = f"| {model} | {epochs} | {rate:g} | {len(members)} | {train:.3f} | {val:.3f} "
        rows.append((train - val, f"{text}| {train - val:.3f} |"))
    head = ["| model | E | learning rate | runs | train BA | val BA | gap BA |", "|---" * 7 + "|"]
    return "\n".join([*head, *(row for _, row in sorted(rows))])


def stretch_means(curves: Sequence[Curves], end: int) -> list[float]:
    """Average the ten rounds that end at one round over all seeds.

    Args:
        curves: one entry per seed.
        end: the last round of the stretch.

    Returns:
        The values of :data:`COLUMNS`.
    """
    part = slice(end - STRETCH, end)
    train_ba, val_ba, train_loss, val_loss = (
        float(np.mean([getattr(one, name)[part] for one in curves]))
        for name in ("train_ba", "val_ba", "train_loss", "val_loss")
    )
    return [train_ba, val_ba, train_ba - val_ba, train_loss, val_loss, val_loss - train_loss]


def table(curves: Sequence[Curves]) -> str:
    """Lay out the averages as a Markdown table.

    Args:
        curves: one entry per seed.

    Returns:
        The table, one line per stretch of ten rounds.
    """
    ends = [end for end in STRETCH_ENDS if end <= len(curves[0].val_ba)]
    lines = [
        f"| rounds | {' | '.join(COLUMNS)} |",
        "|---" * (len(COLUMNS) + 1) + "|",
    ]
    for end in ends:
        values = " | ".join(f"{value:.3f}" for value in stretch_means(curves, end))
        lines.append(f"| {end - STRETCH + 1} to {end} | {values} |")
    return "\n".join(lines)


def models(curves: Sequence[Curves], rounds: int) -> str:
    """Name the model of every seed after one round, to compare with the run folders.

    Args:
        curves: one entry per seed.
        rounds: the round.

    Returns:
        One line, or a remark when that round was not kept.
    """
    if any(rounds not in one.model_at for one in curves):
        return f"no model was noted after round {rounds}"
    names = ", ".join(f"seed {one.seed} {one.model_at[rounds][:12]}" for one in curves)
    return f"model after round {rounds}: {names}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(
        description="Compare the global model on the training and the validation months."
    )
    parser.add_argument("--rounds", type=int, help="rounds to play (default: fl.T)")
    parser.add_argument("--seeds", type=int, nargs="+", help="seeds (default: exp.seeds)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--set", action="append", default=[], help="KEY=VALUE, as in ambagai run")
    parser.add_argument("--finished", metavar="EXPERIMENT", help="score its saved final models")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="folder with data/processed")
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> tuple[list[Curves], ResolvedConfig]:
    """Play every seed, some of them side by side.

    Args:
        args: the parsed command line.

    Returns:
        The curves in the order of the seeds, and the settings of the study.
    """
    config = load_config("pilot", overrides=args.set)
    longer = load_config("pilot", overrides=[*args.set, f"fl.T={args.rounds or config.fl.T}"])
    seeds = args.seeds or config.exp.seeds
    work = partial(play_and_score, config=longer, root=args.root)
    # A new process for each run: torch's settings hold for a whole process.
    with multiprocessing.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as processes:
        curves = []
        for one in processes.imap(work, seeds):
            curves.append(one)
            print(f"played seed {one.seed}", file=sys.stderr)
    return curves, config


def main(argv: list[str] | None = None) -> int:
    """Print the table; return 1 with a message when a run cannot start."""
    args = parse_args(argv)
    if args.rounds is not None and args.rounds < STRETCH:
        print(f"error: --rounds must be at least {STRETCH}", file=sys.stderr)
        return 1
    try:
        if args.finished:
            print(finished_table(score_finished(args.finished, args.root, args.workers)))
            return 0
        curves, config = run(args)
    except (ConfigError, PlanError, PreparedDataError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(table(curves))
    print()
    print(models(curves, config.fl.T))
    return 0


if __name__ == "__main__":
    sys.exit(main())
