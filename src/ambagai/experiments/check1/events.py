"""What validation check 1 logs. The trainings have logs of their own in their folders."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import asdict

from ambagai.experiments.check1.compare import Comparison
from ambagai.experiments.check1.effort import Effort
from ambagai.experiments.check1.exact import TOLERANCE, ExactCase
from ambagai.experiments.check1.overfitting import Overfitting
from ambagai.logging.events import log_event

_LOG = logging.getLogger(__name__)


def log_exact_case(case: ExactCase, wrong: Mapping[str, ExactCase]) -> None:
    """Log how far federated and pooled training are apart where they must be equal.

    Args:
        case: the outcome.
        wrong: the outcome with every wrong average, by mistake.
    """
    log_event(
        _LOG,
        "exact_case_checked",
        f"one step per station: the averaged and the pooled model are {case.apart:.1e} apart "
        f"after moving {case.moved:.3f}",
        level=logging.INFO if case.passed else logging.WARNING,
        rounds=case.rounds,
        apart=case.apart,
        moved=case.moved,
        share=case.share,
        tolerance=TOLERANCE,
        passed=case.passed,
        wrong_averages={mistake: one.share for mistake, one in wrong.items()},
        wrong_averages_accepted=[mistake for mistake, one in wrong.items() if one.passed],
    )


def log_pooled_found(total: int, missing: int, number: int) -> None:
    """Log how many pooled trainings are left to do.

    Args:
        total: how many the check needs.
        missing: how many have no usable result.
        number: which look this is; from the second on, the missing ones failed once.
    """
    log_event(
        _LOG,
        "pooled_trainings_found",
        f"{total - missing} of {total} pooled trainings are finished",
        total=total,
        missing=missing,
        look=number,
    )


def log_pooled_result(seed: int, problem: str | None, seconds: float) -> None:
    """Log how one pooled training ended.

    Args:
        seed: its seed.
        problem: why it failed, or None.
        seconds: how long it took.
    """
    log_event(
        _LOG,
        "pooled_training_ended",
        f"pooled training of seed {seed} " + (f"failed: {problem}" if problem else "finished"),
        level=logging.WARNING if problem else logging.INFO,
        seed=seed,
        problem=problem,
        clock={"seconds": round(seconds, 3)},
    )


def log_comparison(comparisons: Mapping[str, Comparison], effort: Effort) -> None:
    """Log both comparisons with the scores of every seed.

    Args:
        comparisons: both ways of comparing, by name.
        effort: how long both sides train.
    """
    gaps = ", ".join(f"{one.gap:+.3f} with {name}" for name, one in comparisons.items())
    log_event(
        _LOG,
        "trainings_compared",
        f"federated minus pooled validation balanced accuracy: {gaps}",
        effort=asdict(effort),
        gaps={name: one.gap for name, one in comparisons.items()},
        scores={name: one.scores.to_dict("list") for name, one in comparisons.items()},
    )


def log_overfitting(found: Overfitting) -> None:
    """Log the pooled model's scores in training and in validation over all passes.

    Args:
        found: the mean curves over the seeds.
    """
    best, end = found.at(found.peak), found.at(found.last)
    log_event(
        _LOG,
        "overfitting_looked_for",
        f"pooled model: validation trend highest at pass {found.peak} ({best['val_trend']:.3f}), "
        f"{end['val_trend']:.3f} at pass {found.last}; training score {best['train_ba']:.3f} then "
        f"{end['train_ba']:.3f}: " + ("it overfits" if found.is_seen else "no overfitting"),
        overfits=found.is_seen,
        highest_at_pass=found.peak,
        at_highest=best,
        at_the_end=end,
        curve=found.curve.to_dict("list"),
    )
