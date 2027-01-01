"""What the log tells about the completeness check: every planned run, and why it does not count."""

from __future__ import annotations

import logging

from ambagai.experiments.completeness import Completeness
from ambagai.experiments.completeness_text import next_steps, problems, summary_line
from ambagai.experiments.run_state import Checked
from ambagai.logging.events import log_event

_LOG = logging.getLogger(__name__)


def _log_expected(result: Completeness) -> None:
    """Log which runs the plan asks for, and which of them another experiment has done."""
    conditions: dict[str, str] = {}
    for one in result.checked:
        conditions[one.job.condition.label] = one.job.config.condition_id()
    seeds = sorted({one.job.seed for one in result.checked})
    again = sorted({one.job.experiment for one in result.checked} - {result.settled.name})
    log_event(
        _LOG,
        "runs_expected",
        f"{result.settled.name} needs {len(result.checked)} runs: {len(conditions)} conditions "
        f"with {len(seeds)} seeds",
        experiment=result.settled.name,
        conditions=conditions,
        seeds=seeds,
        used_again_from=again,
        chosen_before=dict(result.settled.from_before),
        without_data=result.without_data,
    )


def _log_not_usable(result: Completeness) -> None:
    """Log the planned runs that cannot be used, one event for each state they are in."""
    by_state: dict[str, list[Checked]] = {}
    for one in result.not_usable:
        by_state.setdefault(one.verdict.state.value, []).append(one)
    for state, runs in by_state.items():
        log_event(
            _LOG,
            "runs_not_usable",
            f"planned runs that do not count, {state.replace('_', ' ')}: {len(runs)}",
            level=logging.WARNING,
            state=state,
            runs=[
                {
                    "condition": one.job.condition.label,
                    "condition_id": one.job.config.condition_id(),
                    "seed": one.job.seed,
                    "reason": one.verdict.reason,
                }
                for one in runs
            ],
        )


def _log_extra(result: Completeness) -> None:
    """Log what lies in the experiment's folder beside the plan, when there is something."""
    extra = result.extra
    count = len(extra.left_out) + len(extra.unfinished) + len(extra.unusable)
    if not count:
        return
    log_event(
        _LOG,
        "extra_runs",
        f"{count} run folders are not part of the plan"
        + (f"; {len(extra.unusable)} of them stop every report" if extra.unusable else ""),
        level=logging.WARNING if extra.unusable else logging.INFO,
        left_out=extra.left_out,
        unfinished=extra.unfinished,
        unusable=extra.unusable,
    )


def log_completeness(result: Completeness) -> None:
    """Log the whole check. The comparison of the pairs has logged itself.

    Args:
        result: what the check found.
    """
    _log_expected(result)
    _log_not_usable(result)
    _log_extra(result)
    word = "passed" if result.passed else "did not pass"
    small = " as a small version only" if result.passed and result.why_small else ""
    log_event(
        _LOG,
        "completeness_checked",
        f"the completeness check {word}{small}: {summary_line(result)}",
        level=logging.INFO if result.passed else logging.WARNING,
        passed=result.passed,
        full_set=not result.why_small,
        why_small=result.why_small,
        states={state.value: count for state, count in result.counts.items()},
        problems=problems(result),
        next_steps=next_steps(result),
    )
