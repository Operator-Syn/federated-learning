"""What validation check 3 logs: how every run and every wrong floor was judged.

Stations are positions, never ids. The rules are in ``docs/plan/12-logging-outputs-reporting.md``.
"""

from __future__ import annotations

import logging

from ambagai.experiments.check3.audit import Audit
from ambagai.logging.events import log_event

_LOG = logging.getLogger(__name__)


def problems_of(audit: Audit) -> dict[str, list[int]]:
    """Name everything that is wrong with a record.

    Args:
        audit: the audit.

    Returns:
        A few words per problem, with its rounds. Empty for an accepted record.
    """
    found = {
        "another list of online stations": audit.other_online,
        "a wrong number of stations": audit.wrong_size,
        "a station left out": audit.left_out,
        "a station passed over": audit.passed_over,
        "the floor's log differs": audit.other_words,
    }
    return {problem: rounds for problem, rounds in found.items() if rounds}


def _in_words(problems: dict[str, list[int]]) -> str:
    """Write the problems with how many rounds each has."""
    return "; ".join(
        f"{problem} in {len(rounds)} round{'' if len(rounds) == 1 else 's'}"
        for problem, rounds in problems.items()
    )


def log_run_audited(audit: Audit) -> None:
    """Log the verdict on one run, with the numbers that the report shows.

    Args:
        audit: the audit of the run.
    """
    problems = problems_of(audit)
    left_out = {one.number: one.left_out for one in audit.rounds if one.left_out}
    passed_over = {one.number: one.passed_over for one in audit.rounds if one.passed_over}
    log_event(
        _LOG,
        "floor_audited",
        f"seed {audit.record.seed}: "
        + (_in_words(problems) or f"the floor was kept in all {len(audit.rounds)} rounds")
        + f"; more than K behind in {len(audit.over_full)} rounds",
        level=logging.INFO if audit.accepted else logging.WARNING,
        seed=audit.record.seed,
        accepted=audit.accepted,
        problems=problems,
        stations_left_out=left_out,
        stations_passed_over=passed_over,
        rounds_with_more_than_k_behind=audit.over_full,
        rounds_in_which_the_order_mattered=audit.order_mattered,
        floor_share=audit.floor_share,
        lowest_selection_rate=float(audit.selection_rates.min()),
    )


def log_wrong_floor(mistake: str, audit: Audit) -> None:
    """Log how a floor with a planted mistake was judged; accepting one is a warning.

    Args:
        mistake: what is wrong with it.
        audit: the audit of its replay.
    """
    problems = problems_of(audit)
    log_event(
        _LOG,
        "wrong_floor_checked",
        f"wrong on purpose, {mistake}: "
        + (f"rejected, {_in_words(problems)}" if problems else "ACCEPTED"),
        level=logging.INFO if problems else logging.WARNING,
        mistake=mistake,
        rejected=bool(problems),
        problems=problems,
    )
