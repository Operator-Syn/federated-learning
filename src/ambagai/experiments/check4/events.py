"""What validation check 4 logs: how every mechanism and every planted mistake was judged.

The stations are made up, so nothing here is about a real one. The rules are in
``docs/plan/12-logging-outputs-reporting.md``.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from ambagai.experiments.check4.faults import Rejection
from ambagai.experiments.check4.outcomes import Outcomes
from ambagai.experiments.validation import Rule
from ambagai.logging.events import log_event
from ambagai.logging.fingerprint import fingerprint

_LOG = logging.getLogger(__name__)


def log_mechanism(name: str, outcomes: Outcomes, rules: Sequence[Rule]) -> None:
    """Log how one mechanism was judged, and the settings and a code of the selections per case.

    Args:
        name: the mechanism.
        outcomes: its played cases.
        rules: its rules with their outcomes.
    """
    failed = [rule.name for rule in rules if not rule.passed]
    log_event(
        _LOG,
        "mechanism_checked",
        f"{name} on {len(outcomes)} made-up cases: "
        + (f"not as its paper says: {'; '.join(failed)}" if failed else "as its paper says"),
        level=logging.WARNING if failed else logging.INFO,
        mechanism=name,
        accepted=not failed,
        rules=[vars(rule) for rule in rules],
        cases=[
            {
                "case": key,
                "stage": one.stage.name,
                "rounds": one.stage.rounds,
                "stations": one.stage.stations,
                "K": one.stage.k,
                "expected": dict(one.case.expected),
                "settings": one.case.selection.model_dump(),
                "fingerprint": fingerprint(one.played.selected),
            }
            for key, one in outcomes.items()
        ],
    )


def log_fault(rejection: Rejection) -> None:
    """Log whether a planted mistake was noticed, and by which rules; a missed one is a warning."""
    log_event(
        _LOG,
        "wrong_mechanism_checked",
        f"{rejection.mechanism} that {rejection.fault.mistake}: "
        + ("rejected, as it should be" if rejection.caught else "ACCEPTED"),
        level=logging.INFO if rejection.caught else logging.WARNING,
        mechanism=rejection.mechanism,
        mistake=rejection.fault.mistake,
        rejected=rejection.caught,
        broken_rules=rejection.broken_rules,
    )
