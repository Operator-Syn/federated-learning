"""What validation check 2 logs: how every condition and every wrong generator was judged.

Stations are positions, never ids. The rules are in ``docs/plan/12-logging-outputs-reporting.md``.
"""

from __future__ import annotations

import logging
from dataclasses import asdict

from ambagai.experiments.check2.measure import Measured, follows_original_rule, is_accepted
from ambagai.experiments.check2.wrong import Rejection
from ambagai.logging.events import log_event

_LOG = logging.getLogger(__name__)


def outside_its_limit(measured: Measured, same_chances: bool) -> list[str]:
    """Name everything about a condition that is not accepted.

    Args:
        measured: the condition.
        same_chances: whether the simulator assigned the chances of Table 3.2.

    Returns:
        A few words per problem; empty for an accepted condition.
    """
    stations, tiers = measured.stations, measured.tiers
    outside = (~stations["inside"]).sum()
    off_tiers = ", ".join(tiers.loc[~tiers["inside"], "tier"])
    off_outages = ", ".join(tiers.loc[~tiers["outage_inside"], "tier"])
    problems = {
        "other chances than Table 3.2": not same_chances,
        f"{outside} of {len(stations)} stations": outside > 0,
        f"the average of the tiers {off_tiers}": bool(off_tiers),
        f"the outages of the tiers {off_outages}": bool(off_outages),
        "the spread of the number online": not measured.spread.inside,
    }
    return [problem for problem, found in problems.items() if found]


def log_condition(measured: Measured, same_chances: bool, code: str) -> None:
    """Log how one condition was judged, by the rule in use and by the original one."""
    accepted = is_accepted(measured) and same_chances
    problems = outside_its_limit(measured, same_chances)
    verdict = (
        f"outside its limit: {'; '.join(problems)}" if problems else "everything within limits"
    )
    log_event(
        _LOG,
        "availability_checked",
        f"{measured.label} over {measured.rounds:,} rounds: {verdict}",
        level=logging.INFO if accepted else logging.WARNING,
        condition=measured.label,
        rounds=measured.rounds,
        accepted=accepted,
        problems=problems,
        chances_as_table_3_2=same_chances,
        accepted_by_original_rule=follows_original_rule(measured),
        stations_outside_99_interval=int((~measured.stations["inside_interval"]).sum()),
        largest_station_gap=measured.stations["gap"].abs().max(),
        tiers=measured.tiers.to_dict("records"),
        spread_of_number_online=asdict(measured.spread),
        fingerprint=code,
    )


def log_wrong(rejection: Rejection) -> None:
    """Log whether a wrong generator was caught; one that was not is a warning."""
    generator = rejection.generator
    log_event(
        _LOG,
        "wrong_generator_checked",
        f"wrong {generator.imitates} ({generator.mistake}): "
        + ("rejected, as it should be" if rejection.caught else "ACCEPTED"),
        level=logging.INFO if rejection.caught else logging.WARNING,
        imitates=generator.imitates,
        mistake=generator.mistake,
        rejected=rejection.caught,
        stations_outside=int((~rejection.measured.stations["inside"]).sum()),
        tiers=rejection.measured.tiers.to_dict("records"),
        spread_of_number_online=asdict(rejection.measured.spread),
    )
