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


def log_condition(measured: Measured, same_chances: bool, code: str) -> None:
    """Log how one condition was judged, by the rule in use and by the original one."""
    accepted = is_accepted(measured) and same_chances
    log_event(
        _LOG,
        "availability_checked",
        f"{measured.label}: {int(measured.stations['inside'].sum())} of "
        f"{len(measured.stations)} stations within their limit over {measured.rounds:,} rounds",
        level=logging.INFO if accepted else logging.WARNING,
        condition=measured.label,
        rounds=measured.rounds,
        accepted=accepted,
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
