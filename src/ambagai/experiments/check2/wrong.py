"""Availability generators with a planted mistake, to show that validation check 2 can fail.

A check that accepts everything also accepts a correct simulator, and its report looks the same.
So every report of check 2 also judges these wrong generators, by the same limits and with as many
rounds, and the check only passes when each of them is rejected.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from ambagai.availability.markov import MarkovOutages
from ambagai.availability.scenarios import AvailabilityModel, IndependentDraws
from ambagai.experiments.check2.assigned import Assigned
from ambagai.experiments.check2.measure import Measured, is_accepted

# The smallest mistakes that check 2 promises to notice.
SMALL_SHIFT = 0.01
ONE_STATION_SHIFT = 0.05


@dataclass(frozen=True)
class WrongGenerator:
    """A generator with one mistake.

    Attributes:
        mistake: what is wrong with it.
        imitates: the scenario it should have been.
        assigned: what that scenario should give.
        model: the wrong generator.
    """

    mistake: str
    imitates: str
    assigned: Assigned
    model: AvailabilityModel


def _generator(assigned: Assigned) -> AvailabilityModel:
    """Build a correct generator of the simulator for some chances and stickiness."""
    if assigned.stickiness > 0:
        return MarkovOutages(assigned.chances, assigned.stickiness)
    return IndependentDraws(assigned.chances)


def shifted(assigned: Assigned) -> Assigned:
    """Lower every station's chance by 0.01, or raise it where it is too small to be lowered."""
    chances = assigned.chances
    sign = np.where(chances > SMALL_SHIFT, -1, 1)
    return replace(assigned, chances=chances + sign * SMALL_SHIFT)


def one_station_off(assigned: Assigned) -> Assigned:
    """Change the chance of the last station by 0.05 and leave the other 46 as they are."""
    chances: NDArray[np.float64] = assigned.chances.copy()
    chances[-1] += ONE_STATION_SHIFT if chances[-1] <= 0.5 else -ONE_STATION_SHIFT
    return replace(assigned, chances=chances)


def tiers_swapped(assigned: Assigned) -> Assigned:
    """Give the chances out in the opposite order, from the lowest to the highest."""
    order = np.argsort(np.argsort(assigned.chances, kind="stable"), kind="stable")
    return replace(assigned, chances=np.sort(assigned.chances)[::-1][order])


def short_outages(assigned: Assigned) -> Assigned:
    """Let stations change state 1.25 times as often, so outages last 1 / 1.25 = 0.8 of L."""
    return replace(assigned, stickiness=max(0.0, 1 - 1.25 * (1 - assigned.stickiness)))


def no_outages(assigned: Assigned) -> Assigned:
    """Draw every round on its own, although the scenario has long outages."""
    return replace(assigned, stickiness=0.0)


# Mistakes that any scenario can have, and mistakes that only one with long outages can have.
_ANY: dict[str, Callable[[Assigned], Assigned]] = {
    f"every chance off by {SMALL_SHIFT}": shifted,
    f"one station's chance off by {ONE_STATION_SHIFT}": one_station_off,
    "the tiers' chances given out in the opposite order": tiers_swapped,
}
_STICKY_ONLY: dict[str, Callable[[Assigned], Assigned]] = {
    "outages a fifth too short": short_outages,
    "rounds drawn independently": no_outages,
}


def wrong_generators(scenario: str, assigned: Assigned) -> list[WrongGenerator]:
    """List the wrong versions of one scenario.

    Args:
        scenario: its name.
        assigned: what it should give, with different chances per tier.

    Returns:
        Three generators, and two more when the scenario has long outages.
    """
    mistakes = _ANY | (_STICKY_ONLY if assigned.stickiness > 0 else {})
    return [
        WrongGenerator(name, scenario, assigned, _generator(change(assigned)))
        for name, change in mistakes.items()
    ]


@dataclass(frozen=True)
class Rejection:
    """How a wrong generator was judged.

    Attributes:
        generator: the wrong generator.
        measured: its measurements.
    """

    generator: WrongGenerator
    measured: Measured

    @property
    def caught(self) -> bool:
        """Whether the limits rejected it, as they should."""
        return not is_accepted(self.measured)
