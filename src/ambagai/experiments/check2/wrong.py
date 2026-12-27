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

from ambagai.availability.markov import MarkovOutages, simulate_chain
from ambagai.availability.scenarios import AvailabilityModel, IndependentDraws
from ambagai.experiments.check2.assigned import Assigned
from ambagai.experiments.check2.measure import Measured, is_accepted

# The smallest mistakes that check 2 promises to notice.
SMALL_SHIFT = 0.01
ONE_STATION_SHIFT = 0.05
SHARED_ROUNDS = 50
DRIFT, DRIFT_STEPS = 0.05, 10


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


@dataclass(frozen=True)
class SharedDraws:
    """In one round of 50, on average, all stations share one draw, so they drop off together.

    Every station's own chance stays right. A power cut in the whole region would look like this.

    Attributes:
        assigned: what the scenario should give.
    """

    assigned: Assigned

    def assigned_probability(self) -> NDArray[np.float64]:
        """The chances it promises, which are the right ones."""
        return self.assigned.chances

    def generate(self, rounds: int, rng: np.random.Generator) -> NDArray[np.bool_]:
        """Draw like the simulator, then copy the first station's draw in the shared rounds."""
        draws = rng.random((rounds, len(self.assigned.chances)))
        shared = rng.random(rounds) < 1 / SHARED_ROUNDS
        draws[shared] = draws[shared][:, :1]
        return simulate_chain(draws, self.assigned.chances, self.assigned.stickiness)


@dataclass(frozen=True)
class FallingChances:
    """Every chance falls during the run, from 0.05 above to 0.05 below what it should be.

    The average over the whole run is right.

    Attributes:
        assigned: what the scenario should give.
    """

    assigned: Assigned

    def assigned_probability(self) -> NDArray[np.float64]:
        """The chances it promises, which are right on average."""
        return self.assigned.chances

    def generate(self, rounds: int, rng: np.random.Generator) -> NDArray[np.bool_]:
        """Draw ten parts of equal length, each with lower chances than the one before."""
        chances = self.assigned.chances
        # A chance near 0 or 1 moves less, so that it stays a chance.
        reach = np.minimum(DRIFT, np.minimum(chances, 1 - chances))
        parts = np.array_split(rng.random((rounds, len(chances))), DRIFT_STEPS)
        steps = np.linspace(1, -1, DRIFT_STEPS)
        return np.concatenate(
            [
                simulate_chain(draws, chances + step * reach, self.assigned.stickiness)
                for step, draws in zip(steps, parts, strict=True)
            ]
        )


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
# Mistakes that no single station shows.
_HIDDEN: dict[str, Callable[[Assigned], AvailabilityModel]] = {
    f"all stations share one draw in 1 of {SHARED_ROUNDS} rounds": SharedDraws,
    f"every chance falls from {DRIFT} above to {DRIFT} below": FallingChances,
}


def wrong_generators(scenario: str, assigned: Assigned) -> list[WrongGenerator]:
    """List the wrong versions of one scenario.

    Args:
        scenario: its name.
        assigned: what it should give, with different chances per tier.

    Returns:
        Five generators, and two more when the scenario has long outages.
    """
    mistakes = _ANY | (_STICKY_ONLY if assigned.stickiness > 0 else {})
    models = {name: _generator(change(assigned)) for name, change in mistakes.items()}
    models |= {name: build(assigned) for name, build in _HIDDEN.items()}
    return [WrongGenerator(name, scenario, assigned, model) for name, model in models.items()]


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
