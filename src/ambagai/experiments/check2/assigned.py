"""What availability each scenario should have, taken from Table 3.2 and not from the simulator.

Validation check 2 must also notice when the simulator hands a station the wrong chance. It would
not if it asked the simulator what the chance is. So the table is written out here a second time,
on purpose: a chance per tier and, for S3, how strongly one round resembles the one before.

A new scenario needs one line in :data:`TABLE_3_2` before check 2 can judge it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ambagai.availability.tiers import TIER_NAMES
from ambagai.config.schema import ResolvedConfig


class UnknownScenarioError(ValueError):
    """A scenario has no line in :data:`TABLE_3_2`, so nothing says what to expect of it."""


@dataclass(frozen=True)
class Condition:
    """One scenario as the experiments run it.

    Attributes:
        label: as in ``exp3.scenarios``, for example ``S2`` or ``S4@0.3``.
        scenario: the scenario's name, ``S4``.
        low_tier_p: the sweep value of an S4 condition, otherwise None.
    """

    label: str
    scenario: str
    low_tier_p: float | None

    @property
    def settings(self) -> dict[str, object]:
        """The config keys that select this condition."""
        return {
            "availability.scenario": self.scenario,
            "availability.S4_low_tier_p": self.low_tier_p,
        }


@dataclass(frozen=True)
class Assigned:
    """What one condition should give.

    Attributes:
        tiers: tier name per station.
        chances: chance of being online per station.
        stickiness: lambda of Eq 3.5; 0 when rounds are independent.
    """

    tiers: tuple[str, ...]
    chances: NDArray[np.float64]
    stickiness: float


# A scenario's chance in one tier, from the config, the tier's name and the condition.
_Chance = Callable[[ResolvedConfig, str, Condition], float]


def _tier_chance(config: ResolvedConfig, tier: str, condition: Condition) -> float:
    """Return the tier's chance under S2 and S3."""
    return config.tiers.probabilities[TIER_NAMES.index(tier)]


def _sweep_chance(config: ResolvedConfig, tier: str, condition: Condition) -> float:
    """Return the chance under S4: the sweep value for the low tier, as S2 for the others."""
    if tier == "low" and condition.low_tier_p is not None:
        return condition.low_tier_p
    return _tier_chance(config, tier, condition)


TABLE_3_2: dict[str, _Chance] = {
    "S0": lambda config, tier, condition: 1.0,
    "S1": lambda config, tier, condition: config.availability.S1_p,
    "S2": _tier_chance,
    "S3": _tier_chance,
    "S4": _sweep_chance,
}

# Scenarios in which a round resembles the one before. Every other one draws rounds independently.
_STICKINESS: dict[str, Callable[[ResolvedConfig], float]] = {
    "S3": lambda config: config.availability.S3_stickiness,
}


def parse_condition(label: str) -> Condition:
    """Read a label of ``exp3.scenarios``.

    Args:
        label: ``S2``, or ``S4@0.3`` for the sweep value 0.3.

    Returns:
        The condition.
    """
    scenario, _, value = label.partition("@")
    return Condition(label, scenario, float(value) if value else None)


def assigned_availability(
    config: ResolvedConfig, condition: Condition, tiers: Sequence[str]
) -> Assigned:
    """Work out what a condition should give each station.

    Args:
        config: the resolved config, which holds the numbers of Table 3.2.
        condition: the condition.
        tiers: tier name per station.

    Returns:
        The chances and the stickiness.

    Raises:
        UnknownScenarioError: for a scenario without a line in :data:`TABLE_3_2`.
    """
    chance = TABLE_3_2.get(condition.scenario)
    if chance is None:
        raise UnknownScenarioError(
            f"validation check 2 does not know what scenario {condition.scenario} should give; "
            "add it to TABLE_3_2 in ambagai/experiments/check2/assigned.py"
        )
    no_stickiness: Callable[[Any], float] = lambda _config: 0.0  # noqa: E731
    return Assigned(
        tiers=tuple(tiers),
        chances=np.array([chance(config, tier, condition) for tier in tiers]),
        stickiness=_STICKINESS.get(condition.scenario, no_stickiness)(config),
    )
