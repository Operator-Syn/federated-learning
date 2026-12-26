"""Availability scenarios S0 to S4 (Ch3 3.3.4, Table 3.2).

======== ============================================== ==============================
scenario chance that a station is online in a round     draws
======== ============================================== ==============================
S0       1 for every station                            every station always online
S1       ``availability.S1_p`` for every station        independent
S2       ``tiers.probabilities`` of the station's tier  independent
S3       long-run average as S2                         two-state chain (``markov.py``)
S4       as S2, low tier at ``S4_low_tier_p``           independent
======== ============================================== ==============================

Each scenario is a factory registered under its name in ``ambagai.config.registry.SCENARIOS`` and
called with the resolved config and the tier of every station. The model it returns draws the
whole run at once, before round 1, so no selection mechanism can influence it.

Every model draws one uniform number per round and station, in the same order. Under one seed the
scenarios are therefore built from the same numbers, and a longer run starts with the same rounds
as a shorter one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from ambagai.availability.markov import MarkovOutages
from ambagai.availability.tiers import TIER_NAMES
from ambagai.config.registry import SCENARIOS
from ambagai.config.schema import ResolvedConfig


class ScenarioError(ValueError):
    """A scenario lacks a setting it needs; the message names the setting."""


class AvailabilityModel(Protocol):
    """What the engine and validation check 2 need from a scenario."""

    def assigned_probability(self) -> NDArray[np.float64]:
        """Long-run chance of being online, per station."""
        ...

    def generate(self, rounds: int, rng: np.random.Generator) -> NDArray[np.bool_]:
        """Booleans of shape ``[rounds, stations]``, True where the station is online."""
        ...


@dataclass(frozen=True)
class IndependentDraws:
    """Every station and round is drawn on its own (S0, S1, S2 and S4).

    Attributes:
        probabilities: Chance of being online per station.
    """

    probabilities: NDArray[np.float64]

    def assigned_probability(self) -> NDArray[np.float64]:
        """Chance of being online per station."""
        return self.probabilities

    def generate(self, rounds: int, rng: np.random.Generator) -> NDArray[np.bool_]:
        """Draw the whole run's availability.

            online(t, s) = draw(t, s) < p(s),  draw uniform in [0, 1)

        With p = 0.7, a draw of 0.31 is online and a draw of 0.85 is offline, so 70 of 100
        rounds are online on average. With p = 1 every draw is below p, so S0 is always online.

        Args:
            rounds: Number of rounds T.
            rng: The seed's availability stream.

        Returns:
            Booleans of shape ``[rounds, stations]``, True where the station is online.
        """
        return rng.random((rounds, len(self.probabilities))) < self.probabilities


def _probability_per_tier(config: ResolvedConfig) -> dict[str, float]:
    """The S2 chance of each tier, from ``tiers.probabilities``."""
    return dict(zip(TIER_NAMES, config.tiers.probabilities, strict=True))


def _station_probabilities(
    station_tiers: Sequence[str], per_tier: Mapping[str, float]
) -> NDArray[np.float64]:
    """Give every station the chance of its tier.

    Args:
        station_tiers: Tier name per station.
        per_tier: Chance of being online per tier name.

    Returns:
        One chance per station, in the same order.
    """
    return np.array([per_tier[tier] for tier in station_tiers], dtype=np.float64)


def S0(config: ResolvedConfig, station_tiers: Sequence[str]) -> IndependentDraws:
    """Full availability: every station online in every round."""
    return IndependentDraws(np.ones(len(station_tiers)))


def S1(config: ResolvedConfig, station_tiers: Sequence[str]) -> IndependentDraws:
    """Uniform intermittent: the same chance ``availability.S1_p`` for every station."""
    return IndependentDraws(np.full(len(station_tiers), config.availability.S1_p))


def S2(config: ResolvedConfig, station_tiers: Sequence[str]) -> IndependentDraws:
    """Tiered: each station has its tier's chance from ``tiers.probabilities``."""
    return IndependentDraws(_station_probabilities(station_tiers, _probability_per_tier(config)))


def S3(config: ResolvedConfig, station_tiers: Sequence[str]) -> MarkovOutages:
    """Tiered with outages: the S2 averages, with offline stations tending to stay offline."""
    pi = _station_probabilities(station_tiers, _probability_per_tier(config))
    return MarkovOutages(pi, config.availability.S3_stickiness)


def S4(config: ResolvedConfig, station_tiers: Sequence[str]) -> IndependentDraws:
    """Connectivity sweep: S2 with the low tier at one value of the sweep.

    Raises:
        ScenarioError: when ``availability.S4_low_tier_p`` does not say which value to run.
    """
    low = config.availability.S4_low_tier_p
    if low is None:
        raise ScenarioError(
            "scenario S4 needs availability.S4_low_tier_p, the low tier's chance in this run; "
            f"choose one of {config.availability.S4_low_tier_values}"
        )
    per_tier = _probability_per_tier(config) | {"low": low}
    return IndependentDraws(_station_probabilities(station_tiers, per_tier))


def build_scenario(config: ResolvedConfig, station_tiers: Sequence[str]) -> AvailabilityModel:
    """Build the scenario named by ``availability.scenario``.

    Args:
        config: Resolved run config.
        station_tiers: Tier name per station, in the run's station order.

    Returns:
        The scenario's model, ready to draw.

    Raises:
        ScenarioError: when the scenario lacks a setting it needs (see :func:`S4`).
    """
    factory = SCENARIOS[config.availability.scenario].resolve()
    return factory(config, station_tiers)
