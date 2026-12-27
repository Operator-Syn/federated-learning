"""Measure an availability matrix beside what was assigned, per station and per tier.

The limits of validation check 2 are applied here. In short: a station may be off by a number of
standard errors, a tier by a fixed 0.01, and a tier's mean outage by a share of L (Eq 3.5). The
reasons and the numbers behind the limits are in ``docs/plan/15-assumptions-and-open-questions.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import binom

from ambagai.availability.tiers import TIER_NAMES
from ambagai.config.schema import ValidationConfig
from ambagai.experiments.check2.assigned import Assigned

# The interval that issue #94 and plan chapter 11 name.
ORIGINAL_INTERVAL = 0.99
# Room for rounding in the last digits when a limit is 0, as for a station that is always online.
_ROUNDING = 1e-12


@dataclass(frozen=True)
class Measured:
    """One condition, measured.

    Attributes:
        label: the condition.
        rounds: rounds drawn.
        stations: one row per station (:func:`measure_stations`).
        tiers: one row per tier that has stations (:func:`measure_tiers`).
    """

    label: str
    rounds: int
    stations: pd.DataFrame
    tiers: pd.DataFrame


# ------------------------------------------------------------------------------------- the rounds
def rounds_per_independent_round(stickiness: float) -> float:
    """Return how many sticky rounds tell as much as one independent round.

        rounds = (1 + lambda) / (1 - lambda)

    With lambda = 0.9 that is 1.9 / 0.1 = 19: a station that is offline now is most likely offline
    in the next round too, so that round says little new. With lambda = 0 it is 1.

    Args:
        stickiness: lambda, from 0 up to but not including 1.

    Returns:
        The number of rounds, at least 1.
    """
    return (1 + stickiness) / (1 - stickiness)


def rounds_to_draw(independent_rounds: int, stickiness: float) -> int:
    """Return how many rounds a condition needs to be judged as strictly as the others.

    Args:
        independent_rounds: ``validation.check2_rounds``.
        stickiness: lambda.

    Returns:
        10,000 without stickiness, and 10,000 x 19 = 190,000 with lambda = 0.9.
    """
    # Rounded first, because 1.9 / 0.1 is a hair above 19 in floating point.
    return ceil(round(independent_rounds * rounds_per_independent_round(stickiness), 6))


def standard_errors(assigned: Assigned, rounds: int) -> NDArray[np.float64]:
    """Return how far a correct station's observed share is usually off.

        independent rounds = rounds / ( (1 + lambda) / (1 - lambda) )
        standard error     = sqrt( p x (1 - p) / independent rounds )

    For p = 0.469 and 10,000 independent rounds: 0.469 x 0.531 = 0.249, divided by 10,000 is
    0.0000249, and the root of that is 0.005.

    Args:
        assigned: what the condition should give.
        rounds: rounds drawn.

    Returns:
        One value per station; 0 for a station that is always or never online.
    """
    independent = rounds / rounds_per_independent_round(assigned.stickiness)
    return np.sqrt(assigned.chances * (1 - assigned.chances) / independent)


# ------------------------------------------------------------------------------------ the outages
def finished_outages(online: NDArray[np.bool_]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Count each station's outages that ended, and the rounds they lasted together.

    Offline, offline, online, offline, online, offline gives two finished outages with 2 + 1 = 3
    rounds. The last one is still running when the matrix ends, so nobody knows how long it is.

    Args:
        online: booleans of shape ``[rounds, stations]``.

    Returns:
        ``(outages, rounds)``, one value per station each.
    """
    came_back = online[1:] & ~online[:-1]
    # Offline rounds after a station's last online round belong to an outage that never ended.
    still_running = np.argmax(online[::-1], axis=0)
    offline = (~online).sum(axis=0)
    ended = came_back.sum(axis=0)
    return ended, np.where(ended > 0, offline - still_running, 0)


def expected_outage(chance: float, stickiness: float) -> float:
    """Return L, the mean number of rounds an outage should last (Eq 3.5).

        L = 1 / [ (1 - lambda) x p ]

    For p = 0.469 and lambda = 0.9 that is 1 / (0.1 x 0.469) = 21.3 rounds. Independent rounds are
    the case lambda = 0: 1 / 0.469 = 2.1 rounds.

    Args:
        chance: p.
        stickiness: lambda.

    Returns:
        L, or NaN when there is nothing to measure: a station that is always online has no outage,
        and one that is never online has none that ends.
    """
    return 1 / ((1 - stickiness) * chance) if 0 < chance < 1 else float("nan")


# --------------------------------------------------------------------------- stations and tiers
def measure_stations(
    online: NDArray[np.bool_], assigned: Assigned, limits: ValidationConfig
) -> pd.DataFrame:
    """Set every station's observed share of online rounds beside its assigned chance.

    Args:
        online: booleans of shape ``[rounds, stations]``.
        assigned: what the condition should give.
        limits: the ``validation`` section.

    Returns:
        One row per station: ``station`` (its position), ``tier``, ``assigned``, ``observed``,
        ``gap`` (observed - assigned), ``limit``, ``inside``, then the original rule with
        ``interval_low``, ``interval_high`` and ``inside_interval``, and ``outages`` and
        ``outage_rounds`` for the tiers.
    """
    rounds, n_stations = online.shape
    observed = online.mean(axis=0)
    limit = limits.check2_station_limit * standard_errors(assigned, rounds)
    low, high = binom.interval(ORIGINAL_INTERVAL, rounds, assigned.chances)
    low, high = np.asarray(low) / rounds, np.asarray(high) / rounds
    outages, outage_rounds = finished_outages(online)
    return pd.DataFrame(
        {
            "station": np.arange(n_stations),
            "tier": assigned.tiers,
            "assigned": assigned.chances,
            "observed": observed,
            "gap": observed - assigned.chances,
            "limit": limit,
            "inside": np.abs(observed - assigned.chances) <= limit + _ROUNDING,
            "interval_low": low,
            "interval_high": high,
            "inside_interval": (observed >= low - _ROUNDING) & (observed <= high + _ROUNDING),
            "outages": outages,
            "outage_rounds": outage_rounds,
        }
    )


def _tier_row(
    tier: str, part: pd.DataFrame, stickiness: float, limits: ValidationConfig
) -> dict[str, object]:
    """Pool the stations of one tier.

    Args:
        tier: the tier's name.
        part: its rows of :func:`measure_stations`.
        stickiness: lambda.
        limits: the ``validation`` section.

    Returns:
        One row of :func:`measure_tiers`.
    """
    assigned, observed = part["assigned"].mean(), part["observed"].mean()
    expected = expected_outage(part["assigned"].iloc[0], stickiness)
    outages = int(part["outages"].sum())
    mean_outage = part["outage_rounds"].sum() / outages if outages else float("nan")
    off_by = abs(mean_outage / expected - 1)
    return {
        "tier": tier,
        "stations": len(part),
        "assigned": assigned,
        "observed": observed,
        "gap": observed - assigned,
        "inside": bool(abs(observed - assigned) <= limits.check2_tier_limit + _ROUNDING),
        "outages": outages,
        "mean_outage": mean_outage,
        "expected_outage": expected,
        # Without an expected length there is nothing to judge. With one, no finished outage at all
        # gives NaN, which is never within the limit.
        "outage_inside": bool(np.isnan(expected) or off_by <= limits.check2_outage_tolerance),
    }


def measure_tiers(
    stations: pd.DataFrame, stickiness: float, limits: ValidationConfig
) -> pd.DataFrame:
    """Pool the stations per tier, and take the mean length of their finished outages.

    Outages are pooled because one station has too few of them: at the high tier about 100 in
    10,000 rounds under S3, whose mean is easily 10% off by chance.

    Args:
        stations: output of :func:`measure_stations`. The stations of a tier share one chance.
        stickiness: lambda.
        limits: the ``validation`` section.

    Returns:
        One row per tier, in the order high, medium, low: ``tier``, ``stations``, ``assigned``,
        ``observed``, ``gap``, ``inside``, ``outages``, ``mean_outage``, ``expected_outage`` and
        ``outage_inside``.
    """
    present = [name for name in TIER_NAMES if (stations["tier"] == name).any()]
    return pd.DataFrame(
        [_tier_row(t, stations[stations["tier"] == t], stickiness, limits) for t in present]
    )


def measure(
    label: str, online: NDArray[np.bool_], assigned: Assigned, limits: ValidationConfig
) -> Measured:
    """Measure one availability matrix.

    Args:
        label: the condition, for the tables.
        online: booleans of shape ``[rounds, stations]``.
        assigned: what the condition should give.
        limits: the ``validation`` section.

    Returns:
        The measurements with every limit applied.
    """
    stations = measure_stations(online, assigned, limits)
    tiers = measure_tiers(stations, assigned.stickiness, limits)
    return Measured(label, len(online), stations, tiers)


def follows_original_rule(measured: Measured) -> bool:
    """Say whether a condition meets the rule as issue #94 words it.

    Args:
        measured: the condition.

    Returns:
        True when every station is inside its own 99% interval, every tier within its limit and
        every mean outage within its limit.
    """
    return bool(
        measured.stations["inside_interval"].all()
        and measured.tiers["inside"].all()
        and measured.tiers["outage_inside"].all()
    )


def is_accepted(measured: Measured) -> bool:
    """Say whether a condition meets the rule check 2 uses.

    Args:
        measured: the condition.

    Returns:
        True when every station, every tier and every mean outage is within its limit.
    """
    return bool(
        measured.stations["inside"].all()
        and measured.tiers["inside"].all()
        and measured.tiers["outage_inside"].all()
    )
