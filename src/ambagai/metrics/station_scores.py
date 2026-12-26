"""Summaries of the stations' own test scores (Ch3 3.5.2).

A station is scored on the demand levels that occur in its own test months, and one that lacks a
level is flagged. Such a score is not comparable with one over all three levels: a station without
below-usual months, the level that is hardest to find, is spared the recall that pulls the others
down. When many low-tier stations are flagged, the low tier can therefore score higher although
nothing is better there. So two things stand beside the tier means of Ch3: how many stations of
each tier are flagged, and the recall of each level over all test months of the tier.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence

import numpy as np
from numpy.typing import NDArray

from ambagai.availability.tiers import TIER_NAMES


def lowest_stations(scores: Sequence[float | None], share: float) -> list[int]:
    """List the stations with the lowest scores, the worst first.

    The number of stations is rounded up (``ASSUMPTION``): 10% of 47 is 4.7, so 5 stations. Stations
    without a score are not counted, and there is always at least one.

    Args:
        scores: one score per station; None for a station without test rows.
        share: ``metrics.lowest_station_share``, 0.10 in Ch3.

    Returns:
        Their positions; the lower position first when two scores are equal. Empty only when no
        station has a score.
    """
    scored = sorted((score, station) for station, score in enumerate(scores) if score is not None)
    # A product such as 0.1 x 30 can come out a hair above 3, which must not round up to 4.
    wanted = max(1, math.ceil(share * len(scored) - 1e-9))
    return [station for _, station in scored[:wanted]]


def lowest_mean(scores: Sequence[float | None], share: float) -> float | None:
    """Average the scores of the lowest-performing stations.

    Args:
        scores: one score per station; None for a station without test rows.
        share: ``metrics.lowest_station_share``.

    Returns:
        The mean, or None when no station has a score.
    """
    lowest = [scores[station] for station in lowest_stations(scores, share)]
    return float(np.mean([score for score in lowest if score is not None])) if lowest else None


def flagged_by_tier(flagged: Collection[int], tiers: Sequence[str]) -> dict[str, int]:
    """Count the flagged stations of each tier.

    Args:
        flagged: the stations that lack a demand level in their test months.
        tiers: the tier of every station.

    Returns:
        ``high``, ``medium`` and ``low``.
    """
    of_flagged = [tiers[station] for station in flagged]
    return {tier: of_flagged.count(tier) for tier in TIER_NAMES}


def recall_by_tier(
    station_confusion: NDArray[np.int64], tiers: Sequence[str]
) -> dict[str, list[float | None]]:
    """Return the recall of each level over all test months of a tier.

    The counts of the tier's stations are added up first, so every month counts the same and no
    station is left out for lacking a level. With two stations that found 1 of 2 and 5 of 8 surge
    months, the tier found (1 + 5) of (2 + 8), a recall of 6 / 10 = 0.60.

    Args:
        station_confusion: one confusion matrix per station, shape (stations, 3, 3).
        tiers: the tier of every station.

    Returns:
        For each tier three recalls in level order; None for a level that no month of the tier has.
    """
    names = np.asarray(tiers)
    recalls: dict[str, list[float | None]] = {}
    for tier in TIER_NAMES:
        counts = station_confusion[names == tier].sum(axis=0)
        found, months = np.diag(counts), counts.sum(axis=1)
        recalls[tier] = [int(f) / int(n) if n else None for f, n in zip(found, months, strict=True)]
    return recalls
