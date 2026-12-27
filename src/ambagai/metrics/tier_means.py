"""Averages of station values per availability tier (Ch3 3.5.1 and 3.5.2)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from ambagai.availability.tiers import TIER_NAMES


def tier_means(values: Sequence[float | None], tiers: Sequence[str]) -> dict[str, float | None]:
    """Average a station value within each tier, every station counting the same.

    Args:
        values: one value per station; None where the station has none.
        tiers: the tier of every station, in the same order.

    Returns:
        ``high``, ``medium`` and ``low``; None for a tier in which no station has a value.
    """
    grouped: dict[str, list[float]] = {name: [] for name in TIER_NAMES}
    for value, tier in zip(values, tiers, strict=True):
        if value is not None:
            grouped[tier].append(float(value))
    return {tier: float(np.mean(own)) if own else None for tier, own in grouped.items()}


def tier_gap(means: Mapping[str, float | None]) -> float | None:
    """Return how far the high tier is above the low tier.

    With means 0.75 and 0.70 the gap is 0.05. It is negative when the low tier is ahead.

    Args:
        means: what :func:`tier_means` returned.

    Returns:
        High minus low, or None when one of the two has no value.
    """
    high, low = means["high"], means["low"]
    return None if high is None or low is None else high - low
