"""Assign stations to tiers from their zero-allocation share (plan chapter 06, "Tiers").

M1 needs the record-based assignment for the data checks and the client characterization
(Ch3 3.3.4): a station's zero-allocation share is its station-medicine-months in the window with
allocation exactly 0 divided by all its station-medicine-months in the window; stations sorted from
the lowest share take the high tier (first 16), then medium (next 15), then low (last 16).

The random assignment (``tiers.assignment: random``) draws from a seed's availability stream and
arrives with the availability module in M2.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

TIER_NAMES = ("high", "medium", "low")


def zero_allocation_shares(window: pd.DataFrame) -> pd.DataFrame:
    """Per station: records, records with allocation exactly 0, and the share.

    The share is:

        zero_share = zero_allocation_records / records

    With 729 records of which 47 have allocation 0, the share is 47 / 729 = 0.064.

    Args:
        window: the windowed records with ``station_id`` and ``is_zero_allocation``.

    Returns:
        One row per station (sorted by ``station_id``) with ``records``,
        ``zero_allocation_records`` (int64) and ``zero_share``.
    """
    grouped = window.groupby("station_id")
    out = pd.DataFrame(
        {
            "records": grouped.size(),
            "zero_allocation_records": grouped["is_zero_allocation"].sum().astype("int64"),
        }
    )
    out["zero_share"] = out["zero_allocation_records"] / out["records"]
    return out.reset_index()


def _check_sizes(sizes: Sequence[int], n_stations: int) -> None:
    """Check that the tier sizes give one size per tier and add up to the station count.

    Args:
        sizes: stations per tier, in :data:`TIER_NAMES` order (16, 15, 16 by default).
        n_stations: how many stations are being assigned.

    Raises:
        ValueError: when there are not three sizes or they do not sum to ``n_stations``.
    """
    if len(sizes) != len(TIER_NAMES) or sum(sizes) != n_stations:
        raise ValueError(f"tier sizes {list(sizes)} do not cover {n_stations} stations")


def _tier_labels(sizes: Sequence[int]) -> list[str]:
    """Spell out the tier of each rank: ``sizes[0]`` times "high", then "medium", then "low".

    Args:
        sizes: stations per tier, in :data:`TIER_NAMES` order.

    Returns:
        A list of ``sum(sizes)`` tier names, for example 16 "high", 15 "medium" and 16 "low".
    """
    labels: list[str] = []
    for name, size in zip(TIER_NAMES, sizes, strict=True):
        labels.extend([name] * size)
    return labels


def assign_tiers_by_records(shares: pd.DataFrame, sizes: Sequence[int]) -> pd.DataFrame:
    """Add ``rank`` (1 = lowest share) and ``tier``; ties break by station_id.

    Args:
        shares: output of :func:`zero_allocation_shares`.
        sizes: stations per tier, in :data:`TIER_NAMES` order (``tiers.sizes``).

    Returns:
        The shares sorted from the lowest zero share, with ``rank`` and ``tier`` added.

    Raises:
        ValueError: when ``sizes`` does not cover every station (see :func:`_check_sizes`).
    """
    _check_sizes(sizes, len(shares))
    # Lowest zero share first means best supplied first (Ch3 3.3.4); station_id makes ties stable.
    ordered = shares.sort_values(["zero_share", "station_id"]).reset_index(drop=True)
    ordered["rank"] = range(1, len(ordered) + 1)
    ordered["tier"] = _tier_labels(sizes)
    return ordered


def _tier_row(name: str, part: pd.DataFrame) -> dict[str, object]:
    """Summarise one tier: station count, share range and pooled supplied share.

    The pooled share sums records over the tier's stations before dividing, so a station with
    more records counts for more than in a plain mean of shares:

        pooled_supplied_share = 1 - sum(zero_allocation_records) / sum(records)

    With two stations of 100 records holding 10 and 30 zero-allocation records, the pooled zero
    share is (10 + 30) / (100 + 100) = 0.2, so the pooled supplied share is 1 - 0.2 = 0.8.

    Args:
        name: the tier name.
        part: the rows of :func:`assign_tiers_by_records` in that tier.

    Returns:
        One row: ``tier``, ``stations``, ``zero_share_min``, ``zero_share_max`` and
        ``pooled_supplied_share``.
    """
    pooled_zero = part["zero_allocation_records"].sum() / part["records"].sum()
    return {
        "tier": name,
        "stations": len(part),
        "zero_share_min": part["zero_share"].min(),
        "zero_share_max": part["zero_share"].max(),
        "pooled_supplied_share": 1 - pooled_zero,
    }


def tier_summary(tiers: pd.DataFrame) -> pd.DataFrame:
    """Per tier: stations, share range and pooled supplied share (1 - pooled zero share).

    Args:
        tiers: output of :func:`assign_tiers_by_records`.

    Returns:
        One row per tier in :data:`TIER_NAMES` order, columns as in :func:`_tier_row`.
    """
    return pd.DataFrame([_tier_row(name, tiers[tiers["tier"] == name]) for name in TIER_NAMES])
