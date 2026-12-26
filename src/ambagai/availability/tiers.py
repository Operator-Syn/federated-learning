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
    """Per station: records, records with allocation exactly 0, and the share."""
    grouped = window.groupby("station_id")
    out = pd.DataFrame(
        {
            "records": grouped.size(),
            "zero_allocation_records": grouped["is_zero_allocation"].sum().astype("int64"),
        }
    )
    out["zero_share"] = out["zero_allocation_records"] / out["records"]
    return out.reset_index()


def assign_tiers_by_records(shares: pd.DataFrame, sizes: Sequence[int]) -> pd.DataFrame:
    """Add ``rank`` (1 = lowest share) and ``tier``; ties break by station_id."""
    if len(sizes) != len(TIER_NAMES) or sum(sizes) != len(shares):
        raise ValueError(f"tier sizes {list(sizes)} do not cover {len(shares)} stations")
    ordered = shares.sort_values(["zero_share", "station_id"]).reset_index(drop=True)
    ordered["rank"] = range(1, len(ordered) + 1)
    labels: list[str] = []
    for name, size in zip(TIER_NAMES, sizes, strict=True):
        labels.extend([name] * size)
    ordered["tier"] = labels
    return ordered


def tier_summary(tiers: pd.DataFrame) -> pd.DataFrame:
    """Per tier: stations, share range and pooled supplied share (1 - pooled zero share)."""
    rows = []
    for name in TIER_NAMES:
        part = tiers[tiers["tier"] == name]
        pooled_zero = part["zero_allocation_records"].sum() / part["records"].sum()
        rows.append(
            {
                "tier": name,
                "stations": len(part),
                "zero_share_min": part["zero_share"].min(),
                "zero_share_max": part["zero_share"].max(),
                "pooled_supplied_share": 1 - pooled_zero,
            }
        )
    return pd.DataFrame(rows)
