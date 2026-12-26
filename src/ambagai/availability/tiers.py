"""Assign stations to availability tiers (plan chapter 06, "Tiers").

The record-based assignment (``tiers.assignment: records``, Ch3 3.3.4) serves the data checks, the
client characterization and the runs. A station's zero-allocation share is its
station-medicine-months in the window with allocation exactly 0 divided by all its
station-medicine-months in the window; stations sorted from the lowest share take the high tier
(first 16), then medium (next 15), then low (last 16).

The random assignment (``tiers.assignment: random``, Ch3 3.5.5 sensitivity run) puts the same
number of stations in each tier but picks them at random from the seed's availability stream.

:func:`compare_with_chapter3` sets the tiers beside the figures Chapter 3 states; ``ambagai data
build`` stops when one differs.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ambagai.config.schema import TiersConfig
from ambagai.data.expected import TIER_RANGES, TIER_SUPPLIED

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


def assign_tiers_at_random(
    shares: pd.DataFrame, sizes: Sequence[int], rng: np.random.Generator
) -> pd.DataFrame:
    """Add ``tier`` by shuffling the tier labels over the stations.

    With sizes 16, 15 and 16 there are 47 labels: 16 "high", 15 "medium" and 16 "low". They are
    shuffled and handed out in station_id order, so every station has the same chance of any
    label and the tier sizes stay as they are.

    Args:
        shares: output of :func:`zero_allocation_shares`; the shares do not affect the result.
        sizes: stations per tier, in :data:`TIER_NAMES` order (``tiers.sizes``).
        rng: the seed's availability stream.

    Returns:
        The shares sorted by station_id, with ``tier`` added.

    Raises:
        ValueError: when ``sizes`` does not cover every station (see :func:`_check_sizes`).
    """
    _check_sizes(sizes, len(shares))
    # A fixed station order first, so the same seed gives the same tiers however rows arrive.
    ordered = shares.sort_values("station_id").reset_index(drop=True)
    ordered["tier"] = rng.permutation(_tier_labels(sizes)).tolist()
    return ordered


# tiers.assignment -> how to assign; the record-based one has no use for the random stream
_ASSIGNMENTS: dict[
    str, Callable[[pd.DataFrame, Sequence[int], np.random.Generator], pd.DataFrame]
] = {
    "records": lambda shares, sizes, _rng: assign_tiers_by_records(shares, sizes),
    "random": assign_tiers_at_random,
}


def _check_shares(shares: pd.DataFrame) -> None:
    """Check that every station appears once and has a zero-allocation share.

    Args:
        shares: the table handed to :func:`assign_tiers`.

    Raises:
        ValueError: naming the missing column, the repeated stations or the stations without a
            share.
    """
    missing = [name for name in ("station_id", "zero_share") if name not in shares.columns]
    if missing:
        raise ValueError(f"the station shares lack the column(s) {', '.join(missing)}")
    repeated = shares.loc[shares["station_id"].duplicated(), "station_id"].tolist()
    if repeated:
        raise ValueError(f"stations listed more than once in the shares: {repeated}")
    blank = shares.loc[shares["zero_share"].isna(), "station_id"].tolist()
    if blank:
        raise ValueError(f"stations without a zero-allocation share: {blank}")


def assign_tiers(
    shares: pd.DataFrame, config: TiersConfig, rng: np.random.Generator
) -> pd.DataFrame:
    """Assign tiers the way ``tiers.assignment`` says.

    Args:
        shares: output of :func:`zero_allocation_shares`.
        config: the ``tiers`` section of the run config.
        rng: the seed's availability stream; the record-based assignment draws nothing from it.

    Returns:
        The shares with ``tier`` added, one row per station.

    Raises:
        ValueError: when the shares are incomplete or ``tiers.sizes`` does not cover them.
    """
    _check_shares(shares)
    return _ASSIGNMENTS[config.assignment](shares, config.sizes, rng)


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


@dataclass(frozen=True)
class TierComparison:
    """One tier figure beside the value Chapter 3 states.

    Attributes:
        name: what is compared.
        expected: the value in Chapter 3.
        found: the value from the records.
        source: where Chapter 3 states it.
    """

    name: str
    expected: object
    found: object
    source: str


def _percent(share: float) -> float:
    """A share as a percentage with one decimal: 0.0641 x 100 = 6.41, which rounds to 6.4."""
    return round(100 * share, 1)


def compare_with_chapter3(summary: pd.DataFrame) -> list[TierComparison]:
    """Set each tier's size, share range and pooled supplied share beside Chapter 3.

    The range is the lowest and highest station zero-allocation share in the tier, in percent
    with one decimal (Ch3 3.3.4). The pooled supplied share has three decimals (Table 3.2).

    Args:
        summary: output of :func:`tier_summary` on the record-based tiers.

    Returns:
        Two comparisons per tier; ``expected`` equals ``found`` where the records agree.
    """
    comparisons: list[TierComparison] = []
    for row in summary.to_dict("records"):
        tier = str(row["tier"])
        lowest, highest, stations = TIER_RANGES[tier]
        found_range = (
            int(row["stations"]),
            _percent(float(row["zero_share_min"])),
            _percent(float(row["zero_share_max"])),
        )
        comparisons.append(
            TierComparison(
                f"{tier} tier stations and range (%)",
                (stations, lowest, highest),
                found_range,
                "Ch3 3.3.4",
            )
        )
        comparisons.append(
            TierComparison(
                f"{tier} tier pooled supplied share",
                TIER_SUPPLIED[tier],
                round(float(row["pooled_supplied_share"]), 3),
                "Table 3.2",
            )
        )
    return comparisons
