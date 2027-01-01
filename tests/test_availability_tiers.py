"""Station tiers: record-based, random, and beside Chapter 3 (T-AV-01, T-AV-02).

All stations and shares here are made up.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd
import pytest

from ambagai.availability.tiers import (
    TIER_NAMES,
    assign_tiers,
    assign_tiers_by_records,
    compare_with_chapter3,
    tier_summary,
    zero_allocation_shares,
)
from ambagai.config.schema import TiersConfig
from ambagai.engine.seeds import derive_streams

SIZES = [16, 15, 16]


def made_up_shares(n: int = 47) -> pd.DataFrame:
    """``n`` stations of 100 records; station i has i zero-allocation records, so share i / 100."""
    counts = range(1, n + 1)
    return pd.DataFrame(
        {
            "station_id": [f"S{i:02d}" for i in counts],
            "records": 100,
            "zero_allocation_records": counts,
            "zero_share": [i / 100 for i in counts],
        }
    )


def tiers_with(assignment: str, seed: int, shares: pd.DataFrame | None = None) -> pd.Series:
    """Tier per station id under one assignment and seed."""
    config = TiersConfig(assignment=assignment)  # type: ignore[arg-type]
    table = made_up_shares() if shares is None else shares
    assigned = assign_tiers(table, config, derive_streams(seed).availability)
    return assigned.set_index("station_id")["tier"].sort_index()


def test_zero_share_counts_only_allocations_of_exactly_zero() -> None:
    """Station A has 1 zero among 4 records: 1 / 4 = 0.25. Station B has none: 0 / 2 = 0."""
    window = pd.DataFrame(
        {
            "station_id": ["A", "A", "A", "A", "B", "B"],
            "is_zero_allocation": [True, False, False, False, False, False],
        }
    )
    shares = zero_allocation_shares(window).set_index("station_id")["zero_share"]
    assert shares.to_dict() == {"A": 0.25, "B": 0.0}


def test_records_put_the_lowest_shares_in_the_high_tier() -> None:
    """The 16 lowest shares are high, the next 15 medium and the last 16 low."""
    tiers = tiers_with("records", seed=0, shares=made_up_shares().sample(frac=1, random_state=1))
    assert tiers.tolist() == ["high"] * 16 + ["medium"] * 15 + ["low"] * 16


def test_records_draw_nothing_from_the_stream() -> None:
    """The record-based tiers are the same under every seed and leave the stream at its start."""
    stream = derive_streams(0).availability
    assign_tiers(made_up_shares(), TiersConfig(), stream)
    assert stream.random() == derive_streams(0).availability.random()
    assert tiers_with("records", 0).equals(tiers_with("records", 1))


def test_random_keeps_the_sizes_and_is_redrawn_per_seed() -> None:
    """Ten seeds give ten different assignments, each with 16 high, 15 medium and 16 low."""
    drawn = [tiers_with("random", seed) for seed in range(10)]
    for tiers in drawn:
        assert [int((tiers == name).sum()) for name in TIER_NAMES] == SIZES
    assert len({tuple(tiers) for tiers in drawn}) == 10


def test_random_is_fixed_within_a_seed_whatever_the_row_order() -> None:
    """The same seed gives the same tiers, also when the rows arrive in another order."""
    shuffled = made_up_shares().sample(frac=1, random_state=3)
    assert tiers_with("random", 4).equals(tiers_with("random", 4, shuffled))


def test_random_ignores_the_records() -> None:
    """Over 400 seeds the best-supplied station lands in the high tier about 16 / 47 of the time.

    16 / 47 = 0.340, and the standard error of 400 draws is sqrt(0.34 x 0.66 / 400) = 0.024, so
    the share must lie within 4 x 0.024 = 0.095 of it.
    """
    high = sum(tiers_with("random", seed)["S01"] == "high" for seed in range(400))
    assert abs(high / 400 - 16 / 47) < 0.095


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda t: t.drop(columns="zero_share"), "lack the column.*zero_share"),
        (lambda t: pd.concat([t.iloc[:46], t.iloc[[0]]]), "more than once.*S01"),
        (lambda t: t.assign(zero_share=t["zero_share"].where(t["station_id"] != "S05")), "S05"),
        (lambda t: t.iloc[:40], "do not cover 40 stations"),
    ],
)
@pytest.mark.parametrize("assignment", ["records", "random"])
def test_incomplete_shares_are_explained(
    assignment: str, damage: Callable[[pd.DataFrame], pd.DataFrame], message: str
) -> None:
    """A missing column, a repeated station, a blank share or a missing station stops the draw."""
    with pytest.raises(ValueError, match=message):
        tiers_with(assignment, 0, damage(made_up_shares()))


def chapter3_like_shares() -> pd.DataFrame:
    """47 made-up stations of 1,000 records that have the tier figures Chapter 3 states.

    Each tier gets its lowest and highest share from Ch3 3.3.4, and the stations between share
    what is left so that the tier's pooled zero share is 1 - 0.878, 1 - 0.791 or 1 - 0.469.
    High tier: 16 x 1,000 x 0.122 = 1,952 zeros; less 64 and 180 leaves 1,708 for 14 stations.
    """
    zeros: list[int] = []
    for lowest, highest, n, supplied in (
        (64, 180, 16, 0.878),
        (182, 254, 15, 0.791),
        (277, 916, 16, 0.469),
    ):
        left = round(n * 1000 * (1 - supplied)) - lowest - highest
        base, extra = divmod(left, n - 2)
        zeros += [lowest, *[base + (i < extra) for i in range(n - 2)], highest]
    table = pd.DataFrame({"zero_allocation_records": zeros, "records": 1000})
    table["station_id"] = [f"S{i:02d}" for i in range(len(table))]
    table["zero_share"] = table["zero_allocation_records"] / table["records"]
    return table


def test_comparison_agrees_when_the_records_match_chapter3() -> None:
    """Sizes, ranges and pooled shares equal to Chapter 3 give six comparisons that all agree."""
    summary = tier_summary(assign_tiers_by_records(chapter3_like_shares(), SIZES))
    rows = compare_with_chapter3(summary)
    assert len(rows) == 6
    assert [row.name for row in rows if row.expected != row.found] == []


def test_comparison_names_the_tier_that_differs() -> None:
    """Ten more zero-allocation records at the last station change the low tier's range only.

    The highest share goes from 91.6 to 92.6 percent. The pooled share moves by
    10 / 16,000 = 0.000625, from 0.469 to 0.468, so both low-tier rows differ.
    """
    shares = chapter3_like_shares()
    shares["zero_allocation_records"] += 10 * (shares.index == 46)
    shares["zero_share"] = shares["zero_allocation_records"] / shares["records"]
    rows = compare_with_chapter3(tier_summary(assign_tiers_by_records(shares, SIZES)))
    assert [row.name for row in rows if row.expected != row.found] == [
        "low tier stations and range (%)",
        "low tier pooled supplied share",
    ]
