"""Turn the measurements of validation check 2 into pass rules, each with its worst case.

The limits themselves are applied in :mod:`ambagai.experiments.check2.measure`. A rule here says
whether everything was inside, and names what came closest to its limit.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from ambagai.experiments.check2.measure import Measured
from ambagai.experiments.check2.wrong import Rejection
from ambagai.experiments.validation import Rule


def _stacked(measured: Sequence[Measured], table: str) -> pd.DataFrame:
    """Stack one table of every condition, with the condition's label in ``scenario``.

    Args:
        measured: the conditions, at least one.
        table: ``stations`` or ``tiers``.

    Returns:
        The rows of all conditions.
    """
    parts = [getattr(one, table).assign(scenario=one.label) for one in measured]
    return pd.concat(parts, ignore_index=True)


def _worst(gaps: pd.Series, labels: pd.Series) -> str:
    """Name the largest gap and where it is.

    Args:
        gaps: signed gaps, at least one.
        labels: what each gap belongs to.

    Returns:
        For example ``largest gap +0.0123 (S4@0.5, station 12)``.
    """
    at = gaps.abs().to_numpy().argmax()
    return f"largest gap {gaps.iloc[at]:+.4f} ({labels.iloc[at]})"


def station_rule(measured: Sequence[Measured], limit: float) -> Rule:
    """Judge every station of every condition.

    Args:
        measured: the conditions.
        limit: ``validation.check2_station_limit``, for the text.

    Returns:
        The rule.
    """
    stations = _stacked(measured, "stations")
    used = (stations["gap"].abs() / stations["limit"].where(stations["limit"] > 0)).fillna(0)
    at = int(used.to_numpy().argmax())
    closest = stations.iloc[at]
    return Rule(
        name="Each station's observed share is close to its assigned chance",
        limit=f"{limit:g} standard errors",
        found=f"{int(stations['inside'].sum())} of {len(stations)} inside; the furthest uses "
        f"{100 * used.iloc[at]:.0f}% of its limit ({closest['scenario']}, station "
        f"{closest['station']})",
        passed=bool(stations["inside"].all()),
    )


def tier_rule(measured: Sequence[Measured], limit: float) -> Rule:
    """Judge the average of every tier in every condition.

    Args:
        measured: the conditions.
        limit: ``validation.check2_tier_limit``, for the text.

    Returns:
        The rule.
    """
    tiers = _stacked(measured, "tiers")
    where = tiers["scenario"] + ", " + tiers["tier"] + " tier"
    return Rule(
        name="Each tier's average share is close to its assigned chance",
        limit=f"{limit:g}",
        found=_worst(tiers["gap"], where),
        passed=bool(tiers["inside"].all()),
    )


def outage_rule(measured: Sequence[Measured], tolerance: float) -> Rule:
    """Judge the mean outage of every tier that can have one.

    Args:
        measured: the conditions.
        tolerance: ``validation.check2_outage_tolerance``, for the text.

    Returns:
        The rule.
    """
    tiers = _stacked(measured, "tiers")
    judged = tiers[tiers["expected_outage"].notna()]
    off_by = 100 * (judged["mean_outage"] / judged["expected_outage"] - 1)
    at = int(off_by.abs().fillna(np.inf).to_numpy().argmax()) if len(judged) else None
    where = (
        "no tier has outages"
        if at is None
        else (
            f"furthest {off_by.iloc[at]:+.1f}% ({judged['scenario'].iloc[at]}, "
            f"{judged['tier'].iloc[at]} tier)"
        )
    )
    return Rule(
        name="Each tier's outages last as long as Eq 3.5 says",
        limit=f"{100 * tolerance:g}% of L",
        found=where,
        passed=bool(tiers["outage_inside"].all()),
    )


def spread_rule(measured: Sequence[Measured], tolerance: float) -> Rule:
    """Judge whether stations go offline on their own and not together.

    Args:
        measured: the conditions.
        tolerance: ``validation.check2_spread_tolerance``, for the text.

    Returns:
        The rule.
    """
    judged = [one for one in measured if one.spread.expected > 0]
    off_by = [100 * (one.spread.observed / one.spread.expected - 1) for one in judged]
    at = int(np.abs(off_by).argmax()) if judged else None
    return Rule(
        name="The number of stations online spreads as if no station depends on another",
        limit=f"{100 * tolerance:g}% of the spread",
        found="no station is ever offline"
        if at is None
        else f"furthest {off_by[at]:+.1f}% ({judged[at].label})",
        passed=all(one.spread.inside for one in measured),
    )


def chance_rule(same: Mapping[str, bool]) -> Rule:
    """Judge whether the simulator was given the chances of Table 3.2.

    Args:
        same: per condition, whether every station's chance is the one in the table.

    Returns:
        The rule.
    """
    wrong = [label for label, equal in same.items() if not equal]
    return Rule(
        name="The simulator assigns the chances of Table 3.2",
        limit="exactly",
        found=f"different in {', '.join(wrong)}" if wrong else f"equal in all {len(same)}",
        passed=not wrong,
    )


def wrong_rule(rejections: Sequence[Rejection]) -> Rule:
    """Judge whether every wrong generator was caught.

    Args:
        rejections: how each was judged.

    Returns:
        The rule.
    """
    missed = [f"{r.generator.imitates}: {r.generator.mistake}" for r in rejections if not r.caught]
    return Rule(
        name="Generators that are wrong on purpose are rejected",
        limit="all of them",
        found=f"accepted: {'; '.join(missed)}" if missed else f"all {len(rejections)} rejected",
        passed=not missed,
    )
