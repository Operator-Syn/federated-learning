"""The figure of validation check 2: observed against assigned, and how much of each limit is used.

The left panel shows that the shares follow the assigned chances, but no gap of 0.01 is visible on a
scale from 0 to 1. The right panel therefore shows each station's gap as a part of its own limit, so
every scenario is accepted between -1 and 1.
"""

from __future__ import annotations

from importlib import resources
from io import BytesIO

import numpy as np
import pandas as pd
from matplotlib import style
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ambagai.availability.tiers import TIER_NAMES

# Colour and marker per tier, so that they stay apart in print and for colour-blind readers.
_TIER_LOOKS = {"high": ("#257de0", "o"), "medium": ("#f47230", "s"), "low": ("#00b894", "^")}
_INK, _QUIET = "#333333", "#999999"
# How wide the stations of a scenario are spread out around its place on the axis.
_SPREAD = 0.62


def _plain_axes(axes: Axes) -> None:
    """Leave out what holds no data: the frame's upper and right side, and bold grid lines."""
    axes.spines[["top", "right"]].set_visible(False)
    axes.grid(color="#e6e6e6", linewidth=0.6)
    axes.set_axisbelow(True)


def _draw_shares(axes: Axes, stations: pd.DataFrame) -> None:
    """Plot every station of every scenario: assigned chance across, observed share up."""
    axes.plot([0, 1], [0, 1], color=_QUIET, linewidth=1)
    for tier in TIER_NAMES:
        part = stations[stations["tier"] == tier]
        colour, marker = _TIER_LOOKS[tier]
        axes.scatter(
            part["assigned"], part["observed"], s=26, color=colour, marker=marker,
            edgecolor="white", linewidth=0.5, label=f"{tier} tier",
        )  # fmt: skip
    axes.set(xlabel="Assigned chance", ylabel="Observed share of rounds online")
    axes.set(xlim=(0, 1.03), ylim=(0, 1.03), aspect="equal")
    axes.set_title("On the line, a share equals its chance", loc="left", fontsize=10)
    axes.legend(frameon=False, loc="upper left", fontsize=8)


def _used_share_of_limit(stations: pd.DataFrame) -> pd.Series:
    """Return each gap divided by its limit; 0 where the limit is 0 and nothing may be off."""
    return (stations["gap"] / stations["limit"].where(stations["limit"] > 0)).fillna(0.0)


def _draw_limits(axes: Axes, stations: pd.DataFrame) -> None:
    """Plot how much of its limit every station uses, one column of points per scenario."""
    scenarios = list(dict.fromkeys(stations["scenario"]))
    column = stations["scenario"].map(scenarios.index)
    place = column + _SPREAD * (stations["station"] / stations["station"].max() - 0.5)
    used = _used_share_of_limit(stations)
    for tier in TIER_NAMES:
        chosen = stations["tier"] == tier
        colour, marker = _TIER_LOOKS[tier]
        axes.scatter(
            place[chosen], used[chosen], s=16, color=colour, marker=marker,
            edgecolor="white", linewidth=0.3,
        )  # fmt: skip
    for limit in (-1, 1):
        axes.axhline(limit, color=_INK, linewidth=1)
    axes.text(len(scenarios) - 0.5, 1.03, "limit", ha="right", va="bottom", fontsize=8, color=_INK)
    axes.set_xticks(np.arange(len(scenarios)), scenarios)
    reach = max(1.25, 1.1 * float(used.abs().max()))
    axes.set(ylim=(-reach, reach), ylabel="Gap as a part of the station's limit")
    axes.set_title("Between the two lines a station is accepted", loc="left", fontsize=10)


def draw_figure(stations: pd.DataFrame) -> bytes:
    """Draw the figure.

    Args:
        stations: the station rows of every condition, with ``scenario``.

    Returns:
        A PNG. The same rows give the same bytes with the same library versions.
    """
    with style.context(str(resources.files("ambagai.reporting") / "style.mplstyle")):
        # Made without pyplot, so no window system is ever looked for.
        figure = Figure(figsize=(11, 4.6), layout="constrained")
        left, right = figure.subplots(1, 2, width_ratios=[1, 1.5])
        _plain_axes(left)
        _plain_axes(right)
        _draw_shares(left, stations)
        _draw_limits(right, stations)
        buffer = BytesIO()
        figure.savefig(buffer, format="png", dpi=200, metadata={"Software": None})
    return buffer.getvalue()
