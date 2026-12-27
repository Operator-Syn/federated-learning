"""F-3: the test scores of single stations by tier, one panel per scenario.

A station that lacks a demand level in its test months is drawn hollow. Its score averages over the
levels it has, so it does not compare with a full one, and a tier with many hollow points can look
better than it is (plan chapter 10).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from numpy.typing import NDArray

from ambagai.metrics.tier_means import tier_means
from ambagai.reporting.figures import scenario_panels
from ambagai.reporting.looks import INK, TIER_LOOKS, tier_handles
from ambagai.reporting.run_groups import RunGroup
from ambagai.reporting.station_means import common_tiers, station_means

# How wide the stations of a tier are spread out around its place on the axis.
_SPREAD = 0.56


def _places(centre: int, n: int) -> NDArray[np.float64]:
    """Put n points side by side around a tier's place, not at random, so a repeat is equal."""
    return centre + (_SPREAD * np.linspace(-0.5, 0.5, n) if n > 1 else np.zeros(n))


def _draw_tier(axes: Axes, centre: int, tier: str, scores: NDArray, lacks: NDArray) -> None:
    """Draw the stations of one tier.

    Args:
        axes: the panel.
        centre: the tier's place on the axis.
        tier: its name.
        scores: the score of each of its stations.
        lacks: whether each of them lacks a demand level.
    """
    look, places = TIER_LOOKS[tier], _places(centre, len(scores))
    for hollow in (True, False):
        chosen = lacks == hollow
        axes.scatter(
            places[chosen], scores[chosen], s=14, marker=look.marker, linewidth=0.9,
            edgecolor=look.colour, facecolor="none" if hollow else look.colour,
        )  # fmt: skip


def _draw_scores(axes: Axes, group: RunGroup) -> None:
    """Draw the three tiers of one scenario, each with a short line at its mean."""
    scores, tiers = station_means(group.runs, "station_test_ba"), common_tiers(group.runs)
    # Which levels a station lacks is a fact of the data, the same in every run.
    flagged = {int(station) for station in group.runs[0].summary["station_ba_flags"]}
    means = tier_means([None if np.isnan(score) else score for score in scores], tiers)
    for centre, tier in enumerate(TIER_LOOKS):
        # Without a test month a station has no score and no point.
        own = [s for s, name in enumerate(tiers) if name == tier and not np.isnan(scores[s])]
        # From the lowest to the highest score, so points do not cover each other and no place in
        # the figure belongs to a certain station.
        own.sort(key=lambda s: scores[s])
        _draw_tier(axes, centre, tier, scores[own], np.array([s in flagged for s in own], bool))
        mean = means[tier]
        if mean is not None:
            axes.hlines(mean, centre - 0.36, centre + 0.36, color=INK, linewidth=1.4)
    axes.set_xticks(range(len(TIER_LOOKS)), list(TIER_LOOKS))
    axes.set_xlim(-0.5, len(TIER_LOOKS) - 0.5)
    axes.grid(visible=False, axis="x")


def draw_station_scores(groups: Sequence[RunGroup]) -> Figure:
    """Draw F-3. A point is the mean of one station over the seeds.

    Args:
        groups: the runs of each scenario.

    Returns:
        The figure.
    """
    figure, panels = scenario_panels(
        [group.label for group in groups], ylabel="Station balanced accuracy, test months"
    )
    for axes, group in zip(panels, groups, strict=True):
        _draw_scores(axes, group)
    hollow = Line2D(
        [], [], linestyle="none", marker="o", markerfacecolor="none", color=INK,
        label="hollow: lacks a demand level",
    )  # fmt: skip
    mean = Line2D([], [], color=INK, linewidth=1.4, label="mean of the tier")
    figure.legend(handles=[*tier_handles(), hollow, mean], loc="outside lower center", ncols=5)
    return figure
