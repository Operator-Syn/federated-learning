"""F-2: how often each station took part, from the most to the least, one panel per scenario."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ambagai.reporting.figures import scenario_panels
from ambagai.reporting.looks import INK, TIER_LOOKS
from ambagai.reporting.run_groups import RunGroup
from ambagai.reporting.station_means import common_tiers, station_means


def _draw_rates(axes: Axes, group: RunGroup, target: float) -> None:
    """Draw the bars of one scenario and the target.

    Args:
        axes: the panel.
        group: the runs of the scenario.
        target: the participation target.
    """
    rates, tiers = station_means(group.runs, "u"), common_tiers(group.runs)
    # Highest first. Equal rates stay in station order, so the figure does not depend on the sort.
    order = np.argsort(-rates, kind="stable")
    colours = [TIER_LOOKS[tiers[station]].colour for station in order]
    axes.bar(np.arange(1, len(rates) + 1), rates[order], width=0.8, color=colours)
    axes.axhline(target, color=INK, linewidth=0.9, linestyle=(0, (4, 2)))
    axes.grid(visible=False, axis="x")


def draw_participation(groups: Sequence[RunGroup], target: float) -> Figure:
    """Draw F-2. Stations are shown by rank and tier only, never by name or position.

    Args:
        groups: the runs of each scenario.
        target: the participation target, 0.10 in Ch3.

    Returns:
        The figure.
    """
    figure, panels = scenario_panels(
        [group.label for group in groups], "Stations, by rank", "Participation rate u(s)"
    )
    for axes, group in zip(panels, groups, strict=True):
        _draw_rates(axes, group, target)
    bars = [Patch(color=look.colour, label=f"{tier} tier") for tier, look in TIER_LOOKS.items()]
    line = Line2D(
        [], [], color=INK, linewidth=0.9, linestyle=(0, (4, 2)), label=f"target {target:.2f}"
    )
    figure.legend(handles=[*bars, line], loc="outside lower center", ncols=4)
    return figure
