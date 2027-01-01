"""F-1, F-2 and F-3 of Experiment 3: both approaches in one panel per scenario.

They show what the three figures of Experiment 1 show. The baseline is grey everywhere. The adapted
mechanism is purple, or has the colours of the tiers where a figure is about tiers.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ambagai.reporting.curve_figure import draw_curve, mean_curve
from ambagai.reporting.figures import scenario_panels
from ambagai.reporting.looks import ADAPTED, BASELINE, INK, TIER_LOOKS, approach_name
from ambagai.reporting.run_groups import RunGroup
from ambagai.reporting.run_pairs import PairedGroup
from ambagai.reporting.station_means import common_tiers, station_means

_DASHED = (0, (4, 2))
# How far the two approaches stand from a tier's place on the axis, and how wide each spreads.
_APART, _SPREAD = 0.2, 0.28


def adapted_name(pairs: Sequence[PairedGroup]) -> str:
    """Return the adapted mechanism's name for a legend."""
    return approach_name(pairs[0].adapted.runs[0].config.selection.mechanism)


def _add_legend(figure: Figure, handles: Sequence[Artist], columns: int) -> None:
    """Say what the marks are, below the panels."""
    figure.legend(handles=[*handles], loc="outside lower center", ncols=columns)


# ---------------------------------------------------------------------------------------------- F-1
def draw_both_curves(pairs: Sequence[PairedGroup], method: str) -> Figure:
    """Draw F-1: the validation score round by round.

    Args:
        pairs: both approaches in each scenario.
        method: ``stats.ci``.

    Returns:
        The figure.
    """
    figure, panels = scenario_panels(
        [pair.scenario for pair in pairs], "Round", "Validation balanced accuracy"
    )
    for axes, pair in zip(panels, pairs, strict=True):
        draw_curve(axes, mean_curve(pair.baseline.runs, method), BASELINE)
        draw_curve(axes, mean_curve(pair.adapted.runs, method), ADAPTED)
    # The interval of a few seeds can leave the scale of a balanced accuracy. The panels share it.
    low, high = panels[0].get_ylim()
    panels[0].set_ylim(max(low, 0.0), min(high, 1.0))
    looks = {"Baseline": BASELINE, adapted_name(pairs): ADAPTED}
    handles = [
        Line2D([], [], color=colour, label=f"{name}, mean with 95% interval")
        for name, colour in looks.items()
    ]
    _add_legend(figure, handles, columns=2)
    return figure


# ---------------------------------------------------------------------------------------------- F-2
def _draw_rates(axes: Axes, pair: PairedGroup, target: float) -> None:
    """Draw the mechanism's stations as bars and the baseline's as a line, each from high to low.

    Args:
        axes: the panel.
        pair: both approaches in one scenario.
        target: the participation target.
    """
    rates, tiers = station_means(pair.adapted.runs, "u"), common_tiers(pair.adapted.runs)
    # Equal rates stay in station order, so the figure does not depend on the sort.
    order = np.argsort(-rates, kind="stable")
    places = np.arange(1, len(rates) + 1)
    colours = [TIER_LOOKS[tiers[station]].colour for station in order]
    axes.bar(places, rates[order], width=0.8, color=colours)
    baseline = np.sort(station_means(pair.baseline.runs, "u"))[::-1]
    axes.step(places, baseline, where="mid", color=BASELINE, linewidth=1.3)
    axes.axhline(target, color=INK, linewidth=0.9, linestyle=_DASHED)
    axes.grid(visible=False, axis="x")


def draw_both_rates(pairs: Sequence[PairedGroup], target: float) -> Figure:
    """Draw F-2: how often each station took part. Stations are shown by rank and tier only.

    Args:
        pairs: both approaches in each scenario.
        target: the participation target, 0.10 in Ch3.

    Returns:
        The figure.
    """
    figure, panels = scenario_panels(
        [pair.scenario for pair in pairs], "Stations, by rank", "Participation rate u(s)"
    )
    for axes, pair in zip(panels, pairs, strict=True):
        _draw_rates(axes, pair, target)
    bars = [
        Patch(color=look.colour, label=f"{adapted_name(pairs)}, {tier} tier")
        for tier, look in TIER_LOOKS.items()
    ]
    lines = [
        Line2D([], [], color=BASELINE, linewidth=1.3, label="Baseline, own ranking"),
        Line2D([], [], color=INK, linewidth=0.9, linestyle=_DASHED, label=f"target {target:.2f}"),
    ]
    _add_legend(figure, [*bars, *lines], columns=5)
    return figure


# ---------------------------------------------------------------------------------------------- F-3
def _draw_tier(axes: Axes, group: RunGroup, tier: str, centre: float, colour: str) -> None:
    """Draw the stations of one tier under one approach, with a short line at their mean.

    Args:
        axes: the panel.
        group: the runs of the approach.
        tier: the tier.
        centre: where on the axis.
        colour: the colour of the points.
    """
    scores, tiers = station_means(group.runs, "station_test_ba"), common_tiers(group.runs)
    # Which levels a station lacks is a fact of the data, the same in every run.
    flagged = {int(station) for station in group.runs[0].summary["station_ba_flags"]}
    # Without a test month a station has no score and no point.
    own = [s for s, name in enumerate(tiers) if name == tier and not np.isnan(scores[s])]
    # From the lowest to the highest score, so no place in the figure belongs to a certain station.
    own.sort(key=lambda s: scores[s])
    places = centre + _SPREAD * (np.linspace(-0.5, 0.5, len(own)) if len(own) > 1 else np.zeros(1))
    axes.scatter(
        places[: len(own)],
        scores[own],
        s=7,
        marker=TIER_LOOKS[tier].marker,
        linewidth=0.7,
        edgecolor=colour,
        facecolor=["none" if station in flagged else colour for station in own],
    )
    if own:
        axes.hlines(
            float(np.mean(scores[own])), centre - 0.17, centre + 0.17, color=INK, linewidth=1.2
        )


def _key_point(label: str, colour: str, marker: str = "o") -> Line2D:
    """Return a single point for the legend.

    Args:
        label: what the point stands for.
        colour: its colour.
        marker: its shape.
    """
    return Line2D([], [], linestyle="none", markersize=4, marker=marker, color=colour, label=label)


def draw_both_station_scores(pairs: Sequence[PairedGroup]) -> Figure:
    """Draw F-3: the test score of every station, by tier. A point is a mean over the seeds.

    Args:
        pairs: both approaches in each scenario.

    Returns:
        The figure.
    """
    figure, panels = scenario_panels(
        [pair.scenario for pair in pairs], ylabel="Station balanced accuracy, test months"
    )
    for axes, pair in zip(panels, pairs, strict=True):
        for place, (tier, look) in enumerate(TIER_LOOKS.items()):
            _draw_tier(axes, pair.baseline, tier, place - _APART, BASELINE)
            _draw_tier(axes, pair.adapted, tier, place + _APART, look.colour)
        axes.set_xticks(range(len(TIER_LOOKS)), list(TIER_LOOKS))
        axes.set_xlim(-0.5, len(TIER_LOOKS) - 0.5)
        axes.grid(visible=False, axis="x")
    hollow = _key_point("hollow: lacks a level", INK)
    hollow.set_markerfacecolor("none")
    handles = [
        _key_point("Baseline, left", BASELINE),
        *(
            _key_point(f"{adapted_name(pairs)}, {tier} tier", look.colour, look.marker)
            for tier, look in TIER_LOOKS.items()
        ),
        hollow,
        Line2D([], [], color=INK, linewidth=1.2, label="mean of the tier"),
    ]
    _add_legend(figure, handles, columns=3)
    return figure
