"""F-5 and F-6 of Experiment 3: the sweep of S4, and what the comparison costs in time (RQ5)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from ambagai.logging.finished_run import FinishedRun
from ambagai.reporting.compared_figures import adapted_name
from ambagai.reporting.looks import ADAPTED, BASELINE, INK
from ambagai.reporting.run_groups import RunGroup
from ambagai.reporting.run_pairs import PairedGroup
from ambagai.reporting.tau_times import TauTimes
from ambagai.stats.ci import MeanInterval, mean_interval

Read = Callable[[FinishedRun], float | None]

_WIDTH = 7.2  # inches, as the other figures
# What each approach looks like besides its colour, so that the two stay apart in print.
_LOOKS: dict[str, dict[str, Any]] = {
    "baseline": {"color": BASELINE, "marker": "s", "linestyle": (0, (4, 2))},
    "adapted": {"color": ADAPTED, "marker": "o", "linestyle": "-"},
}
_TARGET: dict[str, Any] = {"color": INK, "linewidth": 0.8, "linestyle": (0, (1, 2))}
# The measures that S4 is about: Ch3 varies how often the low tier is online.
_SWEPT: dict[str, Callable[[Mapping[str, Any]], float]] = {
    "Lowest participation rate u": lambda run: run["min_u"],
    "Mean u of the low tier": lambda run: run["tier_mean_u"]["low"],
    "Test balanced accuracy": lambda run: run["overall_test_ba"],
    "Station balanced accuracy, low tier": lambda run: run["tier_mean_ba"]["low"],
}


def _mean(group: RunGroup, read: Read, method: str) -> MeanInterval | None:
    """Average a value over the runs that have one, or return None when none has."""
    values = [value for run in group.runs if (value := read(run)) is not None]
    return mean_interval(values, method) if values else None


def _draw_means(
    axes: Axes, places: Sequence[float], means: Sequence[MeanInterval | None], look: dict[str, Any]
) -> None:
    """Draw means with their intervals as upright lines. A place without a mean stays empty.

    Args:
        axes: the panel.
        places: where each mean stands on the horizontal axis.
        means: the means.
        look: the colour, the marker and the line of the approach.
    """
    kept = [(place, mean) for place, mean in zip(places, means, strict=True) if mean is not None]
    axes.errorbar(
        [place for place, _ in kept],
        [mean.mean for _, mean in kept],
        yerr=[
            [mean.mean - low if (low := mean.low) is not None else 0.0 for _, mean in kept],
            [high - mean.mean if (high := mean.high) is not None else 0.0 for _, mean in kept],
        ],
        markersize=4.5,
        linewidth=1.3,
        elinewidth=1.0,
        capsize=2.0,
        **look,
    )


def _draw_both(
    axes: Axes,
    places: Sequence[float],
    pairs: Sequence[PairedGroup],
    read: Read,
    method: str,
    apart: float,
    joined: bool,
) -> None:
    """Draw one measure of both approaches.

    Args:
        axes: the panel.
        places: where each scenario stands.
        pairs: the scenarios.
        read: takes the measure from a run.
        method: ``stats.ci``.
        apart: how far the two approaches stand from a place, so that intervals do not cover.
        joined: whether a line joins the means. Only levels of one thing are joined.
    """
    sides = {
        "baseline": ([pair.baseline for pair in pairs], -apart),
        "adapted": ([pair.adapted for pair in pairs], apart),
    }
    for side, (groups, shift) in sides.items():
        look = _LOOKS[side] | ({} if joined else {"linestyle": "none"})
        means = [_mean(group, read, method) for group in groups]
        _draw_means(axes, [place + shift for place in places], means, look)


def _add_legend(figure: Figure, pairs: Sequence[PairedGroup], *more: Line2D) -> None:
    """Name the two approaches and what else is drawn, below the panels."""
    names = {"baseline": "Baseline", "adapted": adapted_name(pairs)}
    handles = [
        Line2D([], [], markersize=4.5, label=f"{name}, mean with 95% interval", **_LOOKS[side])
        for side, name in names.items()
    ]
    handles.extend(more)
    figure.legend(handles=handles, loc="outside lower center", ncols=len(handles))


# ---------------------------------------------------------------------------------------------- F-5
def sweep_level(scenario: str) -> float | None:
    """Return how often the low tier is online in a level of S4, or None for another scenario."""
    _, at, level = scenario.partition("@")
    return float(level) if at else None


def draw_sweep(pairs: Sequence[PairedGroup], target: float, method: str) -> Figure | None:
    """Draw F-5: four measures against how often the low tier is online.

    Args:
        pairs: both approaches in each scenario.
        target: the participation target, 0.10 in Ch3.
        method: ``stats.ci``.

    Returns:
        The figure; None when the runs have no level of S4.
    """
    found = [(sweep_level(pair.scenario), pair) for pair in pairs]
    levels = sorted(
        ((level, pair) for level, pair in found if level is not None), key=lambda one: one[0]
    )
    if not levels:
        return None
    places, swept = [level for level, _ in levels], [pair for _, pair in levels]
    figure = Figure(figsize=(_WIDTH, 4.9), layout="constrained")
    grid = figure.subplots(2, 2, sharex=True).flatten()
    for axes, (title, read) in zip(grid, _SWEPT.items(), strict=True):
        _draw_both(axes, places, swept, lambda run, r=read: r(run.summary), method, 0.006, True)
        axes.set_title(title)
        axes.set_xticks(places)
    for axes in grid[:2]:
        axes.axhline(target, **_TARGET)
    # A label of the whole figure would lie on the legend, so each lower panel has its own.
    for axes in grid[2:]:
        axes.set_xlabel("Chance of a low-tier station to be online")
    _add_legend(figure, swept, Line2D([], [], label=f"target {target:.2f}", **_TARGET))
    return figure


# ---------------------------------------------------------------------------------------------- F-6
def _write_shares(axes: Axes, pairs: Sequence[PairedGroup], tau: TauTimes) -> None:
    """Write below each scenario how many runs reached tau, when some did not.

    The mean is over the runs that did, so without this an approach that rarely gets there could
    look fast.
    """
    names = [pair.scenario for pair in pairs]
    reached = [
        [sum(tau.of(run).reached for run in side.runs) for side in (pair.baseline, pair.adapted)]
        for pair in pairs
    ]
    totals = [len(pair.baseline.runs) for pair in pairs]
    title = "Time to tau, simulated"
    if any(both != [total, total] for both, total in zip(reached, totals, strict=True)):
        names = [
            f"{name}\n{first} | {second} of {total}"
            for name, (first, second), total in zip(names, reached, totals, strict=True)
        ]
        title += f"; below each scenario the runs that reached it, Baseline | {adapted_name(pairs)}"
    axes.set_title(title)
    axes.set_xticks(range(len(pairs)), names)


def _round_duration(run: FinishedRun) -> float:
    """Return how long a run's rounds lasted on average."""
    return run.summary["mean_round_duration"]


def _draw_no_tau(axes: Axes) -> None:
    """Say in the panel why it is empty."""
    axes.set_axis_off()
    axes.text(
        0.5,
        0.5,
        "Left open: there is no results/tau.json\nfor these runs yet (Experiment 1)",
        transform=axes.transAxes,
        ha="center",
        va="center",
    )


def draw_times(pairs: Sequence[PairedGroup], tau: TauTimes, method: str) -> Figure:
    """Draw F-6: the time to tau and the round duration in every scenario.

    Args:
        pairs: both approaches in each scenario.
        tau: when each run reached tau.
        method: ``stats.ci``.

    Returns:
        The figure. Without tau its first panel says so.
    """
    figure = Figure(figsize=(_WIDTH, 4.9), layout="constrained")
    to_tau, duration = figure.subplots(2, 1)
    places = range(len(pairs))
    if tau.tau is None:
        to_tau.set_title("Time to tau, simulated")
        _draw_no_tau(to_tau)
    else:
        _draw_both(to_tau, places, pairs, lambda run: tau.of(run).time, method, 0.1, False)
        _write_shares(to_tau, pairs, tau)
        to_tau.set_ylim(bottom=0)
    duration.set_title("Round duration, simulated")
    _draw_both(duration, places, pairs, _round_duration, method, 0.1, False)
    duration.set_xticks(places, [pair.scenario for pair in pairs])
    duration.set_ylim(bottom=0)
    for axes in (to_tau, duration):
        axes.grid(visible=False, axis="x")
        # In full, because a power of ten above the axis is easily overlooked.
        axes.yaxis.set_major_formatter("{x:,.0f}")
    _add_legend(figure, pairs)
    return figure
