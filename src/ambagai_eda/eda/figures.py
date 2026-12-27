"""Figures for the EDA notebook, one function per figure.

Each function takes a finished table, draws it in the style of every other figure of the project and
returns the figure without showing it. The
notebook saves it with :func:`ambagai_eda.viz.figures.save_figure` and displays the saved file.
Importing that module also selects the Agg backend, so these run without a display.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from ambagai.availability.tiers import TIER_NAMES
from ambagai.reporting.figures import thesis_style
from ambagai.reporting.looks import INK, TIER_LOOKS
from ambagai_eda.viz import figures as _backend  # noqa: F401  (selects Agg before drawing)

# Colorblind-checked hues, given to names and never to ranks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
# The same as in every other figure of the project.
TIER_COLORS: dict[str, str] = {tier: look.colour for tier, look in TIER_LOOKS.items()}
FIELD_NAMES = {"allocation": "Allocation (boxes)", "registered": "Registered patients"}


def label_axis(ax: Axes, *, title: str, xlabel: str, ylabel: str) -> None:
    """Write the title and the axis labels, and keep only the horizontal lines of the grid."""
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(visible=False, axis="x")


def label_bars(ax: Axes, positions: np.ndarray, heights: np.ndarray, texts: list[str]) -> None:
    """Write one short label above each bar."""
    for x, height, text in zip(positions, heights, texts, strict=True):
        ax.annotate(
            text,
            (x, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            color=INK,
        )


def leave_headroom(ax: Axes, tallest: float, factor: float = 1.15) -> None:
    """Start the y axis at zero and leave room above the tallest mark for labels."""
    ax.set_ylim(0, tallest * factor)


@thesis_style()
def zero_share_figure(tiers: pd.DataFrame) -> Figure:
    """Rank the stations by zero-allocation share, colored by tier."""
    ordered = tiers.sort_values("zero_share")
    fig, ax = plt.subplots(figsize=(10, 4))
    colors = [TIER_COLORS[str(tier)] for tier in ordered["tier"]]
    ax.bar(ordered["station_id"], 100 * ordered["zero_share"], color=colors, width=0.75)
    ax.tick_params(axis="x", rotation=90, labelsize=7)
    label_axis(
        ax,
        title="Share of station-medicine-months with no allocation, by station",
        xlabel="Station (id)",
        ylabel="No allocation (% of records)",
    )
    ax.legend(handles=[Patch(color=TIER_COLORS[t], label=f"{t} tier") for t in TIER_NAMES])
    fig.tight_layout()
    return fig


@thesis_style()
def count_histograms(labelled: pd.DataFrame) -> Figure:
    """Distribution of the two counts above zero, on log-spaced bins."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    top = max(float(labelled[field].max()) for field in FIELD_NAMES)
    bins = np.geomspace(1, top + 1, 28)
    for ax, (field, name) in zip(axes, FIELD_NAMES.items(), strict=True):
        ax.hist(labelled.loc[labelled[field] > 0, field], bins=bins, color=BLUE, rwidth=0.92)
        ax.set_xscale("log")
        label_axis(
            ax,
            title=name,
            xlabel=f"{name}, one station-medicine-month (log scale)",
            ylabel="Records above zero",
        )
    fig.tight_layout()
    return fig


@thesis_style()
def monthly_figure(monthly: pd.DataFrame) -> Figure:
    """Boxes allocated, patients registered and medicines recorded per month, stacked panels."""
    panels = {
        "allocation": "Boxes allocated",
        "registered": "Patients registered",
        "medicines": "Medicines recorded",
    }
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    for ax, (column, name) in zip(axes, panels.items(), strict=True):
        ax.plot(
            monthly["period"], monthly[column], color=BLUE, linewidth=2, marker="o", markersize=4
        )
        leave_headroom(ax, float(monthly[column].max()))
        label_axis(ax, title=f"{name} per month, all stations", xlabel="", ylabel=name)
    axes[-1].set_xlabel("Month")
    axes[-1].tick_params(axis="x", rotation=90)
    fig.tight_layout()
    return fig


@thesis_style()
def split_share_figure(shares: pd.DataFrame) -> Figure:
    """Below-usual and surge shares per split; the rest of each split is usual."""
    series = {"below_usual_share": ("below usual", ORANGE), "surge_share": ("surge", BLUE)}
    fig, ax = plt.subplots(figsize=(7, 3.6))
    base = np.arange(len(shares), dtype="float64")
    for offset, (column, (name, color)) in zip((-0.2, 0.2), series.items(), strict=True):
        heights = 100 * shares[column].to_numpy(dtype="float64")
        ax.bar(base + offset, heights, width=0.37, color=color, label=name)
        label_bars(ax, base + offset, heights, [f"{h:.1f}%" for h in heights])
    ax.set_xticks(base, shares["split"].tolist())
    label_axis(
        ax,
        title="Below-usual and surge months by split (the rest are usual)",
        xlabel="Split",
        ylabel="Labelled months (%)",
    )
    leave_headroom(ax, 100 * float(shares["surge_share"].max()), factor=1.3)
    ax.legend(loc="upper right", ncols=2)
    fig.tight_layout()
    return fig


@thesis_style()
def median_bin_figure(bins: pd.DataFrame) -> Figure:
    """Surge share by size of the 12-month median the month was judged against."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    positions = np.arange(len(bins), dtype="float64")
    # A bin without months has no share; it is drawn as an empty slot.
    heights = bins["surge %"].fillna(0).to_numpy(dtype="float64")
    ax.bar(positions, heights, width=0.7, color=BLUE)
    label_bars(ax, positions, heights, [f"{h:.1f}%" for h in heights])
    leave_headroom(ax, float(heights.max()))
    ax.set_xticks(positions, bins["12-month median"].astype(str).tolist())
    label_axis(
        ax,
        title="Surge share by size of the 12-month median",
        xlabel="12-month median (registered patients)",
        ylabel="Labelled months in surge (%)",
    )
    fig.tight_layout()
    return fig


@thesis_style()
def co_surge_figure(stations: pd.Series) -> Figure:
    """How many stations surge together in one medicine and month."""
    counts = stations.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(counts.index.to_numpy(), counts.to_numpy(), width=0.8, color=BLUE)
    label_axis(
        ax,
        title="Stations in surge together, per medicine and month",
        xlabel="Stations in surge in the same medicine and month",
        ylabel="Medicine-months",
    )
    fig.tight_layout()
    return fig
