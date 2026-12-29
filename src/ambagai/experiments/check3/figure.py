"""The figure of validation check 3: when the floor is busy, and what it gives a station.

The left panel shows how many stations are behind in every round. Above the line at K some have to
wait, below it none may. The right panel shows every station of every seed: how often it was online
and how often it was selected. A station can only end under the floor when it was hardly online.
"""

from __future__ import annotations

from collections.abc import Sequence
from io import BytesIO

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ambagai.availability.tiers import TIER_NAMES
from ambagai.experiments.check3.audit import Audit
from ambagai.reporting.figures import thesis_style
from ambagai.reporting.looks import INK, TIER_LOOKS

_ONE_SEED = "#8c8c8c"


def _plain_axes(axes: Axes) -> None:
    """Leave out what holds no data: the frame's upper and right side, and bold grid lines."""
    axes.spines[["top", "right"]].set_visible(False)
    axes.grid(color="#e6e6e6", linewidth=0.6)
    axes.set_axisbelow(True)


def _name_line(axes: Axes, height: float, text: str) -> None:
    """Draw a horizontal limit across the panel and name it at the right end."""
    axes.axhline(height, color=INK, linewidth=1)
    axes.annotate(
        text, (1, height), xycoords=("axes fraction", "data"), xytext=(0, 3),
        textcoords="offset points", ha="right", va="bottom", fontsize=8, color=INK,
    )  # fmt: skip


def _draw_behind(axes: Axes, audits: Sequence[Audit]) -> None:
    """Plot the number of stations behind the floor in every round, one thin line per seed."""
    for one in audits:
        sizes = [len(entry.behind) for entry in one.rounds]
        axes.step(
            np.arange(1, len(sizes) + 1), sizes, where="mid", color=_ONE_SEED, linewidth=0.8,
            alpha=0.7,
        )  # fmt: skip
    _name_line(axes, audits[0].record.places, f"K = {audits[0].record.places} places")
    axes.set(xlabel="Round", ylabel="Online stations behind the floor", ylim=(0, None))
    axes.set_title("Under the line nobody behind has to wait", loc="left", fontsize=10)


def _draw_stations(axes: Axes, audits: Sequence[Audit], tiers: Sequence[Sequence[str]]) -> None:
    """Plot every station of every seed: share of rounds online across, share selected up."""
    for tier in TIER_NAMES:
        online = [
            one.record.drawn.mean(axis=0)[np.array(names) == tier]
            for one, names in zip(audits, tiers, strict=True)
        ]
        selected = [
            one.selection_rates[np.array(names) == tier]
            for one, names in zip(audits, tiers, strict=True)
        ]
        look = TIER_LOOKS[tier]
        axes.scatter(
            np.concatenate(online), np.concatenate(selected), s=20, color=look.colour,
            marker=look.marker, edgecolor="white", linewidth=0.4, label=f"{tier} tier",
        )  # fmt: skip
    _name_line(axes, audits[0].record.rho, f"floor {audits[0].record.rho:g}")
    axes.set(xlabel="Share of rounds online", ylabel="Share of rounds selected")
    axes.set(xlim=(0, 1.03), ylim=(0, None))
    axes.set_title("Every station of every seed, against the floor", loc="left", fontsize=10)
    axes.legend(frameon=False, loc="upper left", fontsize=8)


def draw_figure(audits: Sequence[Audit], tiers: Sequence[Sequence[str]]) -> bytes:
    """Draw the figure.

    Args:
        audits: one per seed, at least one.
        tiers: the tier of every station, one list per seed.

    Returns:
        A PNG. The same runs give the same bytes with the same library versions.
    """
    with thesis_style():
        # Made without pyplot, so no window system is ever looked for.
        figure = Figure(figsize=(11, 4.4), layout="constrained")
        left, right = figure.subplots(1, 2)
        _plain_axes(left)
        _plain_axes(right)
        _draw_behind(left, audits)
        _draw_stations(right, audits, tiers)
        buffer = BytesIO()
        figure.savefig(buffer, format="png", metadata={"Software": None})
    return buffer.getvalue()
