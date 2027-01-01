"""The figure of validation check 4: how often each group was selected so far, round after round.

One panel per mechanism, each on the clients of its own paper. A line that ends where the paper says
is what the check is about, and the way there shows how long a mechanism needs.
"""

from __future__ import annotations

from io import BytesIO

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import StrMethodFormatter
from numpy.typing import NDArray

from ambagai.experiments.check4.judge_f3ast import TOY_BEST, TOY_NAIVE
from ambagai.experiments.check4.outcomes import Outcome, Outcomes
from ambagai.experiments.check4.stages import CLIENTS_PER_CLASS, TOY_ONLINE
from ambagai.reporting.figures import thesis_style
from ambagai.reporting.looks import INK, REFERENCE

# From light to dark, for groups that go from few to many.
_SHADES = ("#9ecae1", "#6baed6", "#3182bd", "#08519c")
_FIRST_ROUND = 10


def share_so_far(outcome: Outcome, stations: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Return, for every round, the share of rounds so far in which a group was selected.

    Args:
        outcome: the played case.
        stations: marks the stations of the group.

    Returns:
        One number per round, the average over the group.
    """
    per_round = outcome.played.selected[:, stations].mean(axis=1)
    return np.cumsum(per_round) / np.arange(1, outcome.stage.rounds + 1)


def _members(outcome: Outcome, group: str) -> NDArray[np.bool_]:
    """Mark the stations of a group."""
    return np.array(outcome.stage.groups) == group


def _draw_line(axes: Axes, share: NDArray[np.float64], colour: str, label: str) -> None:
    """Draw one line, from the round on in which a share means something."""
    rounds = np.arange(1, share.size + 1)[_FIRST_ROUND - 1 :]
    axes.plot(rounds, share[_FIRST_ROUND - 1 :], color=colour, linewidth=1.6, label=label)


def _finish(axes: Axes, title: str, run_length: int) -> None:
    """Set the axes the same way in every panel."""
    axes.set_xscale("log")
    axes.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes.axvline(run_length, ymax=0.72, color="#999999", linewidth=1, zorder=0)
    axes.text(run_length * 1.06, 0.02, "length of a run", fontsize=8, color="#666666")
    axes.set(xlabel="Round", ylim=(0, 1))
    axes.spines[["top", "right"]].set_visible(False)
    axes.grid(color="#e6e6e6", linewidth=0.6)
    axes.set_axisbelow(True)
    axes.set_title(title, loc="left", fontsize=10)
    axes.legend(frameon=False, fontsize=8, loc="upper left")


def _draw_f3ast(axes: Axes, toy: Outcome, run_length: int) -> None:
    """Draw the two clients of the example, the best rates and those of an equal chance."""
    for place, colour in enumerate((_SHADES[1], _SHADES[3])):
        members = np.arange(len(TOY_ONLINE)) == place
        label = f"client online in {100 * TOY_ONLINE[place]:g}% of the rounds"
        _draw_line(axes, share_so_far(toy, members), colour, label)
        axes.axhline(TOY_BEST[place], color=REFERENCE, linewidth=1, linestyle="--")
        axes.axhline(TOY_NAIVE[place], color=INK, linewidth=0.8, linestyle=":")
    axes.plot([], [], color=REFERENCE, linewidth=1, linestyle="--", label="best, from the paper")
    axes.plot(
        [], [], color=INK, linewidth=0.8, linestyle=":", label="equal chances, from the paper"
    )
    _finish(axes, "F3AST ends at the best rates", run_length)
    axes.set_ylabel("Share of rounds selected so far")


def _draw_rbcs_f(axes: Axes, fair: Outcome, fast: Outcome, run_length: int) -> None:
    """Draw the slowest class, which has to wait most, with a small and with a large V."""
    slowest = np.arange(fair.stage.stations) >= fair.stage.stations - CLIENTS_PER_CLASS
    for outcome, colour in ((fair, _SHADES[3]), (fast, _SHADES[1])):
        label = f"slowest clients, V = {outcome.case.expected['tradeoff']:g}"
        _draw_line(axes, share_so_far(outcome, slowest), colour, label)
    target = fair.case.expected["target"]
    axes.axhline(target, color=REFERENCE, linewidth=1, linestyle="--", label="promised share")
    _finish(axes, "RBCS-F keeps its promise, later with a large V", run_length)


def _draw_e3cs(axes: Axes, paper: Outcome, run_length: int) -> None:
    """Draw the four classes and the minimum chance."""
    for group, colour in zip(dict.fromkeys(paper.stage.groups), _SHADES, strict=True):
        _draw_line(
            axes, share_so_far(paper, _members(paper, group)), colour, f"clients that {group}"
        )
    minimum = paper.case.expected["minimum"]
    axes.axhline(minimum, color=REFERENCE, linewidth=1, linestyle="--", label="minimum chance")
    _finish(axes, "E3CS prefers the reliable ones", run_length)


def draw_figure(f3ast: Outcomes, rbcs_f: Outcomes, e3cs: Outcomes, run_length: int) -> bytes:
    """Draw the figure.

    Args:
        f3ast: F3AST's cases.
        rbcs_f: RBCS-F's cases.
        e3cs: E3CS's cases.
        run_length: how many rounds a run of the study has, to mark it.

    Returns:
        A PNG. The same plays give the same bytes with the same library versions.
    """
    with thesis_style():
        # Made without pyplot, so no window system is ever looked for.
        figure = Figure(figsize=(12, 4.2), layout="constrained")
        first, second, third = figure.subplots(1, 3, sharey=True)
        _draw_f3ast(first, f3ast["toy"], run_length)
        _draw_rbcs_f(second, rbcs_f["fair"], rbcs_f["fast"], run_length)
        _draw_e3cs(third, e3cs["paper"], run_length)
        buffer = BytesIO()
        figure.savefig(buffer, format="png", metadata={"Software": None})
    return buffer.getvalue()
