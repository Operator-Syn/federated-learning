"""F-1: the validation balanced accuracy round by round, one panel per scenario."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from ambagai.logging.finished_run import FinishedRun
from ambagai.reporting.figures import scenario_panels
from ambagai.reporting.looks import BASELINE, REFERENCE
from ambagai.reporting.run_groups import RunGroup
from ambagai.stats.ci import mean_interval

# The scenario without any interruption. Its curve is repeated in every panel to compare with.
_UNDISTURBED = "S0"
_DASHED: dict[str, Any] = {"color": REFERENCE, "linewidth": 1.0, "linestyle": (0, (4, 2))}


def mean_curve(runs: Sequence[FinishedRun], method: str) -> pd.DataFrame:
    """Average the validation curves of a scenario over its seeds.

    Args:
        runs: the runs of the scenario.
        method: ``stats.ci``.

    Returns:
        One row per scored round: ``round``, ``mean``, ``low``, ``high`` and ``n``. Rounds that
        ``metrics.eval_every`` left out are not there. With one seed, ``low`` and ``high`` are
        empty.
    """
    curves = [run.rounds(["round", "val_ba"]).set_index("round")["val_ba"] for run in runs]
    # A round is scored in every run or in none, because the runs have the same settings.
    scores = pd.concat(curves, axis=1).dropna(how="all")
    rows = [mean_interval(row, method) for row in scores.to_numpy().tolist()]
    table = pd.DataFrame(rows).astype({"low": float, "high": float})
    return table.assign(round=scores.index)


def draw_curve(axes: Axes, curve: pd.DataFrame, colour: str = BASELINE) -> None:
    """Draw one curve: the mean as a line and the interval as a band around it.

    Args:
        axes: the panel.
        curve: from :func:`mean_curve`.
        colour: the colour of the approach.
    """
    axes.fill_between(
        curve["round"], curve["low"], curve["high"], color=colour, alpha=0.25, linewidth=0
    )
    axes.plot(curve["round"], curve["mean"], color=colour)


def _draw_undisturbed(axes: Axes, curve: pd.DataFrame) -> None:
    """Draw the curve of S0 dashed and on top, so it stays visible where the two are close."""
    axes.plot(curve["round"], curve["mean"], **_DASHED)


def _add_legend(figure: Figure, compared: bool) -> None:
    """Say what the lines are, below the panels."""
    handles = [Line2D([], [], color=BASELINE, label="Baseline, mean over seeds with 95% interval")]
    if compared:
        handles.append(Line2D([], [], label="The same in S0, everyone always online", **_DASHED))
    figure.legend(handles=handles, loc="outside lower center", ncols=2)


def draw_curves(groups: Sequence[RunGroup], method: str) -> Figure:
    """Draw F-1.

    Args:
        groups: the runs of each scenario.
        method: ``stats.ci``.

    Returns:
        The figure.
    """
    curves = {group.label: mean_curve(group.runs, method) for group in groups}
    compared = _UNDISTURBED in curves and len(curves) > 1
    figure, panels = scenario_panels(list(curves), "Round", "Validation balanced accuracy")
    for axes, (label, curve) in zip(panels, curves.items(), strict=True):
        draw_curve(axes, curve)
        if compared and label != _UNDISTURBED:
            _draw_undisturbed(axes, curves[_UNDISTURBED])
    _add_legend(figure, compared)
    return figure
