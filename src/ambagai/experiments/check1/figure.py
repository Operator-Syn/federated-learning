"""The figures of validation check 1.

The first has both validation curves, side by side for both comparisons. The same runs are in both
panels. Only the horizontal axis differs, because "how long did it train" can be counted in passes
over the records or in training steps. The second has the pooled model alone, in training and in
validation, to show when it starts to overfit.
"""

from __future__ import annotations

from collections.abc import Sequence
from importlib import resources
from io import BytesIO

import numpy as np
import pandas as pd
from matplotlib import style
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ambagai.experiments.check1.compare import SeedCurves
from ambagai.experiments.check1.effort import EQUAL_STEPS
from ambagai.experiments.check1.overfitting import Overfitting

# The pooled model's two scores: column, name, colour and line.
_SIDES = (
    ("train_ba", "training months", "#257de0", "-"),
    ("val_ba", "validation months", "#f47230", "--"),
)
_LOOKS = {"federated": ("#257de0", "-"), "pooled": ("#f47230", "--")}
# How much further than the federated run the steps axis goes, to show how the pooled curve goes on.
_BEYOND = 1.6


def curve_rows(seeds: Sequence[SeedCurves]) -> pd.DataFrame:
    """Put every point of every curve in one table.

    Args:
        seeds: both trainings of every seed.

    Returns:
        One row per seed, side and moment: ``seed``, ``side`` (``federated`` or ``pooled``),
        ``passes`` over the records and ``steps`` until then, ``val_ba``, and the pooled model's
        ``train_loss`` and ``train_ba``.
    """
    parts = []
    for one in seeds:
        rounds, passes, effort = one.federated["round"], one.pooled["passes"], one.effort
        federated = one.federated[["val_ba"]].assign(
            side="federated",
            passes=rounds * effort.local_epochs,
            steps=rounds * effort.steps_per_round,
            train_loss=np.nan,
            train_ba=np.nan,
        )
        pooled = one.pooled[["val_ba", "train_loss", "train_ba", "passes"]].assign(
            side="pooled", steps=passes * float(effort.steps_per_pass)
        )
        parts += [federated.assign(seed=one.seed), pooled.assign(seed=one.seed)]
    columns = ["seed", "side", "passes", "steps", "val_ba", "train_loss", "train_ba"]
    return pd.concat([part[columns] for part in parts], ignore_index=True)


def _draw_curves(axes: Axes, rows: pd.DataFrame, across: str) -> None:
    """Draw the mean curve of both sides, with a band from the lowest to the highest seed.

    Args:
        axes: where.
        rows: output of :func:`curve_rows`, cut to what the panel shows.
        across: ``passes`` or ``steps``.
    """
    for side, (colour, line) in _LOOKS.items():
        by_moment = rows[rows["side"] == side].groupby(across)["val_ba"]
        middle, low, high = by_moment.mean(), by_moment.min(), by_moment.max()
        axes.fill_between(low.index, low, high, color=colour, alpha=0.15, linewidth=0)
        # A curve of a few points shows where they are.
        marker = "o" if len(middle) < 30 else None
        axes.plot(middle.index, middle, line, color=colour, marker=marker, markersize=4, label=side)


def _dress(axes: Axes, title: str, across: str) -> None:
    """Name the axes and leave out what holds no data."""
    axes.spines[["top", "right"]].set_visible(False)
    axes.grid(color="#e6e6e6", linewidth=0.6)
    axes.set_axisbelow(True)
    axes.set_xlabel(across)
    axes.set_title(title, loc="left", fontsize=10)


def _as_png(figure: Figure) -> bytes:
    """Save a figure with the same bytes for the same content."""
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=200, metadata={"Software": None})
    return buffer.getvalue()


def _mark(axes: Axes, at: float, text: str, side: str = "right") -> None:
    """Draw a thin vertical line with a few words beside it.

    Args:
        axes: where.
        at: the place on the horizontal axis.
        text: the words.
        side: on which side of the line they stand, ``left`` or ``right``.
    """
    axes.axvline(at, color="#999999", linewidth=1)
    axes.annotate(
        text, (at, 0.02), xycoords=("data", "axes fraction"),
        xytext=(4 if side == "right" else -4, 0), textcoords="offset points",
        ha="left" if side == "right" else "right", fontsize=8, color="#333333",
    )  # fmt: skip


def draw_training(seeds: Sequence[SeedCurves], found: Overfitting) -> bytes:
    """Draw how the pooled model does in training and in validation, pass by pass.

    Args:
        seeds: both trainings of every seed, at least one.
        found: the mean curves and the pass with the highest validation trend.

    Returns:
        A PNG.
    """
    curve = found.curve
    with style.context(str(resources.files("ambagai.reporting") / "style.mplstyle")):
        figure = Figure(figsize=(7.5, 4.2), layout="constrained")
        axes = figure.subplots()
        for name, label, colour, line in _SIDES:
            axes.plot(curve["passes"], curve[name], line, color=colour, label=label)
        trend = curve["val_trend"]
        axes.plot(curve["passes"], trend, color="#7a3a14", linewidth=1, label="validation trend")
        # Most happens in the first passes, so equal distances are equal factors.
        axes.set_xscale("log")
        axes.xaxis.set_major_formatter("{x:g}")
        # The two can be close together, so each has its words on its own side.
        equal = seeds[0].effort.passes[EQUAL_STEPS]
        sides = ("left", "right") if equal <= found.peak else ("right", "left")
        _mark(axes, equal, "equal steps", sides[0])
        _mark(axes, found.peak, "highest validation trend", sides[1])
        _dress(axes, "Pooled model, mean over the seeds", "Passes over the training records")
        axes.set_ylabel("Balanced accuracy")
        axes.legend(frameon=False, loc="upper left", fontsize=8)
        return _as_png(figure)


def draw_figure(seeds: Sequence[SeedCurves]) -> bytes:
    """Draw both panels.

    Args:
        seeds: both trainings of every seed, at least one.

    Returns:
        A PNG.
    """
    rows, effort = curve_rows(seeds), seeds[0].effort
    end = effort.federated_steps
    with style.context(str(resources.files("ambagai.reporting") / "style.mplstyle")):
        figure = Figure(figsize=(11, 4.4), layout="constrained")
        left, right = figure.subplots(1, 2, sharey=True)
        _draw_curves(left, rows, "passes")
        _draw_curves(right, rows[rows["steps"] <= _BEYOND * end], "steps")
        _mark(right, end, f"federated run ends;\npooled pass {effort.passes[EQUAL_STEPS]}")
        _dress(left, "Equal passes over the records", "Passes over the training records")
        _dress(right, "Equal training steps", "Training steps of the model")
        left.set_ylabel("Validation balanced accuracy")
        left.legend(frameon=False, loc="lower right", fontsize=8)
        return _as_png(figure)
