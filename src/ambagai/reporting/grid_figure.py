"""F-4: Experiment 2 as heat maps over K and the floor, one column of panels per mechanism.

The upper row has the validation score that the choice compares, the lower one the lowest
participation rate of any station in any seed, which decides whether a configuration may be chosen.
Every cell also has its number, so nothing has to be read from a shade.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Colormap, LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from numpy.typing import NDArray

from ambagai.experiments.exp2.grid import MECHANISM_NAMES, Cell
from ambagai.reporting.looks import INK

_SIZE = (7.2, 4.6)
_DECIMALS = 3
# One hue per measure, light for low and dark for high.
_BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
# Where the sign of a configuration that is not feasible stands, from the middle of its cell.
_CORNER = (0.36, 0.28)
# Below this lightness of a cell its number is white.
_DARK = 0.5


@dataclass(frozen=True)
class GridPoint:
    """What the figure shows of one configuration."""

    cell: Cell
    val_ba: float
    lowest_u: float
    is_feasible: bool
    is_chosen: bool


@dataclass(frozen=True)
class _Measure:
    """One row of panels: what it shows, where it is read from and its colours."""

    name: str
    read: Callable[[GridPoint], float]
    colours: Colormap


_MEASURES = (
    _Measure("Validation balanced accuracy", lambda point: point.val_ba, _BLUES),
    _Measure("Lowest participation rate", lambda point: point.lowest_u, colormaps["Oranges"]),
)


@dataclass(frozen=True)
class _Ticks:
    """The values of K and of the floor that any mechanism was tried with, in rising order."""

    ks: list[int]
    rhos: list[float]

    def place(self, cell: Cell) -> tuple[int, int]:
        """Return the column and the row of a configuration."""
        return self.ks.index(cell.K), self.rhos.index(cell.rho)


def _ticks(points: Iterable[GridPoint]) -> _Ticks:
    """Collect the axes, the same for every panel."""
    cells = [point.cell for point in points]
    return _Ticks(sorted({cell.K for cell in cells}), sorted({cell.rho for cell in cells}))


def _values(points: Sequence[GridPoint], measure: _Measure, ticks: _Ticks) -> NDArray[np.float64]:
    """Put one measure on the grid; a configuration without a run stays empty."""
    grid = np.full((len(ticks.rhos), len(ticks.ks)), np.nan)
    for point in points:
        column, row = ticks.place(point.cell)
        grid[row, column] = measure.read(point)
    return grid


def _is_dark(colour: tuple[float, float, float, float]) -> bool:
    """Whether white text reads better on a colour than dark text."""
    red, green, blue, _ = colour
    return 0.299 * red + 0.587 * green + 0.114 * blue < _DARK


def _write_cell(axes: Axes, point: GridPoint, place: tuple[int, int], text: str, ink: str) -> None:
    """Write the number of a configuration, a cross when it is not feasible, a frame when chosen.

    Args:
        axes: the panel.
        point: the configuration.
        place: the middle of its cell.
        text: the number.
        ink: the colour that can be read on the cell.
    """
    column, row = place
    axes.text(column, row, text, ha="center", va="center", color=ink, fontsize=8)
    if not point.is_feasible:
        axes.plot(
            column + _CORNER[0], row + _CORNER[1], marker="x", color=ink, markersize=3.5,
            markeredgewidth=0.9,
        )  # fmt: skip
    if point.is_chosen:
        corner = (column - 0.5, row - 0.5)
        axes.add_patch(Rectangle(corner, 1, 1, fill=False, edgecolor=INK, linewidth=2.2, zorder=4))


def _draw_panel(
    axes: Axes, points: Sequence[GridPoint], measure: _Measure, ticks: _Ticks, scale: Normalize
) -> None:
    """Draw one measure of one mechanism.

    Args:
        axes: the panel.
        points: the configurations of the mechanism.
        measure: what is shown.
        ticks: the values on both axes.
        scale: from which value to which the colours go, the same for all mechanisms.
    """
    edges = [np.arange(len(values) + 1) - 0.5 for values in (ticks.ks, ticks.rhos)]
    axes.pcolormesh(
        *edges, _values(points, measure, ticks), cmap=measure.colours, norm=scale,
        edgecolors="white", linewidth=1.5,
    )  # fmt: skip
    for point in points:
        place, value = ticks.place(point.cell), measure.read(point)
        ink = "white" if _is_dark(measure.colours(scale(value))) else INK
        _write_cell(axes, point, place, f"{value:.{_DECIMALS}f}", ink)
    axes.set_xticks(range(len(ticks.ks)), [str(k) for k in ticks.ks])
    axes.set_yticks(range(len(ticks.rhos)), [f"{rho:.2f}" for rho in ticks.rhos])
    axes.grid(False)
    axes.tick_params(length=0)
    axes.spines[:].set_visible(False)


def _legend(figure: Figure, points: Sequence[GridPoint], target: float) -> None:
    """Explain the marks that occur in the figure."""
    handles = [
        Patch(facecolor="white", edgecolor=INK, linewidth=2.2, label="chosen"),
        Line2D([], [], linestyle="none", marker="x", color=INK, markersize=4,
               label=f"not feasible: a station is below {target:.2f} in some seed"),
    ]  # fmt: skip
    occurs = [any(p.is_chosen for p in points), any(not p.is_feasible for p in points)]
    shown = [handle for handle, is_there in zip(handles, occurs, strict=True) if is_there]
    if shown:
        figure.legend(handles=shown, loc="outside lower center", ncols=len(shown))


def draw_grids(points: Sequence[GridPoint], target: float) -> Figure:
    """Draw F-4.

    Args:
        points: every configuration that has a run.
        target: the participation target that says what is feasible.

    Returns:
        The figure, with one column per mechanism in the order of Ch3 3.2.
    """
    mechanisms = [name for name in MECHANISM_NAMES if any(p.cell.mechanism == name for p in points)]
    ticks = _ticks(points)
    # Made without pyplot, so no window system is ever looked for.
    figure = Figure(figsize=_SIZE, layout="constrained")
    grid = figure.subplots(len(_MEASURES), len(mechanisms), sharex=True, sharey=True, squeeze=False)
    for panels, measure in zip(grid, _MEASURES, strict=True):
        found = [measure.read(point) for point in points]
        scale = Normalize(min(found), max(found))
        for axes, mechanism in zip(panels, mechanisms, strict=True):
            own = [point for point in points if point.cell.mechanism == mechanism]
            _draw_panel(axes, own, measure, ticks, scale)
        colours = ScalarMappable(scale, measure.colours)
        bar = figure.colorbar(colours, ax=list(panels), label=measure.name, aspect=14)
        bar.outline.set_visible(False)
    for axes, mechanism in zip(grid[0], mechanisms, strict=True):
        axes.set_title(MECHANISM_NAMES[mechanism])
    for axes in grid[-1]:
        axes.set_xlabel("Stations per round, K")
    figure.supylabel("Participation floor", fontsize="medium")
    _legend(figure, points, target)
    return figure
