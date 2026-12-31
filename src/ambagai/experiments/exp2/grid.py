"""The configurations of Experiment 2: mechanism x K x floor (Ch3 3.4.10 and 3.5).

With 47 stations and K places, a floor above K / 47 cannot be kept for everybody, so such a
configuration is left out: with K = 5 the limit is 5 / 47 = 0.106, so 0.15 and 0.20 drop. Of the
15 combinations of K and floor 13 are left for each mechanism.

This module only lists configurations. It knows no score and changes nothing.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from ambagai.config.schema import N_CLIENTS, Exp2Config, ResolvedConfig
from ambagai.experiments.planner import Condition

# How a mechanism is written in tables and figures, in the order of Ch3 3.2.
MECHANISM_NAMES = {"f3ast": "F3AST", "rbcs_f": "RBCS-F", "e3cs": "E3CS"}
# 0.1 + 0.05 is a little more than 0.15 for a computer; a floor has two decimals.
_FLOOR_DIGITS = 6


@dataclass(frozen=True)
class Cell:
    """One configuration.

    Attributes:
        mechanism: its name in the config, for example ``rbcs_f``.
        K: stations per round.
        rho: the participation floor.
    """

    mechanism: str
    K: int
    rho: float

    @property
    def label(self) -> str:
        """Its name for a reader, for example ``RBCS-F, K 10, floor 0.05``."""
        return f"{MECHANISM_NAMES[self.mechanism]}, K {self.K}, floor {self.rho:.2f}"

    @property
    def settings(self) -> dict[str, object]:
        """The settings that make it, dotted key to value."""
        return {
            "selection.mechanism": self.mechanism,
            "fl.K": self.K,
            "selection.floor.rho": self.rho,
        }

    @property
    def condition(self) -> Condition:
        """The configuration as the planner takes it."""
        return Condition(self.label, self.settings)


def cell_of(config: ResolvedConfig) -> Cell:
    """Say which configuration a run belongs to.

    Args:
        config: the settings of the run itself.

    Returns:
        Its cell.
    """
    return Cell(config.selection.mechanism, config.fl.K, config.selection.floor.rho)


def is_possible(k: int, rho: float) -> bool:
    """Whether all stations can be kept at a floor: 47 x rho may not be more than K.

    Args:
        k: stations per round.
        rho: the floor.

    Returns:
        False when the configuration is excluded (``exp2.exclude_if_rho_gt_K_over_47``).
    """
    return rho <= k / N_CLIENTS


def make_cells(mechanism: str, ks: Iterable[int], rhos: Sequence[float]) -> list[Cell]:
    """Combine some K with some floors and leave out what is excluded.

    Args:
        mechanism: the mechanism.
        ks: values of K.
        rhos: floors.

    Returns:
        The cells, K by K.
    """
    return [Cell(mechanism, k, rho) for k in ks for rho in rhos if is_possible(k, rho)]


def planned_cells(settings: Exp2Config) -> list[Cell]:
    """List every configuration the experiment starts with.

    Args:
        settings: the ``exp2`` section.

    Returns:
        39 cells with the settings of the study, 13 for each mechanism.
    """
    return [
        cell
        for mechanism in settings.mechanisms
        for cell in make_cells(mechanism, settings.K_grid, settings.rho_grid)
    ]


def pilot_cells(config: ResolvedConfig) -> list[Cell]:
    """List the configurations that run first (Ch3 3.5: "K = 10 and rho = 0.10").

    Args:
        config: the experiment's config. Its own ``fl.K`` and ``selection.floor.rho`` are the
            starting point.

    Returns:
        One cell for each mechanism; none when the starting point is not part of the grid.
    """
    start = (config.fl.K, config.selection.floor.rho)
    return [cell for cell in planned_cells(config.exp2) if (cell.K, cell.rho) == start]


# ----------------------------------------------------------------------------- the edge of the grid
def _steps_beyond(value: float, tried: Sequence[float], step: float) -> list[float]:
    """Say where a grid goes on from a value on its edge.

    With K = 15 chosen out of 5, 10 and 15, the grid goes on at 20. With K = 10 it does not go on.

    Args:
        value: the chosen value.
        tried: every value of the grid.
        step: how far apart the values are.

    Returns:
        The next value above the highest or below the lowest one, both for a grid of one value.
    """
    above = [value + step] if value == max(tried) else []
    below = [value - step] if value == min(tried) else []
    return [round(new, _FLOOR_DIGITS) for new in [*below, *above]]


def cells_beyond(chosen: Cell, tried: Sequence[Cell], settings: Exp2Config) -> list[Cell]:
    """List the configurations one step past the edge on which the chosen one lies.

    A new K comes with every floor of the grid and a new floor with every K, so the grid stays a
    rectangle. Only the chosen mechanism goes on: the others cannot win any more.

    Args:
        chosen: the chosen configuration.
        tried: every configuration so far.
        settings: the ``exp2`` section with the two steps.

    Returns:
        The new cells; none when the chosen one is not on an edge, or when nothing is possible past
        it (no K below 1 or above 47, no floor below 0 or above K / 47).
    """
    own = [cell for cell in tried if cell.mechanism == chosen.mechanism]
    ks, rhos = sorted({cell.K for cell in own}), sorted({cell.rho for cell in own})
    step = settings.grid_extension
    new_ks = [int(k) for k in _steps_beyond(chosen.K, ks, step.K) if 1 <= k <= N_CLIENTS]
    new_rhos = [rho for rho in _steps_beyond(chosen.rho, rhos, step.rho) if rho >= 0]
    everything = make_cells(chosen.mechanism, [*ks, *new_ks], [*rhos, *new_rhos])
    # Only what is new: the rest of the rectangle has run already.
    return [cell for cell in everything if cell.K in new_ks or cell.rho in new_rhos]
