"""Made-up outcomes of Experiment 2, for the tests of its rule and of its file."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import cache
from pathlib import Path

from ambagai.config.loader import load_config
from ambagai.experiments.exp2.choice import follow_edge
from ambagai.experiments.exp2.choice_file import make_choice, write_choice
from ambagai.experiments.exp2.grid import Cell, planned_cells
from ambagai.experiments.exp2.outcome import Outcome
from ambagai.experiments.planner import as_overrides

SEEDS = 10


def outcome(
    mechanism: str = "f3ast",
    k: int = 10,
    rho: float = 0.10,
    val: tuple[float, ...] = (0.70, 0.72),
    lowest: tuple[float, ...] = (0.10, 0.12),
    mean_lowest: float | None = None,
    violations: int = 0,
) -> Outcome:
    """Return what one configuration measured.

    Args:
        mechanism: its mechanism.
        k: K.
        rho: the floor.
        val: the validation score of each seed.
        lowest: the lowest participation rate in each seed.
        mean_lowest: the lowest rate after averaging over the seeds; the mean of ``lowest`` when it
            is left out.
        violations: rounds in which the floor broke its rule.
    """
    cell = Cell(mechanism, k, rho)
    return Outcome(
        cell=cell,
        condition_id=f"{mechanism}_S2_K{k}_rho{rho:g}_00000000",
        config_hash="0" * 64,
        seeds=list(range(len(val))),
        val_ba=list(val),
        lowest_u=list(lowest),
        lowest_mean_u=sum(lowest) / len(lowest) if mean_lowest is None else mean_lowest,
        floor_violations=violations,
        floor_slot_share=[0.2 if rho else 0.0] * len(val),
    )


@cache
def own_hash(cell: Cell, *overrides: str) -> str:
    """The config hash of a run of Experiment 2 with this configuration."""
    settings = [*overrides, *as_overrides(cell.settings)]
    return load_config("exp2", overrides=settings).config_hash()


def full_outcome(
    cell: Cell, val: float = 0.60, lowest: float = 0.12, overrides: Sequence[str] = ()
) -> Outcome:
    """What ten seeds of a configuration measured, all the same, with the right hash.

    Args:
        cell: the configuration.
        val: the validation score.
        lowest: the lowest participation rate.
        overrides: settings of the runs that are not the experiment's own.
    """
    one = outcome(cell.mechanism, cell.K, cell.rho, (val,) * SEEDS, (lowest,) * SEEDS)
    return replace(one, config_hash=own_hash(cell, *overrides))


def write_full_choice(
    path: Path,
    scores: Mapping[Cell, float],
    lowest: float = 0.12,
    overrides: Sequence[str] = (),
    without_effect: Mapping[str, object] | None = None,
    why_trial: Sequence[str] = (),
) -> Path:
    """Write the choice of a made-up full Experiment 2, with whatever follows past the edge.

    Args:
        path: the file.
        scores: the validation score of the configurations that do not have 0.60.
        lowest: the lowest participation rate of every configuration.
        overrides: settings of the runs that are not the experiment's own.
        without_effect: which of them the file names as changing no number.
        why_trial: why it is only a trial; empty for a result.

    Returns:
        The file.
    """
    rule = load_config("exp2").exp2
    planned = planned_cells(rule)

    def measured(cells: Sequence[Cell]) -> list[Outcome]:
        return [full_outcome(cell, scores.get(cell, 0.60), lowest, overrides) for cell in cells]

    outcomes = measured(planned)
    while (state := follow_edge(outcomes, planned, rule)).missing:
        outcomes += measured(state.missing)
    write_choice(path, make_choice(state, rule, why_trial, without_effect))
    return path
