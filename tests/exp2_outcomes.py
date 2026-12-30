"""Made-up outcomes of Experiment 2, for the tests of its rule and of its file."""

from __future__ import annotations

from ambagai.experiments.exp2.grid import Cell
from ambagai.experiments.exp2.outcome import Outcome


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
